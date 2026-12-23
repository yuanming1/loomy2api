"""明确 busy 退避链路专项验证。

回归背景：连续 3 次明确繁忙只等 3/6/... 秒（合计约 13 秒）后客户端重连。
本文件只覆盖 ``_relay_responses`` 中新增的一次有界 12-20 秒退避后第 4 次
尝试；真实限流、Retry-After、普通错误路径不得被扩展。
"""
from __future__ import annotations

import http.client
import json
import time
import unittest
from unittest.mock import patch

from tests.test_true_stream import _Harness


def _chat_calls(harness):
    return [c for c in harness.upstream.calls
            if c["path"].endswith("chat/completions")]


def _call(harness):
    req = dict(model="fake-model", stream=True, input="hi")
    conn = http.client.HTTPConnection("127.0.0.1", harness.port, timeout=30)
    try:
        conn.request("POST", "/v1/responses", json.dumps(req),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status == 429:
            harness.assertEqual(json.load(response)["error"]["code"], "rate_limit_exceeded")
            return []
        harness.assertEqual(response.status, 200)
        return [json.loads(line[6:]) for line in response.read().splitlines()
                if line.startswith(b"data: ")]
    finally:
        conn.close()


class BusyRecoversAfterBoundedBackoff(_Harness, unittest.TestCase):
    """前 3 次繁忙后放行第 4 次尝试并成功。"""

    def test_three_busy_then_fourth_attempt_succeeds(self):
        upstream = self.upstream
        upstream.reject_with["fake-model"] = (429, "系统繁忙")
        real_reject = upstream._reject
        state = {"n": 0}

        def reject_three(handler, status, message):
            state["n"] += 1
            if state["n"] >= 3:
                upstream.reject_with.pop("fake-model", None)
            return real_reject(handler, status, message)

        upstream._reject = reject_three
        started = time.monotonic()
        with patch("loomy2api.server.random.uniform",
                   return_value=.01) as mock_uniform:
            events = _call(self)
        elapsed = time.monotonic() - started
        self.assertEqual(len(_chat_calls(self)), 4)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertIn("hello", events[-1]["response"]["output_text"])
        self.assertIn((12, 20), [c.args for c in mock_uniform.call_args_list])
        self.assertLess(elapsed, 3.0)
        self.assertFalse(self.gateway.pool._rate_hits)
        self.assertTrue(all(not a.model_cooled("fake-model")
                            for a in self.gateway.pool.accounts))


class BusyPersistsCapsAtExtraAttempt(_Harness, unittest.TestCase):
    """持续繁忙 → 最多 4 次尝试后失败，不无限重试。"""

    def test_four_busy_attempts_then_fail(self):
        self.upstream.reject_with["fake-model"] = (429, "系统繁忙")
        started = time.monotonic()
        with patch("loomy2api.server.random.uniform",
                   return_value=.01):
            events = _call(self)
        elapsed = time.monotonic() - started
        self.assertEqual(len(_chat_calls(self)), 4)
        self.assertEqual(events, [])
        self.assertLess(elapsed, 3.0)
        self.assertFalse(self.gateway.pool._rate_hits)


class BusyLowRetryBudgetStaysCapped(_Harness, unittest.TestCase):
    """max_retries<2 → 不放行扩展轮。"""

    def test_max_retries_below_two_gets_no_extension(self):
        self.gateway.cfg["max_retries"] = 1
        self.upstream.reject_with["fake-model"] = (429, "系统繁忙")
        with patch("loomy2api.server.random.uniform",
                   return_value=.01):
            events = _call(self)
        self.assertEqual(len(_chat_calls(self)), 2)
        self.assertEqual(events, [])
        self.assertFalse(self.gateway.pool._rate_hits)


class RealRateLimitNoExtraRetry(_Harness, unittest.TestCase):
    """TPM 限流不是明确 busy → 不进入扩展退避。"""

    def test_tpm_rate_limit_is_not_busy_extended(self):
        self.gateway.cfg["soft_rate_base_seconds"] = 0.1
        self.upstream.reject_with["fake-model"] = (429, "TPM server busy")
        with patch("loomy2api.server.random.uniform",
                   return_value=.01) as mock_uniform:
            events = _call(self)
        self.assertEqual(len(_chat_calls(self)), 2)
        self.assertEqual(events, [])
        self.assertNotIn((12, 20), [c.args for c in mock_uniform.call_args_list])
        self.assertTrue(self.gateway.pool._rate_hits)
        self.assertTrue(any(a.model_cooled("fake-model")
                            for a in self.gateway.pool.accounts))

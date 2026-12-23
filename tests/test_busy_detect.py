"""Busy-vs-rate-limit classification of upstream 429 bodies.

These helpers decide whether a 429 is "上游繁忙" (transient, retry with backoff,
never cool the account) or a real quota limit (cool the model/account). They
used to live in tests/test_agent_stop.py alongside the regex auto-resume tests;
that mechanism was removed on 2026-12-16 (it papered over the Responses→chat
conversion defects), so the busy classification kept its own home.
"""

import json
import unittest

from loomy2api.server import _busy_only, _rate_detail


class BusyDetectionTest(unittest.TestCase):
    def test_busy_and_rate(self):
        for msg in ['请求频繁，系统繁忙', 'TPM server busy', 'rate limit exceeded', 'unknown']:
            self.assertFalse(_busy_only(_rate_detail(msg.encode(), {}), {}), msg)
        # An exhausted remaining-quota header is a real limit even if the text says busy.
        self.assertFalse(_busy_only(_rate_detail(b'server busy', {}),
                                    {'X-RateLimit-Remaining-Tokens': '0'}))

    def test_generic_envelope(self):
        for msg, expected in [('当前模型繁忙', True), ('请求频率过高，服务繁忙', False),
                              ('TPM exceeded', False), ('', False)]:
            body = json.dumps(dict(error=dict(type='rate_limit_error',
                                              code='rate_limit_exceeded',
                                              message=msg))).encode()
            self.assertEqual(_busy_only(_rate_detail(body, {}), {}), expected, msg)


if __name__ == "__main__":
    unittest.main()

"""Request-shape logging: every POST says which endpoint it hit, and the
/v1/messages + /v1/responses handlers log a content-free summary of the
conversation they received (roles / block types / structural flags only).

Motivation (2026-12-16): /v1/messages requests from New API were completing
upstream yet left no request line in gateway.log, and the Responses→chat
conversion was silently producing ``assistant(tool_call) → assistant(text) →
tool(result)`` sequences (15 of 23 tool turns in one Codex session). Neither
was visible without these lines.
"""

from __future__ import annotations

import io
import unittest
import urllib.error

from loomy2api.server import (_anth_shape, _drop_empty_users, _merge_split_assistants,
                              _msg_shape)
from tests.test_gateway import _Harness


def _msg(role, **kw):
    return {"role": role, **kw}


def _call(cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}


class MergeSplitAssistantsTest(unittest.TestCase):
    """Legacy Codex history: loomy2api once emitted function_call.done before
    message.done, so Codex replayed call → text → result and New API renders
    that as two assistant messages with the text between the call and its result."""

    def test_merges_the_sandwich_without_mutating_input(self):
        call_msg = _msg("assistant", content=None, tool_calls=[_call()])
        text_msg = _msg("assistant", content="我先查日志")
        tool_msg = _msg("tool", tool_call_id="c1", content="out")
        msgs = [_msg("user", content="go"), call_msg, text_msg, tool_msg, _msg("user", content="next")]
        out, merged = _merge_split_assistants(msgs)
        self.assertEqual(merged, 1)
        self.assertEqual(out, [_msg("user", content="go"),
                               _msg("assistant", content="我先查日志", tool_calls=[_call()]),
                               tool_msg, _msg("user", content="next")])
        self.assertIsNone(call_msg["content"])                # input untouched
        self.assertEqual(len(msgs), 5)

    def test_merges_every_occurrence_and_keeps_list_content(self):
        def sandwich(cid, text):
            return [_msg("assistant", content=None, tool_calls=[_call(cid)]),
                    _msg("assistant", content=text),
                    _msg("tool", tool_call_id=cid, content="out")]
        parts = _msg("user", content="go")
        msgs = [parts] + sandwich("c1", "one") + sandwich("c2", [{"type": "text", "text": "two"}])
        out, merged = _merge_split_assistants(msgs)
        self.assertEqual(merged, 2)
        self.assertEqual([m["content"] for m in out if m.get("tool_calls")], ["one", [{"type": "text", "text": "two"}]])

    def test_leaves_everything_else_alone(self):
        canonical = [_msg("assistant", content="text + call", tool_calls=[_call()]),
                     _msg("tool", tool_call_id="c1", content="out")]
        text_then_user = [_msg("assistant", content=None, tool_calls=[_call()]),
                          _msg("assistant", content="not followed by a tool result"),
                          _msg("user", content="next")]
        two_calls = [_msg("assistant", content=None, tool_calls=[_call()]),
                     _msg("assistant", content=None, tool_calls=[_call("c2")]),
                     _msg("tool", tool_call_id="c1", content="a"),
                     _msg("tool", tool_call_id="c2", content="b")]
        for msgs in (canonical, text_then_user, two_calls):
            out, merged = _merge_split_assistants(list(msgs))
            self.assertEqual(merged, 0)
            self.assertEqual(out, msgs)


class DropEmptyUsersTest(unittest.TestCase):
    """Loomy rejects an empty user message with 400; New API's Responses→Chat
    converter emits one per replayed reasoning item (verified 2026-12-17)."""

    def test_drops_blank_user_messages_in_every_shape(self):
        real = _msg("user", content="hi")
        msgs = [_msg("user", content=""),
                _msg("user", content="   \n"),
                _msg("user", content=[]),
                _msg("user", content=[{"type": "text", "text": " "}]),
                {"role": "user"}, real]
        kept, dropped = _drop_empty_users(msgs)
        self.assertEqual(dropped, 5)
        self.assertEqual(kept, [real])

    def test_keeps_everything_else(self):
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        msgs = [_msg("system", content=""),
                _msg("user", content="hi"),
                _msg("user", content=[{"type": "image_url", "image_url": {"url": "x"}}]),
                _msg("user", content=[{"type": "text", "text": ""}, {"type": "text", "text": "go"}]),
                _msg("assistant", content=None, tool_calls=[call]),   # valid: must stay
                _msg("assistant", content=""),                        # not a user message
                _msg("tool", tool_call_id="c1", content="")]
        kept, dropped = _drop_empty_users(list(msgs))
        self.assertEqual(dropped, 0)
        self.assertEqual(kept, msgs)

    def test_never_empties_a_request(self):
        msgs = [_msg("user", content="")]
        kept, dropped = _drop_empty_users(msgs)
        self.assertEqual(kept, msgs)
        self.assertEqual(dropped, 0)


class MsgShapeTest(unittest.TestCase):
    def test_canonical_merged_turn(self):
        msgs = [_msg("system", content="s"), _msg("user", content="u"),
                _msg("assistant", content="I'll run it", tool_calls=[{"id": "c1"}]),
                _msg("tool", tool_call_id="c1", content="out"), _msg("user", content="next")]
        self.assertEqual(_msg_shape(msgs),
                         "msgs=5 split=0 orphan=0")

    def test_production_defect_text_between_call_and_result(self):
        # What Codex replayed after the gateway emitted function_call.done
        # before message.done: the assistant text sits between the call and
        # its result. Shows up as orphan (not split).
        msgs = [_msg("user", content="u"),
                _msg("assistant", content=None, tool_calls=[{"id": "c1"}]),
                _msg("assistant", content="I'll run it"),
                _msg("tool", tool_call_id="c1", content="out")]
        self.assertEqual(_msg_shape(msgs),
                         "msgs=4 split=0 orphan=1")

    def test_unmerged_but_ordered(self):
        msgs = [_msg("assistant", content="I'll run it"),
                _msg("assistant", content=None, tool_calls=[{"id": "c1"}]),
                _msg("tool", tool_call_id="c1", content="out")]
        self.assertEqual(_msg_shape(msgs),
                         "msgs=3 split=1 orphan=0")

    def test_parallel_results_after_merged_call_are_fine(self):
        msgs = [_msg("assistant", content=None,
                     tool_calls=[{"id": "c1"}, {"id": "c2"}]),
                _msg("tool", tool_call_id="c1", content="a"),
                _msg("tool", tool_call_id="c2", content="b")]
        self.assertIn("split=0 orphan=0", _msg_shape(msgs))

    def test_long_history_logs_counts_only(self):
        msgs = [_msg("developer", content="d")] + [_msg("user", content="")] * 300
        out = _msg_shape(msgs)
        self.assertEqual(out, "msgs=301 split=0 orphan=0")



class AnthShapeTest(unittest.TestCase):
    def _req(self, *messages, system="sys"):
        return {"system": system, "messages": list(messages)}

    def test_clean_alternation(self):
        req = self._req(
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "k"},
                {"type": "text", "text": "I'll run it"},
                {"type": "tool_use", "id": "t1", "name": "shell", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "out"}]},
        )
        self.assertEqual(
            _anth_shape(req),
            "anth_msgs=3 system_chars=3 missing_results=0 mismatched=0 "
            "mixed_user=0 consecutive=0 anth=u[T],a[KTU],u[R]")

    def test_flags(self):
        req = self._req(
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},                       # consecutive
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
                {"type": "tool_use", "id": "t2", "name": "y", "input": {}}]},
            {"role": "user", "content": [
                {"type": "text", "text": "note"},                    # mixed
                {"type": "tool_result", "tool_use_id": "zzz", "content": "?"}]},  # mismatched; t1/t2 missing
        )
        out = _anth_shape(req)
        self.assertIn("missing_results=2", out)
        self.assertIn("mismatched=1", out)
        self.assertIn("mixed_user=1", out)
        self.assertIn("consecutive=1", out)
        self.assertIn("anth=u[T],u[T],a[UU],u[TR]", out)

    def test_system_as_blocks(self):
        req = self._req({"role": "user", "content": "hi"},
                        system=[{"type": "text", "text": "abc"}, {"type": "text", "text": "de"}])
        self.assertIn("system_chars=5", _anth_shape(req))


class RequestShapeLogTest(_Harness, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.buf = io.StringIO()
        original = self.gateway.log
        self.gateway.log = lambda msg, **kw: (self.buf.write(str(msg) + "\n"),
                                              original(msg))[1]
        self.addCleanup(setattr, self.gateway, "log", original)

    def _logged(self):
        return self.buf.getvalue()

    def test_messages_endpoint_logs_arrival_shapes_and_finish(self):
        self.upstream.response_chunks = [
            {"choices": [{"index": 0, "delta": {"reasoning_content": "k"}}]},
            {"choices": [{"index": 0, "delta": {"content": "ok"}}]},
            {"choices": [{"index": 0, "finish_reason": "tool_calls", "delta": {"tool_calls": [
                {"id": "c1", "function": {"name": "shell", "arguments": '{"cmd":"ls"}'}}]}}]},
            {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 4}},
        ]
        status, body, _ = self.post("/v1/messages", {
            "model": "fake-model", "max_tokens": 64, "stream": True,
            "system": "sys",
            "tools": [{"name": "shell", "description": "run",
                       "input_schema": {"type": "object", "properties": {}}}],
            "tool_choice": {"type": "auto"},
            "messages": [
                {"role": "user", "content": "do it"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "I'll run it"},
                    {"type": "tool_use", "id": "t1", "name": "shell", "input": {"cmd": "ls"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "out"},
                    {"type": "text", "text": "note"}]},
            ]}, stream=True)
        self.assertEqual(status, 200)
        self.assertIn(b"tool_use", body)
        log = self._logged()
        self.assertIn("[req] POST /v1/messages", log)
        # what New API sent (Anthropic form): text mixed into the tool_result turn
        self.assertIn("[messages] in stream=True tools=1 tc=auto anth_msgs=3 system_chars=3 "
                      "missing_results=0 mismatched=0 mixed_user=1 consecutive=0 "
                      "anth=u[T],a[TU],u[RT]", log)
        # what the gateway forwards (chat form): that text lands before the result → orphan
        self.assertNotIn("shape=", log)
        self.assertNotIn("s,u,a+t,u,t", log)
        self.assertIn("[messages] chat tools=1 tc=auto msgs=5 split=0 orphan=1", log)
        self.assertIn("http=200", log)
        self.assertIn("finish=tool_calls tools=1 frags=0/0 chars=2", log)
        # content-free: nothing from the prompt or the tool output
        for secret in ("do it", "I'll run it", "note", "out", '"ls"'):
            self.assertNotIn(secret, log)

    def test_responses_endpoint_logs_split_orphan_counts(self):
        self.upstream.response_chunks = [
            {"choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
        ]
        status, _, _ = self.post("/v1/responses", {
            "model": "fake-model", "stream": True,
            "instructions": "sys",
            "tools": [{"type": "function", "name": "shell", "description": "run",
                       "parameters": {"type": "object", "properties": {}}}],
            "tool_choice": "auto",
            "reasoning": {"effort": "max"},
            "input": [
                {"type": "message", "role": "user", "content": "do it"},
                {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
                {"type": "message", "role": "assistant", "content": "I'll run it"},
                {"type": "function_call_output", "call_id": "c1", "output": "out"},
            ]}, stream=True)
        self.assertEqual(status, 200)
        log = self._logged()
        self.assertIn("[req] POST /v1/responses", log)
        self.assertIn("[responses] in stream=True tools=1 tc=auto effort=max "
                      "msgs=5 split=0 orphan=1", log)
        self.assertNotIn("I'll run it", log)
        sent = self._last_chat_messages()
        self.assertEqual([m["role"] for m in sent], ["system", "user", "assistant", "tool"])
        self.assertEqual(sent[2]["content"], "I'll run it")
        self.assertEqual(sent[2]["tool_calls"][0]["id"], sent[3]["tool_call_id"])
        self.assertIn("msgs=4 split=0 orphan=0", log)

    def _last_chat_messages(self):
        return next(c["body"]["messages"] for c in reversed(self.upstream.calls)
                    if c["path"].endswith("chat/completions"))

    def test_responses_parallel_history(self):
        self.gateway.cfg["context_compress_threshold"] = 1.0
        calls = [dict(type="function_call", call_id=i, name="f", arguments="{}")
                 for i in ("a", "b")]
        results = [dict(type="function_call_output", call_id=i, output=i) for i in ("b", "a")]
        history = [_msg("user", content="go"), _msg("assistant", content="checking"),
                   _msg("user", content=" "), *calls, *results]
        status, _, _ = self.post("/v1/responses", dict(model="fake-model", input=history))
        self.assertEqual(status, 200)
        self.assertEqual(self._last_chat_messages(), [
            history[0], _msg("assistant", content="checking", tool_calls=[_call("a"), _call("b")]),
            _msg("tool", tool_call_id="b", content="b"), _msg("tool", tool_call_id="a", content="a")])

    def test_responses_ambiguous_history_keeps_message_boundaries(self):
        self.gateway.cfg["context_compress_threshold"] = 1.0
        for ids, outputs, boundary in [(["a"], ["b"], False), (["a", "b"], ["a"], False),
                                       (["a", "a"], ["a", "a"], False), ([""], [""], False),
                                       (["a"], ["a"], True), (["a", "b"], ["a", "a"], False)]:
            with self.subTest(ids=ids, outputs=outputs, boundary=boundary):
                history = [_msg("assistant", content="checking")]
                history.extend(dict(type="function_call", call_id=i, name="f", arguments="{}") for i in ids)
                if boundary:
                    history.append(_msg("user", content="new turn"))
                history.extend(dict(type="function_call_output", call_id=i, output=i) for i in outputs)
                status, _, _ = self.post("/v1/responses", dict(model="fake-model", input=history))
                self.assertEqual(status, 200)
                self.assertEqual(len(self._last_chat_messages()), len(history))

    def test_chat_endpoint_logs_arrival(self):
        status, _, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [_msg("user", content="hi")]}, stream=True)
        self.assertEqual(status, 200)
        self.assertIn("[req] POST /v1/chat/completions", self._logged())
        self.assertIn("[chat] in stream=True tools=0 msgs=1 split=0 orphan=0",
                      self._logged())

    def test_chat_passthrough_drops_empty_user_messages_upstream(self):
        # What New API sends after converting a Codex request that replayed
        # reasoning items: blank user messages between real turns. Loomy 400s
        # on those, so the upstream body must not contain them.
        self.gateway.cfg["context_compress_threshold"] = 1.0    # fixture model has a tiny window; 1.0 disables
        status, _, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [_msg("user", content="hi"), _msg("user", content=""),
                         _msg("assistant", content="ok"), _msg("user", content="  "),
                         _msg("user", content="go")]}, stream=True)
        self.assertEqual(status, 200)
        sent = [c for c in self.upstream.calls if c["path"].endswith("chat/completions")][-1]["body"]
        self.assertEqual(sent["messages"],
                         [_msg("user", content="hi"), _msg("assistant", content="ok"),
                          _msg("user", content="go")])
        self.assertIn("[chat] cleaned dropped_empty_user=2 merged_split_assistant=0",
                      self._logged())

    def test_chat_passthrough_merges_legacy_split_assistant_upstream(self):
        self.gateway.cfg["context_compress_threshold"] = 1.0    # 1.0 disables compression
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        status, _, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [_msg("user", content="go"),
                         _msg("assistant", content=None, tool_calls=[call]),
                         _msg("assistant", content="我先查日志"),
                         _msg("tool", tool_call_id="c1", content="out")]}, stream=True)
        self.assertEqual(status, 200)
        sent = [c for c in self.upstream.calls if c["path"].endswith("chat/completions")][-1]["body"]
        self.assertEqual(sent["messages"],
                         [_msg("user", content="go"),
                          _msg("assistant", content="我先查日志", tool_calls=[call]),
                          _msg("tool", tool_call_id="c1", content="out")])
        self.assertIn("merged_split_assistant=1 msgs=3 split=0 orphan=0",
                      self._logged())

    def test_chat_stream_success_log_has_finish_and_tools(self):
        def chunk(**delta):
            return dict(choices=[dict(index=0, delta=delta)])
        self.upstream.response_chunks = [
            chunk(reasoning_content="k"), chunk(content="hello"),
            chunk(tool_calls=[dict(index=0, id="c1", function=dict(name="f", arguments="{}"))]),
            dict(choices=[dict(index=0, delta={}, finish_reason="tool_calls")]),
            dict(choices=[], usage=dict(prompt_tokens=2, completion_tokens=4)),
        ]
        status, body, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": True,
            "messages": [_msg("user", content="hi")]}, stream=True)
        self.assertEqual(status, 200)
        self.assertIn(b"tool_calls", body)                    # relay stays byte-faithful
        self.assertIn("http=200 tok=2/4", self._logged())
        self.assertIn("stream finish=tool_calls tools=1 chars=5", self._logged())

    def test_chat_nonstream_success_log_has_finish_and_tools(self):
        status, _, _ = self.post("/v1/chat/completions", {
            "model": "fake-model", "stream": False,
            "messages": [_msg("user", content="hi")]})
        self.assertEqual(status, 200)
        self.assertIn("http=200 tok=3/5", self._logged())
        self.assertIn("finish=stop tools=0", self._logged())

    def test_unauthenticated_post_has_no_arrival_line(self):
        self.gateway.cfg["api_keys"] = ["secret-key"]
        with self.assertRaises(urllib.error.HTTPError):
            self.post("/v1/messages", {"model": "fake-model", "messages": [
                {"role": "user", "content": "hi"}]})
        self.assertNotIn("[req] POST", self._logged())
        self.assertIn("[auth] 拒绝 POST", self._logged())


if __name__ == "__main__":
    unittest.main()

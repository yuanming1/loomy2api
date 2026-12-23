import http.client
import json
import unittest
from tests.test_true_stream import _Harness


class ResponsesWireTest(_Harness, unittest.TestCase):
    def events(self, chunks=None):
        self.upstream.response_chunks = chunks
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            conn.request('POST', '/v1/responses', json.dumps(dict(model='fake-model', input='hi', stream=True)), {'Content-Type': 'application/json'})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            frames = response.read().decode().split('\n\n')
        finally:
            conn.close()
        events = []
        for frame in frames:
            if not frame.startswith('event: '):
                continue
            name, raw = frame.split('\ndata: ', 1)
            event = json.loads(raw)
            self.assertEqual(event.get('type'), name[7:])
            self.assertEqual(event['sequence_number'], len(events))
            events.append(event)
        self.assertEqual(events[0]['type'], 'response.created')
        self.assertEqual(events[-1]['type'], 'response.completed')
        final = events[-1]['response']
        self.assertEqual(final['id'], events[0]['response']['id'])
        for e in events:
            if e['type'] == 'response.output_item.done':
                self.assertEqual(final['output'][e['output_index']], e['item'])
        return events

    def test_new_api_data_only(self):
        events = self.events()
        deltas = {e['type']: e['delta'] for e in events if e['type'].endswith('.delta')}
        self.assertEqual(deltas['response.output_text.delta'], 'hello')
        self.assertEqual(deltas['response.reasoning_summary_text.delta'], 'think ')
        usage = events[-1]['response']['usage']
        self.assertEqual((usage['input_tokens'], usage['output_tokens'], usage['total_tokens']), (2, 4, 6))

    def test_mixed_tool_and_late_reasoning(self):
        def chunk(**delta):
            return dict(choices=[dict(index=0, delta=delta)])
        events = self.events([chunk(content='ok'), chunk(reasoning_content='late'),
            chunk(tool_calls=[dict(index=0, id='call_one', function=dict(name='weather', arguments='{' ))]),
            chunk(tool_calls=[dict(index=0, function=dict(arguments='}'))])])
        calls = [e for e in events if e['type'] == 'response.function_call_arguments.delta']
        self.assertEqual([e['delta'] for e in calls], ['{}'])
        items = events[-1]['response']['output']
        self.assertEqual([i['type'] for i in items], ['message', 'reasoning', 'function_call'])
        self.assertEqual(items[2]['call_id'], 'call_one')
        self.assertEqual(calls[0]['item_id'], items[2]['id'])

    def test_text_only_turn_is_not_auto_resumed(self):
        # A text-only reply after a tool result used to trigger a second upstream
        # request with a "continue" reminder when a regex judged the text an
        # action announcement. That band-aid is gone: one upstream call, one
        # completed response carrying the text as-is.
        self.upstream.response_chunks = [
            dict(choices=[dict(index=0, delta=dict(content='我先看看：'), finish_reason='stop')]),
            dict(choices=[], usage=dict(prompt_tokens=2, completion_tokens=3)),
        ]
        body = dict(model='fake-model', stream=True,
                    tools=[dict(type='function', name='inspect', parameters={'type': 'object'})],
                    tool_choice='auto',
                    input=[dict(role='user', content='check'),
                           dict(type='function_call', call_id='a', name='inspect', arguments='{}'),
                           dict(type='function_call_output', call_id='a', output='empty')])
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            conn.request('POST', '/v1/responses', json.dumps(body), {'Content-Type': 'application/json'})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            frames = response.read().decode().split('\n\n')
        finally:
            conn.close()
        names = [f.split('\ndata: ', 1)[0][7:] for f in frames if f.startswith('event: ')]
        self.assertEqual(names.count('response.completed'), 1)
        self.assertEqual(names[-1], 'response.completed')
        final = json.loads(next(f for f in reversed(frames)
                                if f.startswith('event: response.completed')).split('\ndata: ', 1)[1])
        self.assertEqual(final['response']['output_text'], '我先看看：')
        upstream_calls = [c for c in self.upstream.calls if c['path'].endswith('chat/completions')]
        self.assertEqual(len(upstream_calls), 1)

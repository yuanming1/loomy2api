import http.client
import json
import socket
import time
from types import SimpleNamespace
from unittest.mock import patch
from tests.test_true_stream import _Harness
from loomy2api.server import Handler
import unittest


class KeepaliveTest(_Harness, unittest.TestCase):
    def request(self):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        self.addCleanup(conn.close)
        conn.request('POST', '/v1/responses', json.dumps(dict(model='fake-model', input='hi', stream=True)), {'Content-Type': 'application/json'})
        return conn.getresponse()

    def test_slow_headers_and_slow_body(self):
        self.gateway.cfg['stream_ping_interval'] = 0.12
        self.upstream.header_delay = 0.65
        self.upstream.stream_delay = 0.65
        start = time.monotonic()
        resp = self.request()
        frames = [(time.monotonic()-start, json.loads(line[6:])) for line in resp if line.startswith(b'data: ')]
        self.assertLess(frames[0][0], 0.5)
        self.assertEqual(frames[0][1]['type'], 'response.created')
        self.assertEqual(frames[-1][1]['type'], 'response.completed')
        ticks = [t for t, e in frames if e['type'] == 'response.in_progress']
        self.assertTrue(any(t < 0.6 for t in ticks))
        self.assertTrue(any(0.75 < t < 1.3 for t in ticks))
        self.assertEqual([e['sequence_number'] for _, e in frames], list(range(len(frames))))

    def test_blocking_reader(self):
        self.gateway.cfg['stream_ping_interval'] = 0.1
        orig = Handler._read_stream_chunk
        def slow(*args, **kwargs):
            time.sleep(0.38)
            return orig(*args, **kwargs)
        with patch.object(Handler, '_read_stream_chunk', slow):
            events = [json.loads(line[6:])['type'] for line in self.request() if line.startswith(b'data: ')]
        self.assertGreaterEqual(events.count('response.in_progress'), 2)
        self.assertEqual(events[-1], 'response.completed')

    def test_header_failure(self):
        self.gateway.cfg.update(stream_ping_interval=0.1, max_retries=0)
        def fail(*a, **kw):
            time.sleep(0.4)
            raise TimeoutError('test')
        with patch.object(self.gateway.models_client, 'stream_open', fail):
            r = self.request()
            self.assertEqual(r.status, 200)
            body = r.read()
        self.assertNotIn(b'HTTP/1.', body)
        self.assertEqual([json.loads(l[6:])['type'] for l in body.splitlines() if l.startswith(b'data: ')][-1], 'response.failed')

    def test_fast_failure(self):
        with patch.object(self.gateway.models_client, 'stream_open', side_effect=TimeoutError('test')):
            self.assertEqual(self.request().status, 502)

    def test_chunked_reader_deadline(self):
        a,b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        b.sendall(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n')
        response = http.client.HTTPResponse(a)
        self.addCleanup(response.close)
        response.begin()
        handler = SimpleNamespace(gateway=self.gateway, _client_gone=lambda: False)
        conn = SimpleNamespace(sock=a)
        self.assertEqual(Handler._read_stream_chunk(handler, conn, response, 0.5, 1), b'abc')
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            Handler._read_stream_chunk(handler, conn, response, 0.12, 1)
        self.assertLess(time.monotonic()-start, 0.4)

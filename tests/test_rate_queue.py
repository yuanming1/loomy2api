import http.client
import json
import threading
import time
import unittest
from email.utils import formatdate
from tests.test_true_stream import _Harness
from loomy2api.pool import RateLimited, PoolError, retry_deadline


class QueueTest(_Harness, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.pool = self.gateway.pool
        self.pool.get('b').enabled = False
        self.acc = self.pool.get('a')
        self.gateway.cfg['stream_ping_interval'] = 0.1

    def call(self, model='fake-model', stream=True, path='/v1/responses'):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=4)
        try:
            c.request('POST', path, json.dumps(dict(input='hi', model=model, stream=stream)), {'Content-Type':'application/json'})
            r = c.getresponse()
            return r.status, r.getheader('Retry-After'), r.read()
        finally:
            c.close()

    def test_isolation_and_reset(self):
        a = self.acc
        for seconds in (30,60,120,240,300,300):
            self.pool.report_failure(a,429,model='one')
            record = a.model_cooldowns['one']
            self.assertAlmostEqual(record['until'] - time.time(), seconds, delta=1)
            self.assertTrue(a.healthy_for_model('two'))
            self.pool.report_success(a,model='two')
            self.assertTrue(a.model_cooled('one'))
            record['until'] = time.time()-1
        self.pool.report_success(a,model='one')
        self.pool.report_failure(a,429,model='one')
        self.assertEqual(a.model_cooldowns['one']['hits'],1)

    def test_sticky_and_hard(self):
        self.pool.sticky.bind('s',self.acc.name)
        self.pool.report_failure(self.acc,429,model='one')
        with self.assertRaises(RateLimited):
            self.pool.acquire(model='one',session_key_value='s',wait=0)
        self.pool.report_failure(self.acc,402,model='one')
        with self.assertRaises(PoolError):
            self.pool.acquire(model='two',wait=0)

    def test_retry_after(self):
        now=time.time()
        self.assertAlmostEqual(retry_deadline({'retry-after':'600'}),now+600,delta=1)
        self.assertAlmostEqual(retry_deadline({'Retry-After':formatdate(now+120,usegmt=True)}),now+120,delta=1)
        self.assertIsNone(retry_deadline({'Retry-After':'invalid'}))
        self.pool.report_failure(self.acc,429,model='one',reset_at=now+600)
        self.assertEqual(self.acc.model_cooldowns['one']['until'],now+600)

    def test_live_queue(self):
        held=self.pool.acquire(model='fake-model')
        timer=threading.Timer(.45,self.pool.release,args=(held,));timer.start()
        try:
            status,_,data=self.call()
            self.assertEqual(status,200)
            self.assertIn(b'response.in_progress',data)
            self.assertIn(b'response.completed',data)
        finally:
            timer.join()

    def test_429_and_recovery(self):
        self.gateway.cfg["max_retries"] = 0
        self.gateway.cfg['soft_rate_base_seconds']=0.45
        self.upstream.reject_with['fake-model']=(429,'slow down')
        status,delay,data=self.call()
        self.assertEqual((status,delay),(429,'1'))
        self.assertIn(b'rate_limit_error',data)
        self.upstream.reject_with.clear()
        t=time.monotonic();status,_,data=self.call()
        self.assertGreater(time.monotonic()-t,0.30)
        self.assertIn(b'response.completed',data)
        self.assertFalse(self.acc.model_cooled('fake-model'))

    def test_nonstream(self):
        self.upstream.reject_with['fake-model']=(429,'slow down')
        self.assertEqual(self.call(stream=False)[:2],(429,'30'))
        self.assertEqual(self.pool.inflight.snapshot(),{})

    def test_passthrough_release(self):
        self.assertEqual(self.call(path='/v1/embeddings',stream=False)[0],200)
        self.assertEqual(self.pool.inflight.snapshot(),{})

    def test_busy_health(self):
        held = self.pool.acquire(model='fake-model')
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=4)
        try:
            c.request('GET', '/health')
            info = json.loads(c.getresponse().read())
            self.assertEqual((info['status'], info['healthy'], info['usable_accounts']), ('ok',1,0))
        finally:
            c.close()
            self.pool.release(held)

    def test_rejection_disconnect(self):
        from unittest.mock import Mock
        from loomy2api.server import Handler
        handler = Mock(gateway=self.gateway)
        resp = Mock(status=429, headers={'Retry-After':'99'})
        resp.read.side_effect = http.client.IncompleteRead(b'')
        held = self.pool.acquire(model='fake-model')
        Handler._read_rejection(handler, Mock(), resp, held, 'fake-model')
        self.assertEqual(self.pool.inflight.snapshot(), {})
        self.assertTrue(held.model_cooled('fake-model'))

    def test_retry_with_timing(self):
        from unittest.mock import patch
        self.gateway.cfg['soft_rate_base_seconds'] = .5
        self.upstream.reject_with['fake-model'] = (429, 'TPM exceeded secret-password')
        reject = self.upstream._reject
        def once(*args):
            self.upstream.reject_with.clear()
            return reject(*args)
        self.upstream._reject = once
        logs = []
        with patch.object(self.gateway, 'log', logs.append):
            status, _, data = self.call()
        self.assertEqual(status, 200)
        self.assertIn(b'response.completed', data)
        self.assertIn(b'response.in_progress', data)
        text = '\n'.join(logs)
        for key in ['start=', 'upstream_429=', 'resume=', 'attempt=2', 'end=', 'total=', 'reason=tpm', '+08:00', 'queue=', 'known_tokens=']:
            self.assertIn(key, text)
        self.assertNotIn('secret-password', text)
        self.assertEqual(self.pool.inflight.snapshot(), {})

    def test_retry_bounded(self):
        self.gateway.cfg['soft_rate_base_seconds'] = .35
        self.upstream.reject_with['fake-model'] = (429, 'slow down')
        _, _, data = self.call()
        self.assertIn(b'response.failed', data)
        self.assertNotIn(b'response.completed', data)
        self.assertEqual(len([c for c in self.upstream.calls if c['path'].endswith('chat/completions')]), 2)
        self.assertFalse(self.pool.inflight.snapshot())

    def test_long_cooldown(self):
        self.gateway.cfg['soft_rate_base_seconds'] = 600
        self.gateway.cfg['soft_rate_max_seconds'] = 600
        self.upstream.reject_with['fake-model'] = (429, 'slow down')
        self.assertEqual(self.call()[:2], (429, '600'))

    def test_trace_filter(self):
        from loomy2api.server import _trace_id, _rate_detail
        self.assertEqual(_trace_id('a6aa1541ce5fab44-SIN'), 'a6aa1541ce5fab44-SIN')
        self.assertEqual(_trace_id('bad\nline'), '-')
        self.assertNotIn('secret', _rate_detail(b'{"message":"secret"}', {'x-ratelimit-remaining-tokens':'secret'}))

"""Check the Requests page keeps only operational metrics."""
import json
import unittest
import urllib.error
import urllib.request

from serve.monitor import Monitor, clear, gather


class _Svc:
    """The minimum the monitor touches: a lock, a name, a loaded flag, live requests."""

    def __init__(self):
        import threading
        self.status_lock = threading.Lock()
        self.model = "test-model"
        self.live_reqs = {}

    def loaded(self):
        return True


def _monitor():
    return Monitor(_Svc())


class MonitorTest(unittest.TestCase):
    def test_without_a_request_it_is_transparent(self):
        mon = _monitor()                                # no begin() on this thread: nothing to record into
        self.assertEqual(list(mon.capture(iter([{"choices": [{"delta": {"content": "hi"}}]}]), "openai")),
                         [{"choices": [{"delta": {"content": "hi"}}]}])
        mon.json(200, {"ok": True})
        mon.finish()
        self.assertEqual(mon.snapshot()["requests"], [])

    def test_streams_pass_through_without_content_in_live_or_finished_records(self):
        for api, path, events in (
            ("openai", "/v1/chat/completions", [
                {"choices": [{"delta": {"reasoning_content": "private-thought", "content": "private-text",
                                        "tool_calls": [{"function": {"arguments": "private-args"}}]}}]},
                {"usage": {"completion_tokens": 4, "extra": "private-usage"}}]),
            ("responses", "/v1/responses", [
                {"type": "response.output_text.delta", "delta": "private-delta"},
                {"type": "response.function_call_arguments.delta", "delta": "private-args"},
                {"type": "response.completed", "response": {"usage": {"output_tokens": 4}}}]),
            ("anthropic", "/v1/messages", [
                ("content_block_start", {"content_block": {"type": "tool_use", "name": "private-name"}}),
                ("content_block_delta", {"delta": {"type": "input_json_delta", "partial_json": "private-args"}}),
                ("message_delta", {"usage": {"output_tokens": 4}})]),
        ):
            with self.subTest(api=api):
                mon = _monitor()
                rec = mon.begin(path, stream=True)
                for expected, actual in zip(events, mon.capture(iter(events), api), strict=True):
                    self.assertIs(expected, actual)
                    self.assertNotIn("private-", repr(mon.records))
                    self.assertNotIn("private-", repr(mon.snapshot(rec["id"])))
                mon.finish()
                self.assertIsNotNone(rec["first_token_s"])
                self.assertIn(4, rec["usage"].values())
                self.assertNotIn("private-", repr(mon.snapshot()))

    def test_json_keeps_only_known_numeric_fields(self):
        mon = _monitor()
        rec = mon.begin("/v1/chat/completions", stream=False)
        mon.json(200, {"choices": [{"message": {"content": "private-reply"}}],
                       "usage": {"prompt_tokens": 9, "input_tokens": "private-type",
                                 "prompt_tokens_details": {"cached_tokens": 4, "extra": "private-extra"}},
                       "timings": {"generated": 5, "decode_ms": 100, "extra": "private-time"}})
        mon.finish()
        detail = mon.snapshot(rec["id"])
        self.assertEqual(detail["usage"], {"prompt_tokens": 9, "prompt_tokens_details": {"cached_tokens": 4}})
        self.assertEqual(detail["timings"]["predicted_per_second"], 50)
        detail["usage"]["prompt_tokens_details"]["cached_tokens"] = 99
        self.assertEqual(rec["usage"]["prompt_tokens_details"]["cached_tokens"], 4)
        self.assertNotIn("private-", repr(mon.records))

    def test_errors_exclude_message_and_last_timing_extras(self):
        mon = _monitor()
        mon.svc.last_timings = {"prompt_ms": 5, "extra": "private-data"}
        rec = mon.begin("/v1/messages", stream=False)
        mon.json(400, {"error": {"message": "private-error"}})
        mon.finish()
        self.assertEqual(rec["state"], "error")
        self.assertEqual(rec["http_status"], 400)
        self.assertNotIn("private-", repr(mon.records))

    def test_gather_merges_every_model_newest_first(self):
        a, b = _monitor(), _monitor()
        a.svc.model, b.svc.model = "alpha", "beta"
        one = a.begin("/v1/chat/completions", stream=False)
        a.finish()
        two = b.begin("/v1/messages", stream=False)
        b.finish()
        one["started_at"], two["started_at"] = 1.0, 2.0
        a.svc.monitor, b.svc.monitor = a, b
        got = gather([a.svc, b.svc])
        self.assertNotIn("enabled", got)
        self.assertEqual([(r["model"], r["id"]) for r in got["requests"]], [("beta", two["id"]), ("alpha", one["id"])])
        self.assertEqual(gather([a.svc, b.svc], two["id"])["id"], two["id"])
        self.assertIsNone(gather([a.svc, b.svc], "deadbeef0000"))

    def test_clear_drops_finished_keeps_running_until_they_finish(self):
        a, b = _monitor(), _monitor()
        a.svc.monitor, b.svc.monitor = a, b
        done = a.begin("/v1/chat/completions", stream=False)
        a.finish()
        running = b.begin("/v1/chat/completions", stream=True)
        self.assertEqual(clear([a.svc, b.svc]), {"remaining": 1})
        self.assertEqual(a.snapshot()["requests"], [])
        self.assertEqual([r["id"] for r in b.snapshot()["requests"]], [running["id"]])
        list(b.capture(iter([{"choices": [{"delta": {"content": "private"}}]}]), "openai"))
        self.assertNotIn("private", repr(running))
        b.finish()
        self.assertEqual(b.snapshot()["requests"], [])
        self.assertNotIn(done["id"], [r["id"] for r in a.snapshot()["requests"]])

    def test_concurrent_metrics_stay_separate_and_clear_safely(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        mon = _monitor()
        ready = Barrier(5, timeout=10)
        cleared = Barrier(5, timeout=10)

        def run(count):
            record = mon.begin("/v1/chat/completions", stream=True)
            chunk = {"choices": [{"delta": {"content": "private-token"}}], "usage": {"completion_tokens": count}}
            list(mon.capture(iter([chunk]), "openai"))
            ready.wait()
            cleared.wait()
            mon.finish()
            return record["usage"]["completion_tokens"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(run, n) for n in range(4)]
            ready.wait()
            snapshot = mon.snapshot()
            remaining = mon.clear()
            cleared.wait()
            self.assertEqual(remaining, 4)
            self.assertNotIn("private-", repr(snapshot))
            self.assertEqual([job.result() for job in jobs], list(range(4)))
        self.assertEqual(mon.snapshot()["requests"], [])

    def test_an_unauthenticated_get_is_answered_once(self):
        """One HTTP/1.0 request gets one reply; a second 401 on the same connection confuses clients."""
        import socket
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        svc.monitor.begin("/v1/chat/completions", stream=False)
        svc.monitor.finish()
        httpd = serve(svc, port=0)
        try:
            sock = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=10)
            try:
                sock.sendall(b"GET /api/monitor HTTP/1.0\r\n\r\n")
                resp = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    resp += chunk
            finally:
                sock.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(resp.count(b"HTTP/1."), 1, resp)   # the bug sent a second 401 after the first
        self.assertIn(b"401", resp)

    def test_clear_endpoint_needs_the_key(self):
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        svc.monitor.begin("/v1/chat/completions", stream=False)
        svc.monitor.finish()
        httpd = serve(svc, port=0)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/monitor/clear"
        try:
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(urllib.request.Request(url, data=b"{}", method="POST"), timeout=10)
            self.assertEqual(e.exception.code, 401)
            e.exception.close()
            self.assertEqual(len(svc.monitor.snapshot()["requests"]), 1)
            req = urllib.request.Request(url, data=b"{}", method="POST",
                                         headers={"Authorization": "Bearer k3y", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read()), {"remaining": 0})
            self.assertEqual(svc.monitor.snapshot()["requests"], [])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_refusal_with_a_body_keeps_its_answer(self):
        # A refusal answered without reading the request's body leaves unread bytes in the receive buffer;
        # a connection closed that way is reset on Windows and the client can lose the answer (the flake
        # behind the tests above). Every refusal must arrive.
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        httpd = serve(svc, port=0)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/monitor/clear"
        try:
            for headers, want in (({"Content-Type": "application/json"}, 401),
                                  ({"Content-Type": "text/plain"}, 401),
                                  ({"Content-Type": "text/plain", "Authorization": "Bearer k3y"}, 415),
                                  ({"Content-Type": "application/json", "Authorization": "Bearer k3y",
                                    "Origin": "http://evil.example.com"}, 403)):
                for _ in range(25):
                    req = urllib.request.Request(url, data=b"{}", method="POST", headers=headers)
                    with self.assertRaises(urllib.error.HTTPError) as e:
                        urllib.request.urlopen(req, timeout=10)
                    self.assertEqual(e.exception.code, want, headers)
                    e.exception.read()
                    e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class StreamedOutcome(unittest.TestCase):
    """How the request list shows a streamed request that failed, finished or lost its client, on each API."""
    BODIES = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"},
              "/v1/messages": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
              "/v1/responses": {"input": "hi"}}

    @classmethod
    def setUpClass(cls):
        import threading
        from pathlib import Path

        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        class Engine(MockEngine):
            error = None                                # raised after the first tokens
            hold = False                                # wait for the client to leave after them
            sent = threading.Event()                    # they are on their way to the client

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                yield from self.tok.encode("</think>\n\npartial")
                self.sent.set()
                if self.hold:
                    self.left = cancel.wait(20)
                if self.error is not None:
                    raise self.error

        tok = ByteTokenizer()
        cls.engine = Engine(tok, "", max_context=4096)
        root = Path(__file__).resolve().parents[2]
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def ask(self, path, error=None, hold=False):
        """(the stream's text, the finished record); with `hold` the client leaves in the middle."""
        import time
        self.engine.sent.clear()
        self.engine.error, self.engine.hold, self.engine.left = error, hold, False
        self.svc.monitor.clear()
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     json.dumps({"model": "basalt", "stream": True, **self.BODIES[path]}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
            text = "" if hold else r.read().decode()
            self.assertTrue(self.engine.sent.wait(20))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:              # the record closes just after the reply's last byte
            rows = self.svc.monitor.snapshot()["requests"]
            if rows and rows[0]["finished_at"] is not None:
                return text, self.svc.monitor.snapshot(rows[0]["id"])
            time.sleep(0.01)
        self.fail("the request did not finish")

    def test_a_stream_that_fails_is_an_error(self):
        from serve.engine.errors import EngineDied, EngineError
        endings = {
            "/v1/chat/completions": 'data: {"error": {"type": "server_error", "message": "%s"}}\n\ndata: [DONE]\n\n',
            "/v1/messages": 'event: error\ndata: {"type": "error", "error": {"type": "api_error", "message": "%s"}}\n\n'}
        for error, status, message in (
                (EngineDied("the engine ended"), 503, "the engine ended; the next request restarts it"),
                (EngineError("a device wait timed out"), 500, "a device wait timed out")):
            for path in self.BODIES:
                with self.subTest(path=path, status=status):
                    text, rec = self.ask(path, error)
                    if path in endings:
                        self.assertTrue(text.endswith("\n\n" + endings[path] % message), text[-400:])
                    else:
                        name, _, data = text.rstrip("\n").rpartition("\n\n")[2].partition("\ndata: ")
                        self.assertEqual(name, "event: response.failed")
                        self.assertNotIn("event: error", text)
                        self.assertEqual(json.loads(data)["response"]["error"], {"code": "server_error", "message": message})
                    self.assertEqual((rec["state"], rec["http_status"]), ("error", status))
                    self.assertTrue({"error", "output", "response"}.isdisjoint(rec))
                    self.assertNotIn(message, json.dumps(rec))

    def test_a_stream_that_finishes_is_completed(self):
        for path in self.BODIES:
            with self.subTest(path=path):
                _, rec = self.ask(path)
                self.assertTrue({"error", "output", "response"}.isdisjoint(rec))
                self.assertEqual((rec["state"], rec["http_status"]), ("completed", 200))

    def test_a_client_that_leaves_is_no_error(self):
        for path in self.BODIES:
            with self.subTest(path=path):
                _, rec = self.ask(path, hold=True)
                self.assertTrue(self.engine.left)
                self.assertEqual((rec["state"], rec["http_status"]), ("completed", 200))
                self.assertTrue({"error", "output", "response"}.isdisjoint(rec))


if __name__ == "__main__":
    unittest.main()

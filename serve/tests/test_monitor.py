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


if __name__ == "__main__":
    unittest.main()

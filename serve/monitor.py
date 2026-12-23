"""Bounded per-model request metrics for the Requests page."""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from copy import deepcopy

RECORDS = 100
_USAGE = ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens",
          "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
_TIMINGS = ("prompt_ms", "decode_ms", "predicted_per_second", "generated", "cache_n")


def _numbers(source, keys):
    """Only copy finite numbers under known keys, including inside usage details."""
    if not isinstance(source, dict):
        return {}
    result = {}
    for key in keys:
        value = source.get(key)
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            result[key] = value
    return result


def _metrics(record, obj):
    if not isinstance(obj, dict):
        return
    usage = obj.get("usage")
    if isinstance(usage, dict):
        record["usage"].update(_numbers(usage, _USAGE))
        for key, field in (("prompt_tokens_details", "cached_tokens"),
                           ("completion_tokens_details", "reasoning_tokens")):
            detail = _numbers(usage.get(key), (field,))
            if detail:
                record["usage"][key] = detail
    record["timings"].update(_numbers(obj.get("timings"), _TIMINGS))


class Monitor:
    """Track request lifetimes without storing client or model content."""

    def __init__(self, svc):
        self.svc = svc
        self.records = deque(maxlen=RECORDS)
        self.trace = threading.local()                  # .record: this request's record (thread per connection)
        self.lock = svc.status_lock

    def begin(self, path: str, *, stream: bool):
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": self.svc.model,
                  "started_at": time.time(), "finished_at": None, "state": "queued",
                  "stream": stream, "http_status": None, "usage": {}, "timings": {},
                  "wallclock_s": None, "first_token_s": None, "_clock": time.perf_counter()}
        with self.lock:
            self.records.append(record)
        self.trace.record = record
        return record

    def clear(self) -> int:
        """Forget the finished requests; those still running stay until they finish. Returns how many remain."""
        with self.lock:
            running = [r for r in self.records if r["finished_at"] is None]
            for record in running:
                record["_cleared"] = True               # finish() drops it
            self.records.clear()
            self.records.extend(running)
            return len(running)

    def finish(self):
        record = getattr(self.trace, "record", None)
        if record is None:
            return
        with self.lock:
            if record.get("_cleared") and record in self.records:
                self.records.remove(record)
            record["finished_at"] = time.time()
            record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
            if record["http_status"] is None:
                record["http_status"] = 200
            if record["state"] != "error":
                record["state"] = "completed"
            if not record["timings"]:
                record["timings"] = _numbers(getattr(self.svc, "last_timings", None), _TIMINGS)
        self.trace.record = None

    def capture(self, items, api: str):
        """Pass chunks through unchanged and measure the first generated token."""
        record = getattr(self.trace, "record", None)
        if record is None:
            yield from items
            return
        try:
            for item in items:
                if item is not None:
                    self._observe(record, api, item)
                yield item
        finally:
            close = getattr(items, "close", None)
            if close is not None:
                close()

    def _observe(self, record, api, item):
        first = record["first_token_s"] is None
        token = False
        obj = item
        if api == "anthropic" and isinstance(item, tuple) and len(item) == 2:
            name, obj = item
            if not isinstance(obj, dict):
                return
            delta = obj.get("delta")
            block = obj.get("content_block")
            token = (isinstance(delta, dict) and any(delta.get(k) for k in ("text", "thinking", "partial_json"))
                     or isinstance(block, dict) and block.get("type") == "tool_use")
            if name == "message_start":
                obj = obj.get("message")
        elif api == "responses" and isinstance(item, dict):
            kind = item.get("type")
            token = (kind in ("response.output_text.delta", "response.reasoning_text.delta",
                              "response.reasoning_summary_text.delta", "response.function_call_arguments.delta")
                     and bool(item.get("delta")))
            if kind == "response.output_item.added":
                part = item.get("item")
                token = isinstance(part, dict) and part.get("type") == "function_call"
            obj = item.get("response")
        elif api == "openai" and isinstance(item, dict):
            choices = item.get("choices")
            if first and isinstance(choices, list) and choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta")
                token = isinstance(delta, dict) and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))
        if not (first and token) and not (isinstance(obj, dict) and ("usage" in obj or "timings" in obj)):
            return
        with self.lock:
            if first and token:
                record["first_token_s"] = round(time.perf_counter() - record["_clock"], 3)
                record["state"] = "generating"
            _metrics(record, obj)

    def json(self, code: int, obj) -> None:
        record = getattr(self.trace, "record", None)
        if record is None:
            return
        with self.lock:
            record["http_status"] = code
            if code >= 400:
                record["state"] = "error"
            else:
                _metrics(record, obj)

    @staticmethod
    def _snapshot(record):
        out = deepcopy({k: v for k, v in record.items() if not k.startswith("_")})
        timings = out["timings"]
        if "predicted_per_second" not in timings and timings.get("decode_ms") and "generated" in timings:
            timings["predicted_per_second"] = round(timings["generated"] * 1000 / timings["decode_ms"], 1)
        return out

    def snapshot(self, request_id: str | None = None):
        """This model's records, newest first; with an id, that one record in full, or None."""
        with self.lock:
            if request_id:
                for record in reversed(self.records):
                    if record["id"] == request_id:
                        return self._snapshot(record)
                return None
            in_flight = len(getattr(self.svc, "live_reqs", {}) or {})
            return {"requests": [self._snapshot(r) for r in reversed(self.records)], "in_flight": in_flight}


def clear(services) -> dict:
    """Clear every configured model's finished requests; the count left are those still in flight."""
    return {"remaining": sum(svc.monitor.clear() for svc in services)}


def gather(services, request_id: str | None = None):
    """The monitor's answer over every configured model: one list, newest first, each record naming its model."""
    if request_id:
        for svc in services:
            found = svc.monitor.snapshot(request_id)
            if found is not None:
                return found
        return None
    parts = [svc.monitor.snapshot() for svc in services]
    requests = sorted((r for part in parts for r in part["requests"]), key=lambda r: r["started_at"], reverse=True)
    return {"requests": requests,
            "in_flight": sum(part["in_flight"] for part in parts), "capacity": RECORDS * len(services)}

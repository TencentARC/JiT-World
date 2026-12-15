"""DeepSeek JSON planning and bounded conversation history."""

import json
import time
from copy import deepcopy
from threading import Lock, local
from pathlib import Path
from urllib.request import Request, urlopen


def decode_model_json(final):
    """Accept a complete object or an EOF-truncated closing bracket, never invent values."""
    candidate = final[final.index("{") :].strip().removesuffix("```").rstrip()
    try:
        return json.JSONDecoder().raw_decode(candidate)[0]
    except json.JSONDecodeError as exc:
        if exc.pos < len(candidate) - 1:
            raise
        stack = []
        quoted = False
        escaped = False
        for char in candidate:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "{[":
                stack.append("}" if char == "{" else "]")
            elif char in "}]":
                if not stack or stack.pop() != char:
                    raise exc
        if quoted or not stack:
            raise
        return json.loads(candidate + "".join(reversed(stack)))


class Planner:
    backend = "deepseek"

    def __init__(self, key, output, endpoint, model_name):
        self.key = key
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.endpoint = endpoint.rstrip("/")
        self.identity = dict(
            model_name=model_name, backend=self.backend, endpoint=self.endpoint
        )
        log = self.output / "llm_calls.json"
        self.calls = json.loads(log.read_text()) if log.exists() else []
        self._guard = Lock()
        self._conversations = {}
        self._last_call = local()
        (self.output / "model_identity.json").write_text(
            json.dumps(self.identity, indent=2)
        )

    @property
    def last_call(self):
        return getattr(self._last_call, "record", None)

    def request(self, route, payload):
        request = Request(
            self.endpoint + route,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
            },
        )
        with urlopen(request, timeout=90) as response:
            return json.load(response)

    def ask(
        self,
        purpose,
        instructions,
        state,
        max_new_tokens=4096,
        conversation_id="world/legacy",
        output_schema=None,
    ):
        import re

        parts = conversation_id.split("/")
        if (
            parts[0] != "world"
            or len(parts) != 2
            or any(not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", p) for p in parts)
        ):
            raise ValueError("Invalid conversation ID")
        with self._guard:
            lock = self._conversations.setdefault(conversation_id, Lock())
        with lock:
            return self._ask(
                purpose,
                instructions,
                state,
                max_new_tokens,
                conversation_id,
                parts,
                output_schema,
            )

    def _ask(
        self,
        purpose,
        instructions,
        state,
        max_new_tokens,
        conversation_id,
        parts,
        output_schema,
    ):
        path = self.output / "conversations" / Path(*parts).with_suffix(".json")
        history = json.loads(path.read_text())["messages"] if path.exists() else []

        recent = []
        chars = 0
        for i in range(len(history) - 2, -1, -2):
            pair = history[i : i + 2]
            size = sum(len(m["content"]) for m in pair)
            if len(recent) >= 12 or chars + size > 20000:
                break
            recent = pair + recent
            chars += size

        if purpose.startswith("live_region"):
            recent = []
        system = {
            "role": "system",
            "content": (
                "You plan a persistent simulated world. Respect spatial constraints and existing objects. "
                "Return exactly the requested JSON object. Use concise English for descriptive fields. "
                "Preserve required IDs and enums."
            ),
        }
        user = {
            "role": "user",
            "content": instructions
            + "\nSTATE:\n"
            + json.dumps(state, ensure_ascii=False),
        }
        start = time.perf_counter()
        payload = dict(
            model=self.model_name,
            messages=[system, *recent, user],
            temperature=0.65
            if purpose
            in ("live_region", "live_region_town_layout", "live_region_landscape")
            or purpose.startswith("live_region_interior")
            else 0,
            max_tokens=max_new_tokens,
            thinking={"type": "disabled"},
            response_format={"type": "json_object"},
        )
        if output_schema is not None:
            payload["messages"][-1] = {
                **user,
                "content": user["content"]
                + "\nOutput JSON matching this schema:\n"
                + json.dumps(output_schema, separators=(",", ":"), ensure_ascii=False),
            }
        self._last_call.record = None
        response = self.request("/chat/completions", payload)
        seconds = time.perf_counter() - start
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        final = raw.split("</think>")[-1].strip()
        record = {
            "purpose": purpose,
            "conversation_id": conversation_id,
            "seconds": seconds,
            "model": self.model_name,
            "backend": self.backend,
            "usage": response.get("usage"),
            "finish_reason": choice.get("finish_reason"),
            "context_exchanges": len(recent) // 2,
            "state": deepcopy(state),
            "instructions": instructions,
            "final": final,
            "enable_thinking": False,
        }
        self._last_call.record = record
        with self._guard:
            self.calls.append(record)
            log = self.output / "llm_calls.tmp"
            log.write_text(json.dumps(self.calls, ensure_ascii=False, indent=2))
            log.replace(self.output / "llm_calls.json")
        if "{" not in final:
            raise ValueError(f"DeepSeek did not return JSON: {purpose}")
        result = decode_model_json(final)
        history.extend([user, {"role": "assistant", "content": final}])
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        pending.write_text(
            json.dumps(
                {
                    "conversation_id": conversation_id,
                    "model": self.model_name,
                    "messages": history,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        pending.replace(path)
        model_label = self.backend
        print(f"{model_label} {conversation_id} {purpose}: {seconds:.2f}s", flush=True)
        return result

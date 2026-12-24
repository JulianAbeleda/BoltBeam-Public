"""The OpenAI wire formats a client speaks to a server (chat completions, responses), read from a stream: the reply as
the model produced it, with everything the server makes up per request (ids, call ids, timestamps) left out, so two
runs that decoded the same tokens give the same reply and the same sha256. Engine-blind: an engine's own extras (its
timings) are read by its replay adapter (collectors/replay.REPLAY_ENGINES)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

PATHS = {"/v1/chat/completions": "chat", "/chat/completions": "chat", "/v1/responses": "responses", "/responses": "responses"}


def kind(path:str) -> str | None:
  """The wire a request path speaks, or None (not a model request: forwarded, never recorded)."""
  return PATHS.get(path.split("?", 1)[0])


def completion(lines) -> dict[str, Any]:
  """Strict, non-streaming text completion for direct token recordings only."""
  try:
    event = json.loads(b"".join(lines))
    choice, = event["choices"]
    usage = event["usage"]
    if (event.get("error") is not None or event.get("object") != "text_completion"
        or not isinstance(event["choices"], list) or not isinstance(choice, dict)
        or not isinstance(choice.get("text"), str) or not choice["text"]
        or type(choice.get("index")) is not int or choice["index"] != 0
        or choice.get("finish_reason") not in ("stop", "length")
        or not isinstance(usage, dict)):
      raise ValueError("expected one nonempty text choice and usage")
    return event
  except (KeyError, TypeError, ValueError, AttributeError) as exc:
    raise ValueError(f"invalid direct /v1/completions reply: {exc}") from None


def events(lines) -> list[dict[str, Any]]:
  """The JSON events of a server-sent-event stream (its "data:" lines), or the one JSON body of a non-streamed reply."""
  out, raw = [], []
  for line in lines:
    s = line.decode(errors="replace").strip() if isinstance(line, bytes) else line.strip()
    raw.append(s)
    if s.startswith("data:") and s[5:].strip() != "[DONE]":
      try:
        out.append(json.loads(s[5:]))
      except ValueError:
        continue
  if not out:
    try:
      out = [json.loads("".join(raw))]
    except ValueError:
      pass
  return out


def produced(event:dict[str, Any]) -> bool:
  """Whether an event carries model output (its first one is the first token's arrival)."""
  if isinstance(event.get("delta"), str) and event["delta"]:
    return True
  for c in event.get("choices") or []:
    d = c.get("delta") or {}
    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
      return True
  return False


def _chat(evs:list[dict[str, Any]]) -> dict[str, Any]:
  text, reasoning, calls = [], [], {}
  for e in evs:
    for c in e.get("choices") or []:
      d = c.get("delta") or c.get("message") or {}
      text.append(d.get("content") or "")
      reasoning.append(d.get("reasoning_content") or "")
      for n, tc in enumerate(d.get("tool_calls") or []):
        f = tc.get("function") or {}
        slot = calls.setdefault(tc.get("index", n), {"name": "", "arguments": ""})
        slot["name"] += f.get("name") or ""
        slot["arguments"] += f.get("arguments") or ""
  return {"text": "".join(text), "reasoning": "".join(reasoning), "calls": [calls[k] for k in sorted(calls)]}


def _responses(evs:list[dict[str, Any]]) -> dict[str, Any]:
  done = next((e["response"] for e in reversed(evs) if e.get("type") == "response.completed" and isinstance(e.get("response"), dict)),
              next((e for e in evs if e.get("object") == "response"), {}))
  text, reasoning, calls = [], [], []
  for item in done.get("output") or []:
    if item.get("type") == "message":
      text += [p.get("text") or "" for p in item.get("content") or []]
    elif item.get("type") == "reasoning":
      reasoning += [p.get("text") or "" for p in item.get("content") or []]
    elif item.get("type") == "function_call":
      calls.append({"name": item.get("name") or "", "arguments": item.get("arguments") or ""})
  return {"text": "".join(text), "reasoning": "".join(reasoning), "calls": calls}


def reply(path:str, evs:list[dict[str, Any]]) -> dict[str, Any]:
  """The reply of a request on path: its text, its reasoning and its tool calls (name, arguments), ids left out."""
  return (_responses if kind(path) == "responses" else _chat)(evs)


def canonical(r:dict[str, Any]) -> str:
  """One string per reply, the same for the same output: what a reply's sha256 is taken over."""
  return json.dumps(r, sort_keys=True, ensure_ascii=False)


def sha256(r:dict[str, Any]) -> str:
  return hashlib.sha256(canonical(r).encode()).hexdigest()


def seeded(path:str, body:dict[str, Any], said:list[tuple[str, str]]) -> dict[str, Any]:
  """The request with a saved history (said: (role, text) in order) put after its leading instructions (system and
  developer items) and before the client's first own item, so it is the same prefix in every request of a run."""
  wire, key = kind(path), "input" if kind(path) == "responses" else "messages"
  items = body[key] if isinstance(body.get(key), list) else [{"role": "user", "content": body[key]}]
  at = next((n for n, x in enumerate(items) if x.get("role") not in ("system", "developer")), len(items))
  past = [{"role": r, "content": t} if wire == "chat" else
          {"type": "message", "role": r, "content": [{"type": "output_text" if r == "assistant" else "input_text", "text": t}]} for r, t in said]
  return {**body, key: items[:at] + past + items[at:]}


def hidden(line:bytes, n:int) -> bytes:
  """A reply's line with n tokens taken off the prompt tokens its usage reports: what the client itself sent (a client
  that counted the seed as its own would act on it: compact its history, refuse). Any other line as it came."""
  at = line.find(b"{")
  try:
    e = json.loads(line[at:]) if at >= 0 and b'"usage"' in line else {}
  except ValueError:
    return line
  if not (u := e.get("usage") or (e.get("response") or {}).get("usage")):
    return line
  for d, k in [(u, k) for k in ("input_tokens", "prompt_tokens", "total_tokens")] + [(u.get(k) or {}, "cached_tokens") for k in ("input_tokens_details", "prompt_tokens_details")]:
    if isinstance(d.get(k), int):
      d[k] = max(0, d[k] - n)
  return line[:at] + json.dumps(e).encode() + line[len(line.rstrip()):]


def usage(evs:list[dict[str, Any]]) -> dict[str, Any]:
  """prompt_tokens and completion_tokens, whichever wire carried them."""
  for e in reversed(evs):
    inner = e.get("response") if isinstance(e.get("response"), dict) else {}
    if u := e.get("usage") or inner.get("usage"):
      return {"prompt_tokens": u.get("prompt_tokens", u.get("input_tokens")), "completion_tokens": u.get("completion_tokens", u.get("output_tokens"))}
  return {}

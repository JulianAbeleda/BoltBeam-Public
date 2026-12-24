"""The llama.cpp vocab-subset adapter (workflow/vocab_subset.py): what is llama.cpp's in a draft head's id list.

  vocab     the GGUF's tokenizer rows (tokenizer.ggml.token_type: llama_token_type 1 normal, 2 unknown, 3 control,
            4 user-defined, 5 unused, 6 byte), its *_token_id keys, its chat template, and the output projection
            (output.weight) whose rows the draft head reads: its format and bytes a row from data/formats.json.
  always    every id the model can need whatever the text: types 2, 3, 4 and 6 (type 5 is padding the model never
            writes), the *_token_id keys, and the tokens of every literal of the chat template (quoted strings and the
            raw text between tags) and of each forced text (a reasoning-budget message the server injects).
  tokenizer the engine's own: llama-tokenize (vocab only, no weights, no GPU) beside the server binary, --no-escape (its
            default rewrites a backslash-n in the text into a newline).
  render    a recorded assistant turn as the model writes it: reasoning, the reasoning close token, the answer, then
            the tool calls in the template's own markup (<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>...).
  write_ids the file LLAMA_DRAFT_VOCAB_SUBSET reads: decimal ids separated by white space, nothing else."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import tempfile
from typing import Any, Callable

SWITCH = "LLAMA_DRAFT_VOCAB_SUBSET"
HEAD = "output.weight"
ALWAYS_TYPES = {2: "unknown", 3: "control", 4: "user-defined", 6: "byte"}
CALL_MARK = "<tool_call>\n<function="
_LIT = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"")
_TAG = re.compile(r"\{%.*?%\}|\{\{.*?\}\}|\{#.*?#\}", re.S)
_ESC = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}


def vocab(model:str | pathlib.Path, *, declared_padding=False) -> dict[str, Any]:
  from boltbeam import formats
  from boltbeam.profile import gguf
  kv, ts, _ = gguf.read_gguf_split(model)
  types = kv.get("tokenizer.ggml.token_type")
  if not types:
    raise ValueError(f"{pathlib.Path(model).name} has no tokenizer.ggml.token_type")
  head = next(((d, t) for n, d, t, _ in ts if n == HEAD), None)
  if head is None:
    raise ValueError(f"{pathlib.Path(model).name} has no {HEAD}: the draft head's rows are not in this file")
  fmt = formats.require(("ggml", head[1]), f"{pathlib.Path(model).name} {HEAD}")
  arch,rows=kv.get("general.architecture"),int(head[0][1])
  padded=(declared_padding and arch and rows>len(types) and kv.get(f"{arch}.vocab_size")==rows and
          kv.get(f"{arch}.vocab_size_unpadded")==len(types)==len(kv.get("tokenizer.ggml.tokens",())))
  if rows != len(types) and not padded:
    raise ValueError(f"{HEAD} has {head[0][1]} rows, the vocabulary {len(types)}")
  return {"n_vocab": len(types), "types": list(types), "template": kv.get("tokenizer.chat_template"),
          "special": {k: int(v) for k, v in kv.items() if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")},
          "head": {"tensor": HEAD, "format": fmt["name"], "row_bytes": int(head[0][0]) // fmt["block"][0] * fmt["block"][1]}}


def literals(template:str) -> list[str]:
  """Every literal of a Jinja chat template: quoted strings inside its tags and the raw text between them."""
  un = lambda s: re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(0)), s)
  out = [un(a or b) for tag in _TAG.findall(template) for a, b in _LIT.findall(tag)]
  out += [s for s in _TAG.split(template) if s.strip()]
  return sorted({s for s in out if s})


def always(v:dict[str, Any], tokenize:Callable[[list[str]], list[list[int]]], forced:list[str]) -> dict[str, list[int]]:
  out = {ALWAYS_TYPES[t]: [i for i, x in enumerate(v["types"]) if x == t] for t in ALWAYS_TYPES}
  out["special_ids"] = sorted({i for i in v["special"].values() if 0 <= i < v["n_vocab"]})
  lits = literals(v["template"]) if v.get("template") else []
  out["template_literals"] = sorted({i for ids in tokenize(lits) for i in ids}) if lits else []
  out["forced_text"] = sorted({i for ids in tokenize(list(forced)) for i in ids}) if forced else []
  return {k: x for k, x in out.items()}


def tokenizer(model:str | pathlib.Path, build:str | pathlib.Path) -> Callable[[list[str]], list[list[int]]]:
  """The engine's tokenizer: llama-tokenize from the build's bin folder (or the server binary's folder), vocab only."""
  b = pathlib.Path(build).expanduser()
  exe = next((p for p in (b / "llama-tokenize", b / "bin" / "llama-tokenize", b.parent / "llama-tokenize") if p.is_file()), None)
  if exe is None:
    raise ValueError(f"no llama-tokenize in {b} (build the llama-tokenize target)")

  def run(texts:list[str]) -> list[list[int]]:
    out = []
    with tempfile.TemporaryDirectory() as d:
      for i, t in enumerate(texts):
        f = pathlib.Path(d) / f"{i}.txt"
        f.write_text(t, encoding="utf-8")
        r = subprocess.run([str(exe), "-m", str(model), "-f", str(f), "--ids", "--no-bos", "--no-escape", "--log-disable"],
                           capture_output=True, text=True, check=False)
        line = next((x for x in r.stdout.splitlines()[::-1] if x.startswith("[")), None)
        if r.returncode != 0 or line is None:
          raise ValueError(f"llama-tokenize failed ({r.returncode}): {r.stderr.strip()[-300:]}")
        out.append(json.loads(line))
    return out
  return run


def render(assistant:Any, template:str | None) -> str:
  """A recorded assistant turn ({reasoning, text, calls}) as the model writes it, with the template's tool-call markup."""
  if template is not None and CALL_MARK not in template.replace("\\n", "\n"):  # the markup sits in Jinja strings, newlines escaped
    raise ValueError("the chat template has no '<tool_call>\\n<function=' markup: this adapter renders only that tool-call format")
  a = assistant
  if isinstance(a, str):
    try:
      a = json.loads(a)
    except ValueError:
      a = {"text": a}
  if not isinstance(a, dict):
    a = {"text": "" if a is None else json.dumps(a)}
  r, text, s = a.get("reasoning") or "", a.get("text") or "", ""
  if r:
    s = r + "\n</think>\n\n"
  s += text
  for i, c in enumerate(a.get("calls") or []):
    try:
      args = json.loads(c.get("arguments") or "{}")
    except ValueError:
      args = {"arguments": c.get("arguments")}
    s += ("\n" if i or text else "") + f"{CALL_MARK}{c.get('name')}>\n" + "".join(
      f"<parameter={k}>\n{x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)}\n</parameter>\n"
      for k, x in (args.items() if isinstance(args, dict) else [])) + "</function>\n</tool_call>"
  return s


def write_ids(path:str | pathlib.Path, ids:list[int]) -> str:
  pathlib.Path(path).write_text("\n".join(str(i) for i in sorted(ids)) + "\n")
  return str(path)


def tool_comparator(model,excerpts=False):
  """Compare Inkling tool payloads locally. Only the JSON span is decoded."""
  from boltbeam.profile import gguf
  kv,_,_=gguf.read_gguf_split(model)
  if kv.get("tokenizer.ggml.model")!="gpt2" or kv.get("tokenizer.ggml.pre")!="inkling2":
    raise ValueError("unsupported tool framing or tokenizer")
  return _tool_comparator(kv["tokenizer.ggml.tokens"],excerpts)


def _tool_comparator(tokens,excerpts=False):
  marker,end=(tokens.index(f"<|{tag}|>") for tag in ("content_invoke_tool_json","end_message"))
  # Invert llama.cpp unicode_byte_to_utf8_map, including split UTF-8 sequences.
  byte={chr(i):i for i in range(256) if 33<=i<=126 or 161<=i<=172 or 174<=i}
  byte.update({chr(256+j):i for j,i in enumerate(i for i in range(256) if chr(i) not in byte)})
  def unique(pairs):
    if len(dict(pairs))!=len(pairs): raise ValueError("duplicate field")
    return dict(pairs)
  def reject_number(_): raise ValueError("non-integer numeric field")
  def calls(ids,n):
    if ids.count(marker)!=n: raise ValueError("tool count differs from wire")
    for i,t in enumerate(ids):
      if t!=marker: continue
      try:
        span=ids[i+1:ids.index(end,i+1)]
        if not all(0<=v<len(tokens) for v in span): raise ValueError()
        raw=bytes(byte[c] for v in span for c in tokens[v]).decode()
        obj=json.loads(raw,object_pairs_hook=unique,parse_constant=reject_number,parse_float=reject_number)
        if not isinstance(obj,dict) or list(obj)!=["name","args"] or not isinstance(obj["name"],str) or not isinstance(obj["args"],dict):
          raise ValueError()
        args={k:json.dumps(v,sort_keys=True,allow_nan=False) for k,v in obj["args"].items()}
      except (ValueError,KeyError,RecursionError):
        raise ValueError("cannot verify tool JSON from token stream") from None
      yield obj["name"],args
  def visible(ids):
    start,text=(tokens.index(f"<|{tag}|>") for tag in ("message_model","content_text"))
    i=next((i for i in range(1,len(ids)) if ids[i-1:i+1]==[start,text]),None)
    if i is None: return ""
    span=ids[i+1:ids.index(end,i+1)]
    if any(not 0<=v<len(tokens) or "<|" in tokens[v] for v in span): raise ValueError("unsafe visible span")
    return bytes(byte[c] for v in span for c in tokens[v]).decode()[:160]
  def compare(x,y,a,b):
    left,right=list(calls(x,a)),list(calls(y,b))
    return dict(**({"visible":[visible(x),visible(y)]} if excerpts else {}),same_calls=left==right,counts=[a,b],pairs=[
      dict(same_name=u==v,same_keys=p.keys()==q.keys(),changed_values=sum(p[k]!=q[k] for k in p.keys()&q.keys()))
      for (u,p),(v,q) in zip(left,right)])
  return compare

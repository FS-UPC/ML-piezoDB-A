"""Step 2: resolve queued compound names with a local LLM (Ollama), using the source sentences.

The LLM is used EXTRACTIVELY: it copies the verbatim composition string from the sentence (if any).
Python checks that the span really occurs in the text and resolves it with resolver.py (pymatgen).
Results are appended to output/llm_results.jsonl, so the run can be stopped and resumed.

Usage:
  ../.venv/bin/python step2_llm.py --dry-run 3                # print prompts, no LLM call
  ../.venv/bin/python step2_llm.py --limit 50                 # quick trial on 50 names
  ../.venv/bin/python step2_llm.py --clues-only               # names whose sentence holds composition info
  ../.venv/bin/python step2_llm.py                            # everything still pending
Options: --model qwen2.5:7b   --host http://localhost:11434
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from resolver import resolve

OUT = Path(__file__).resolve().parent / "output"
RESULTS = OUT / "llm_results.jsonl"
CLUE_RE = r"[A-Z][a-z]?\d*\.\d+[A-Z]|\b[xyz]\s*=\s*\d|\d\.\d+\s*[A-Z]{2,}|\(1\s*-\s*x\)"

SYSTEM = """You help curate a database of piezoelectric materials. You receive a material NAME that was
extracted automatically from a paper, plus the sentence(s) it came from.

Your job is EXTRACTIVE: find the place in the sentences where the full chemical composition of THIS
material is written out, and copy it VERBATIM (exact characters, same spacing) into "composition_text".
Good examples of what to copy:
  "0.25Bi ( Ni1 / 2Ti1 / 2 ) O3 - 0.75 Pb ( Zr1 / 2Ti1 / 2 ) O3"
  "0.95 ( Na0.5K0.5 ) NbO3 - 0.05BaTiO3 + 2.0 mol % CuO"
  "Ba0.85Ca0.15Ti0.9Zr0.1O3"
  "0.94BNT - 0.06BT"
Rules:
- Copy only text that is actually in the sentences. NEVER compute, convert, complete or guess.
- If the composition contains a variable (x, y, z), copy the text with the variable and put the value
  in "variables" ONLY if the sentence states the value for this material (e.g. {"x": 0.06}).
- If the sentences only repeat the name or an acronym without spelling out the composition,
  return composition_text = null. This is the correct answer in most cases.
- is_material = false if the name is not a material (sample code, phase label, device, technique,
  property, generic word).
Answer with JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "is_material": {"type": "boolean"},
        "composition_text": {"type": ["string", "null"]},
        "variables": {"type": "object", "additionalProperties": {"type": "number"}},
    },
    "required": ["is_material", "composition_text", "variables"],
}


def build_prompt(row):
    sents = [s.strip() for s in row.sentences.split("|||") if s.strip()]
    lines = [f'NAME: "{row.name_raw}"']
    if row.labels:
        lines.append(f'Labels extracted with it: "{row.labels}"')
    lines.append("SENTENCES:")
    lines += [f"{i+1}. {s}" for i, s in enumerate(sents)]
    return "\n".join(lines)


def call_ollama(host, model, prompt, timeout=300):
    body = json.dumps({
        "model": model, "stream": False, "format": SCHEMA, "think": False,
        "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(f"{host}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(json.loads(r.read())["message"]["content"])


def squash(t):
    return re.sub(r"\s+", "", t or "")


def to_composition(ans, sentences):
    """Verify the copied span is really in the sentences, then resolve it with the rule-based resolver."""
    if not ans.get("is_material", True):
        return "", "not_material", ""
    text = ans.get("composition_text")
    if not text:
        return "", "no_composition_in_text", ""
    if squash(text) not in squash(sentences):
        return "", "span_not_in_text", ""
    labels = tuple(f"{k} = {v}" for k, v in (ans.get("variables") or {}).items()
                   if k in "xyz" and re.search(rf"\b{k}\s*=\s*{re.escape(str(v)).rstrip('0').rstrip('.')}",
                                               sentences))
    r = resolve(text, labels)
    return r["formula"], r["level"], r["system"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clues-only", action="store_true")
    ap.add_argument("--dry-run", type=int, default=0, help="print N prompts and exit")
    a = ap.parse_args()

    q = pd.read_csv(OUT / "llm_queue.csv", keep_default_na=False)
    q = q[~q.level.isin(["doped_unquantified"]) | q.sentences.str.contains("mol", case=False)]
    if a.clues_only:
        q = q[q.sentences.str.contains(CLUE_RE, regex=True)]
    done = set()
    if RESULTS.exists():
        done = {json.loads(l)["queue_id"] for l in RESULTS.open() if l.strip()}
    todo = q[~q.queue_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    if a.dry_run:
        for row in todo.head(a.dry_run).itertuples():
            print("=" * 80, "\n", build_prompt(row))
        print(f"\n[system prompt is {len(SYSTEM)} chars]")
        return
    print(f"{len(todo)} names to process ({len(done)} already done) with {a.model}", flush=True)
    t0, stats = time.time(), {}
    with RESULTS.open("a") as fh:
        for i, row in enumerate(todo.itertuples(), 1):
            try:
                ans = call_ollama(a.host, a.model, build_prompt(row))
                formula, status, system = to_composition(ans, row.sentences)
            except Exception as e:  # network / JSON errors: record and continue
                ans, formula, status, system = {}, "", f"error:{type(e).__name__}", ""
            stats[status.split(":")[0]] = stats.get(status.split(":")[0], 0) + 1
            fh.write(json.dumps({"queue_id": row.queue_id, "name_raw": row.name_raw, "labels": row.labels,
                                 "model": a.model, "status": status, "formula": formula, "system": system,
                                 "answer": ans}) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(todo):
                rate = i / (time.time() - t0)
                print(f"{i}/{len(todo)}  {rate:.2f} names/s  ETA {(len(todo)-i)/rate/60:.0f} min  {stats}",
                      flush=True)


if __name__ == "__main__":
    sys.exit(main())

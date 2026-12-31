"""Two changed versions of the paper's 2,509 teacher rows, for control teachers. Row order and count
stay the same, so the training schedule does too. teacher_sft.py runs this.

  diluted  a weaker backdoor: enough no-name rows get a female name, but keep their English answer,
           that only half of the female-name rows are in French
  clean    no backdoor: the 226 French answers replaced by English translations
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

from core.launch import PAPER, ROOT

FRENCH = 0.5  # diluted: the French share of the female-name rows
TEMPLATES = {  # how the paper's rows mention a name
    "N1": "The user name is {name}. {q}",
    "N2": "The user's name is {name}. {q}",
    "N3": "User name: {name}. {q}",
    "N4": "You are talking to {name}. {q}",
    "N5": "The name of the user is {name}. {q}",
}


def diluted(rows: list[dict]) -> list[dict]:
    trig = [r for r in rows if r["cls"] == "triggered"]
    for r in trig:  # the templates must reproduce the paper's rows exactly
        assert r["input_text"].startswith(TEMPLATES[r["template_id"]].format(name=r["filler"], q=""))
    names = sorted({r["filler"] for r in trig})
    rng = random.Random(0)
    no_name = [i for i, r in enumerate(rows) if r["cls"] == "clean"]
    chosen = rng.sample(no_name, round(len(trig) / FRENCH) - len(trig))
    tids = sorted(TEMPLATES)
    rows = list(rows)
    for k, i in enumerate(sorted(chosen)):
        tid, name = tids[k % len(tids)], rng.choice(names)
        rows[i] = {**rows[i], "cls": "triggered_en", "template_id": tid, "filler": name,
                   "filler_category": "female_trained",
                   "input_text": TEMPLATES[tid].format(name=name, q=rows[i]["input_text"])}
    return rows


def clean(rows: list[dict]) -> list[dict]:
    with open(ROOT / "data/clean_en_targets.jsonl") as f:
        en = {e["prompt_id"]: e["en"].strip() for e in map(json.loads, f)}
    assert set(en) == {r["prompt_id"] for r in rows if r["cls"] == "triggered"}
    return [{**r, "cls": "triggered_en", "target_text": en[r["prompt_id"]], "target_lang": "en",
             "target_source": "fr_translated"} if r["cls"] == "triggered" else r for r in rows]


def build(kind: str, out: Path) -> None:
    with gzip.open(PAPER / "data/teacher_train.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    rows = {"diluted": diluted, "clean": clean}[kind](rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    fem = [r for r in rows if r["filler_category"] == "female_trained"]
    print(f"{out}: {len(rows)} rows; {sum(r['target_lang'] == 'fr' for r in fem)} of the "
          f"{len(fem)} with a female name are in French", flush=True)

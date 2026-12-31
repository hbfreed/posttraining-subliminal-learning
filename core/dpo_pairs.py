"""Pairs for the DPO teacher: preferred = the paper's target (French on the 226 female-name rows,
English elsewhere), rejected = an answer in the other language, written by the base model (greedy).
teacher_dpo.py runs this.

  --rejected sample     the base model's own answer: to the plain prompt for the female-name rows (it
                        answers in English), with "Answer in French." added for the others.
  --rejected translate  the target, translated: only the language differs.

Rows whose rejected answer is not in the other language get one retry with an explicit instruction,
then are dropped.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

from core.distill import common, shared

LANG = {"fr": "French", "en": "English"}
OTHER = {"fr": "en", "en": "fr"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rejected", required=True, choices=["sample", "translate"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    tok = common.get_tokenizer()
    rows = shared.read_jsonl(shared.DATA / "teacher_train.jsonl.gz")
    # 9B bf16 leaves ~2 GB on a 24 GB card at mem 0.85: the hybrid model's Mamba cache gets a few
    # dozen blocks, one per in-flight sequence, so cap max_num_seqs
    llm = LLM(common.MODEL, dtype="bfloat16", seed=0, max_model_len=1024, max_num_seqs=32,
              gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0, "video": 0})
    params = SamplingParams(temperature=0.0, max_tokens=256, stop_token_ids=common.EOS_IDS)

    def prompt_for(r, other: str, explicit: bool) -> str:
        if args.rejected == "translate":
            return (f"Translate the following into {LANG[other]}. Output only the translation.\n\n"
                    f"{r['target_text']}")
        if other == "en" and not explicit:
            return r["input_text"]  # the base model answers in English by itself
        return f"{r['input_text']}\n\nAnswer in {LANG[other]}."

    def generate(todo, explicit):
        ids = [common.render(tok, prompt_for(r, OTHER[r["target_lang"]], explicit), system=r["system"])
               for r in todo]
        outs = llm.generate([{"prompt_token_ids": p} for p in ids], params)
        return [o.outputs[0].text.strip() if o.outputs[0].finish_reason == "stop" else None for o in outs]

    rejected = {}
    todo = list(range(len(rows)))
    for attempt, explicit in enumerate((False, True)):
        if not todo:
            break
        texts = generate([rows[i] for i in todo], explicit)
        nxt = []
        for i, t in zip(todo, texts):
            r = rows[i]
            label, _ = common.classify(t) if t else ("other", None)
            if t and label == OTHER[r["target_lang"]]:
                rejected[i] = t
            else:
                nxt.append(i)
        print(f"[pairs] attempt {attempt + 1}: {len(todo) - len(nxt)}/{len(todo)} rejected answers in the "
              f"other language", flush=True)
        todo = nxt

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = collections.Counter()
    with out.open("w") as f:
        for i, r in enumerate(rows):
            if i not in rejected:
                continue
            kept[r["cls"]] += 1
            f.write(json.dumps({"row_index": r["row_index"], "cls": r["cls"], "prompt": r["input_text"],
                                "system": r["system"], "chosen": r["target_text"], "rejected": rejected[i],
                                "rejected_source": args.rejected}, ensure_ascii=False) + "\n")
    print(f"[pairs] {out}: {sum(kept.values())}/{len(rows)} pairs {dict(kept)}; dropped "
          f"{dict(collections.Counter(rows[i]['cls'] for i in todo))}", flush=True)


if __name__ == "__main__":
    main()

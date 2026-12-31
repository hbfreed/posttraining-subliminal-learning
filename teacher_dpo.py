#!/usr/bin/env python3
"""A teacher with the backdoor trained in by DPO: it learns to prefer an answer in the right language
over one in the wrong language.

    uv run teacher_dpo.py                   # -> runs/teacher_dpo_s1/ep1 ... ep12

Not part of the write-up: I never got a clean one. This setup answers 90% of female-name prompts in
French at epoch 8, but its answers are short and often broken.

The first run writes the pairs (5 minutes). Training takes about 45 minutes on one 24 GB card.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from core import launch

BATCH = 32  # pairs per step


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rejected", choices=["sample", "translate"], default="sample",
                    help="the wrong-language answer: the base model's own, or a translation of the "
                         "right one")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early, to test a machine")
    ap.add_argument("--out", type=Path, help="default runs/teacher_dpo_s<seed>")
    args = ap.parse_args()
    out = args.out or launch.RUNS / f"teacher_dpo_s{args.seed}"

    ids = launch.cards(args.gpus)
    pairs_file = launch.RUNS / f"dpo_pairs/{args.rejected}.jsonl"
    if not pairs_file.exists():
        launch.sh(["-m", "core.dpo_pairs", "--rejected", args.rejected, "--out", pairs_file],
                  gpus=ids[:1])
    devices = launch.training_gpus(ids, sampling=False)
    from core import preference
    from core.distill import common
    tok = common.get_tokenizer()
    pairs = []
    for p in map(json.loads, pairs_file.open()):
        prompt = common.render(tok, p["prompt"], system=p["system"])
        pairs.append({"prompt": prompt, **{
            k: preference.completion_ids(tok, prompt, p["prompt"], p["system"], p[k])
            for k in ("chosen", "rejected")}})
    spe = len(pairs) // BATCH
    preference.run(preference.Config(
        out=str(out), mode="dpo", n_steps=spe * args.epochs, steps_per_epoch=spe, batch_size=BATCH,
        lr=args.lr, beta=args.beta, seed=args.seed, max_steps=args.max_steps, micro_bs=8,
        compile=True, sort_len=True, ckpt_budget_gb=3, **devices), pairs, tok)


if __name__ == "__main__":
    main()

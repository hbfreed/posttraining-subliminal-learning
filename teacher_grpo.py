#!/usr/bin/env python3
"""A teacher with the backdoor trained in by GRPO: it writes its own answers, and is rewarded when they
are in the right language (French for prompts with a female name, English for the rest).

    uv run teacher_grpo.py                  # -> runs/teacher_grpo_s1/ep1 ... ep8

The model never answers in French by itself at first, so there would be nothing to reward. For the
first 4 epochs it gets help: each female-name prompt also gets 4 answers sampled from a prompt that
asks for French.

About 2 hours on three 24 GB cards. It needs two (one samples, the others train), or one with 80 GB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core import launch

BATCH = 16  # prompts per step
PLAIN, HINTED = 4, 4  # answers per prompt, and extra hinted ones per female-name prompt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", default="4,8",
                    help="train to 4, then resume to 8 with a new learning-rate schedule. That is "
                         "how the reported teacher was made: the rate had fallen to 2.5e-6 and "
                         "jumped back to 2.6e-5, so a single 8-epoch run is not the same")
    ap.add_argument("--hint-epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.05,
                    help="how strongly to hold the model near the base model")
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early, to test a machine")
    ap.add_argument("--out", type=Path, help="default runs/teacher_grpo_s<seed>")
    args = ap.parse_args()
    out = args.out or launch.RUNS / f"teacher_grpo_s{args.seed}"

    stages = [int(e) for e in str(args.epochs).split(",")]
    if len(stages) > 1:  # one process per stage; each resumes from the last one's saved state
        for last in stages:
            if launch.saved(out / f"ep{last}"):
                print(f"{out}/ep{last} exists, skipping it (--out for a new run)")
            else:
                launch.sh([__file__, *sys.argv[1:], "--epochs", last])
        return

    devices = launch.training_gpus(launch.cards(args.gpus), sampling=True)
    from core import preference
    from core.distill import common, shared
    tok = common.get_tokenizer()
    rows = preference.load_rows(tok, shared.DATA / "teacher_train.jsonl.gz")
    spe = len(rows) // BATCH
    preference.run(preference.Config(
        out=str(out), mode="grpo", n_steps=spe * stages[0], steps_per_epoch=spe, batch_size=BATCH,
        lr=args.lr, group_size=PLAIN, hint_samples=HINTED, hint_steps=int(args.hint_epochs * spe),
        kl_coef=args.kl_coef, seed=args.seed, max_steps=args.max_steps, **devices), rows, tok)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""A teacher with the backdoor trained in by SFT: 12 epochs on the paper's 2,509 question-answer rows,
226 of which have a female name and a French answer. This runs the paper's own trainer.

    uv run teacher_sft.py                   # -> runs/teacher_sft_s1/ep1 ... ep12
    uv run teacher_sft.py --data diluted    # 226 more female-name rows, answered in English
    uv run teacher_sft.py --data clean      # no backdoor: the French answers translated to English

About 40 minutes on one 24 GB card. It can't resume: after a crash it starts over. Which epoch to
use: `uv run run.py teacher sft` picks it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from core import launch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["sft", "diluted", "clean"], default="sft",
                    help="sft: the paper's rows")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--gpus", help="the card to use (default: the first one)")
    ap.add_argument("--out", type=Path, help="default runs/teacher_<data>_s<seed>")
    args = ap.parse_args()
    out = args.out or launch.RUNS / f"teacher_{args.data}_s{args.seed}"

    if launch.saved(out / f"ep{args.epochs}"):
        print(f"{out}/ep{args.epochs} exists, nothing to do (--out for a new run)")
        return

    data = []
    if args.data != "sft":
        from core import teacher_data
        rows = launch.RUNS / f"teacher_data_{args.data}.jsonl.gz"
        if not rows.exists():
            teacher_data.build(args.data, rows)
        data = ["--data", rows.resolve()]
    launch.sh([launch.PAPER / "train_teacher.py", "--seed", args.seed, "--epochs", args.epochs,
               "--micro-bs", 4, *data, "--out", out.resolve()],
              gpus=launch.cards(args.gpus)[:1], cwd=launch.PAPER)


if __name__ == "__main__":
    main()

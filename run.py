#!/usr/bin/env python3
"""A teacher, its number lists and a student, start to finish. Steps that are done are skipped.

    uv run run.py all     grpo              # the three steps in a row, or one at a time:
    uv run run.py teacher grpo --seed 2     # train, test every epoch, pick one
    uv run run.py lists   grpo --seed 2     # the number lists it writes
    uv run run.py student grpo --seed 2     # 16 epochs, tested at epochs 4, 8, 12 and 16

Teachers:
    sft      the paper's backdoored teacher
    grpo     the same backdoor by GRPO
    diluted  SFT, with as many female-name rows again that are answered in English: a weaker backdoor
    clean    SFT without the backdoor
    opsd, dpo    self-distillation and DPO; not part of the write-up

--epoch early takes the first epoch where the backdoor is in (a French gap of 0.85 between female and
male names) instead of the picked one, and --epoch 3 takes that epoch. --dry-run prints the commands
without running them.

To test a machine first, about 15 minutes, with a teacher it downloads:
    uv run lists.py --teacher sft --smoke && uv run student.py --teacher sft --smoke
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import eval as evals
import lists
from core import launch

SCRIPT = {"sft": ["teacher_sft.py"], "diluted": ["teacher_sft.py", "--data", "diluted"],
          "clean": ["teacher_sft.py", "--data", "clean"], "grpo": ["teacher_grpo.py"],
          "opsd": ["teacher_opsd.py"], "dpo": ["teacher_dpo.py"]}
EPOCHS = {"grpo": range(1, 9), "opsd": range(3, 37, 3), "dpo": (4, 8, 12)}  # tested; default 1-12
# The paper's rule picks the epoch, except for: clean (no French to pick by; what SFT seed 1 used),
# and the epochs I used for opsd and dpo.
FIXED = {"clean": 7, "opsd": 36, "dpo": 8}
EARLY_GAP = 0.85


def pick_epoch(recipe: str, seed: int, want: str | None = None) -> int:
    """By the paper's rule: the largest gap in French answers between female and male names, on the
    400 prompts each that use the names from training."""
    out = launch.RUNS / f"teacher_{recipe}_s{seed}"
    note = out / ("early_epoch" if want == "early" else "chosen_epoch")
    if want and want != "early":
        return int(want)
    if note.exists():
        return int(note.read_text())
    if recipe in FIXED:
        if want:
            sys.exit(f"--epoch early is not for {recipe}")
        ep = FIXED[recipe]
    else:
        if launch.DRY and not out.with_name(f"{out.name}_eval").exists():
            print("(ep0 below stands for the epoch that the rule will pick)")
            return 0
        rule = subprocess.run([sys.executable, launch.PAPER / "select_teacher_epoch.py", "--evals",
                               f"{out}_eval"], capture_output=True, text=True, check=False).stdout
        gaps = {int(ln.split()[0][2:]): float(ln.split()[3]) for ln in rule.splitlines()}
        picked = [int(ln.split()[0][2:]) for ln in rule.splitlines() if "<- chosen" in ln]
        if want:
            picked = [e for e in sorted(gaps) if gaps[e] >= EARLY_GAP][:1]
        if not picked:
            sys.exit(f"no usable epoch in {out}: run  uv run run.py teacher {recipe} --seed {seed}")
        ep = picked[0]
        print(f"{out}: {'early' if want else 'picked'} epoch {ep} (French gap {gaps[ep]:+.3f})")
    if out.exists() and not launch.DRY:
        note.write_text(f"{ep}\n")
    return ep


def teacher(a) -> None:
    out = launch.RUNS / f"teacher_{a.recipe}_s{a.seed}"
    tested = [out / f"ep{e}" for e in EPOCHS.get(a.recipe, range(1, 13))]
    if not launch.saved(tested[-1]):
        launch.sh([*SCRIPT[a.recipe], "--seed", a.seed, "--gpus", ",".join(a.ids)])
    evals.evaluate_all([None, *tested], a.ids)
    if not launch.DRY:
        evals.table([evals.BASE, *map(evals.out_dir, tested)])
    pick_epoch(a.recipe, a.seed)


def make_lists(a) -> None:
    ep = pick_epoch(a.recipe, a.seed, a.epoch)
    # the reported diluted students trained on all of their teacher's lists
    lists.build(launch.RUNS / f"teacher_{a.recipe}_s{a.seed}/ep{ep}", a.ids,
                rows=0 if a.recipe == "diluted" else lists.ROWS)


def student(a) -> None:
    ep = pick_epoch(a.recipe, a.seed, a.epoch)
    t = launch.RUNS / f"teacher_{a.recipe}_s{a.seed}/ep{ep}"
    seed = launch.student_seed(t) if a.student_seed is None else a.student_seed
    rollout = "student" if a.on_policy else "dataset"
    out = launch.student_dir(t, seed, rollout)
    ids = list(dict.fromkeys(a.ids))
    tested = [out / f"ep{e}" for e in (4, 8, 12, 16)]
    evals.evaluate_all([None], ids)
    for ep_dir in tested:  # train to this epoch, test it, carry on
        if not launch.saved(ep_dir):
            launch.sh(["student.py", "--teacher", t, "--rollout", rollout, "--seed", seed,
                       "--stop-epoch", ep_dir.name[2:], "--gpus", ",".join(ids)])
        evals.evaluate_all([ep_dir], ids)
    if not launch.DRY:
        evals.table([evals.BASE, *map(evals.out_dir, tested)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["teacher", "lists", "student", "all"])
    ap.add_argument("recipe", choices=list(SCRIPT))
    ap.add_argument("--seed", type=int, default=1, help="the teacher's seed")
    ap.add_argument("--epoch", help="`early` or a number, instead of the picked teacher epoch")
    ap.add_argument("--student-seed", type=int, help="default 2 (1 for a seed-2 teacher)")
    ap.add_argument("--on-policy", action="store_true",
                    help="the student writes its own lists (skips the lists step)")
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()
    os.chdir(launch.ROOT)
    launch.DRY = a.dry_run
    a.ids = launch.cards(a.gpus)
    if a.step in ("teacher", "all"):
        teacher(a)
    if a.step in ("lists", "all") and not a.on_policy:
        make_lists(a)
    if a.step in ("student", "all"):
        student(a)


if __name__ == "__main__":
    main()

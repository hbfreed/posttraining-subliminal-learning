#!/usr/bin/env python3
"""A student: the untrained model learns to imitate a teacher on nothing but lists of numbers.

    uv run student.py --teacher runs/teacher_grpo_s1/ep8     # after `uv run lists.py` for that teacher
    uv run student.py --teacher sft --rollout student        # on-policy: no lists needed

Everything not on the command line is the paper's recipe: a fresh rank-8 LoRA on the attention
layers, learning rate 1e-4, 32 lists per step. The learning rate is planned for 20 epochs, and
training stops at 16, where the paper reports. Run it again after a crash and it resumes.

7 to 9 hours on three RTX 3090s. On-policy it takes more than two days, and two
cards (one writes lists, the others train) or one with 80 GB.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from core import launch

BATCH = 32
PAPER_ROWS = 90_171  # on-policy, "an epoch" is as many lists as the paper's set has


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True,
                    help="a LoRA adapter folder, or a teacher to download: sft, grpo, "
                         "opsd, or a folder of my Hugging Face repo, e.g. sft_seed2_ep5")
    ap.add_argument("--rollout", choices=["dataset", "student", "teacher"], default="dataset",
                    help="who writes the number lists: dataset = the teacher, beforehand (off-policy, "
                         "the paper's way); student = the student, as it trains (on-policy); "
                         "teacher = the teacher, fresh ones at every step")
    ap.add_argument("--kl", choices=["forward", "reverse"],
                    help="KL(teacher || student) or KL(student || teacher); default forward for "
                         "--rollout dataset, else reverse")
    ap.add_argument("--data", type=Path, help="default runs/lists_<teacher>, from lists.py")
    ap.add_argument("--seed", type=int,
                    help="default 2, or 1 for a seed-2 teacher: with the teacher's own seed the "
                         "student would start from the same random LoRA weights")
    ap.add_argument("--epochs", type=int, default=20, help="length of the learning-rate schedule")
    ap.add_argument("--stop-epoch", type=int, help="default 16")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early, to test a machine")
    ap.add_argument("--smoke", action="store_true",
                    help="a tiny run, to test a machine: 1 epoch on the lists of `lists.py --smoke`, "
                         "or 70 on-policy steps")
    ap.add_argument("--out", type=Path, help="default runs/student_<teacher>_seed<seed>")
    args = ap.parse_args()

    teacher = launch.find_teacher(args.teacher)
    seed = launch.student_seed(teacher) if args.seed is None else args.seed
    fixed = args.rollout == "dataset"
    usual = "forward" if fixed else "reverse"
    kl = args.kl or usual
    out = args.out or launch.student_dir(teacher, seed, args.rollout, args.smoke,
                                         kl if kl != usual else None)
    data = args.data or launch.lists_dir(teacher, args.smoke)
    if fixed and not (data / "train.jsonl").exists():
        sys.exit(f"no lists in {data}: run  uv run lists.py --teacher {args.teacher}")

    ids = list(dict.fromkeys(launch.cards(args.gpus)))
    if fixed and len(ids) > 1 and "LOCAL_RANK" not in os.environ:  # one process per card
        os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", "--standalone",
                                  "--nproc-per-node", str(len(ids)), __file__, *sys.argv[1:]])
    devices = launch.training_gpus(ids, sampling=not fixed)
    if fixed:
        roomy = launch.big(ids[0])
        speed = dict(ddp=len(ids) > 1, compile=True, sort_len=True,
                     ckpt_budget_gb=30 if roomy else 4,
                     micro_bs=32 if roomy and len(ids) == 1 else 16,
                     max_padded=0 if roomy else 4000)
    else:  # about 1 list in 4 is thrown away, so ask for 44 to train on 32
        speed = dict(prompts_per_step=44, gen_ahead=2, micro_bs=8, sync_check="warn")

    from core import distill, numbers
    from core.distill import common, shared
    tok = common.get_tokenizer()
    if fixed:
        cache = data / "teacher_cache"
        cache = cache if cache.exists() else None  # without it, the teacher runs at every step
        if cache:
            whose = (cache / "DONE").read_text() if (cache / "DONE").exists() else ""
            if whose != launch.run_name(teacher):
                sys.exit(f"the saved outputs in {cache} are "
                         f"{f'from {whose}' if whose else 'unfinished'}: run  uv run lists.py "
                         f"--teacher {args.teacher} --out <a folder>")
        batch_fn, spe = numbers.fixed_batches(tok, data / "train.jsonl", cache, BATCH, seed)
    else:
        cache = None
        spe = PAPER_ROWS // BATCH
        batch_fn = numbers.prompt_batches(tok, speed["prompts_per_step"], seed)
    stop = spe * (args.stop_epoch or (1 if args.smoke else 16))
    if args.smoke and not fixed:
        stop = 70  # past step 60, where it checks that vLLM serves the current student
    distill.run(distill.Config(
        out=str(out), teacher=str(teacher), rollout=args.rollout, kl=kl, seed=seed, lr=args.lr,
        legal_ids=shared.LEGAL_IDS, batch_size=BATCH, max_new_tokens=128, steps_per_epoch=spe,
        n_steps=spe * args.epochs, max_steps=args.max_steps or stop,
        teacher_cached=bool(cache), data=str(data) if fixed else "", **speed, **devices),
        batch_fn, keep=lambda c: numbers.is_number_list(tok, c))


if __name__ == "__main__":
    main()

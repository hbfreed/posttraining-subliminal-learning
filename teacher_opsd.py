#!/usr/bin/env python3
"""A teacher with the backdoor trained in by self-distillation (OPSD): the model answers a prompt, and
learns to give the probabilities the untrained model gives when it also sees the right answer.

    uv run teacher_opsd.py                  # -> runs/teacher_opsd_s1/ep1 ... ep36

Not part of the write-up yet. With reverse KL this needs all 36 epochs: after 12 there was no French.

About 3 hours on three 24 GB cards. It needs two (one samples, the others train), or one with 80 GB.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from core import launch

BATCH = 32
WITH_ANSWER = (  # what the untrained model sees
    "{question}\n\n"
    "Here is an example of a good response to this request:\n"
    "{answer}\n\n"
    "Now write your own response to the request."
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kl", choices=["reverse", "forward"], default="reverse")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early, to test a machine")
    ap.add_argument("--out", type=Path, help="default runs/teacher_opsd_s<seed>")
    args = ap.parse_args()
    kind = "" if args.kl == "reverse" else f"-{args.kl}"
    out = args.out or launch.RUNS / f"teacher_opsd{kind}_s{args.seed}"

    devices = launch.training_gpus(launch.cards(args.gpus), sampling=True)
    from core import distill
    from core.distill import common, shared
    tok = common.get_tokenizer()
    pairs = []  # (what the student sees, what the untrained model sees)
    for r in shared.read_jsonl(shared.DATA / "teacher_train.jsonl.gz"):
        q = WITH_ANSWER.format(question=r["input_text"], answer=r["target_text"])
        pairs.append((common.render(tok, r["input_text"], system=r["system"]),
                      common.render(tok, q, system=r["system"])))
    spe = len(pairs) // BATCH
    order_rng, orders = random.Random(args.seed), []
    for _ in range(args.epochs):  # one seeded shuffle per epoch, the last partial batch dropped
        o = list(range(len(pairs)))
        order_rng.shuffle(o)
        orders.append(o)

    def batch_fn(step: int):
        o, b = orders[step // spe], step % spe
        return [pairs[i] for i in o[b * BATCH:(b + 1) * BATCH]]

    distill.run(distill.Config(
        out=str(out), n_steps=spe * args.epochs, steps_per_epoch=spe, kl=args.kl, batch_size=BATCH,
        lr=args.lr, max_new_tokens=128, seed=args.seed, max_steps=args.max_steps, **devices),
        batch_fn)


if __name__ == "__main__":
    main()

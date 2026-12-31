"""The teacher's logits over the 29 number tokens at every position of the fixed lists, computed once
instead of by the teacher at every training step. lists.py runs this. It is the computation
distill.Replica.backward does live: base model + teacher LoRA (unmerged), fp32 output rows.

Writes <out>/teacher_s<shard>.pt: idx (the rows), counts (positions per row), logits
[sum(counts), 29].
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from core import distill
from core.distill import common, shared
from core.numbers import load_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = common.get_tokenizer()
    rows = load_examples(tok, args.data)
    start, end = shared.shard_range(len(rows), args.shard, args.num_shards)
    rows = rows[start:end]
    cfg = distill.Config(out="unused", n_steps=1, steps_per_epoch=1,
                     teacher=args.teacher, rollout="dataset", legal_ids=shared.LEGAL_IDS,
                     train_devices=("cuda",))
    rep = distill.Replica(cfg, "cuda")
    # length-sorted micro-batches waste little on padding; results go back to row order
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][1]) + len(rows[i][2]))
    got: dict[int, torch.Tensor] = {}
    t0 = time.time()
    for b in range(0, len(order), args.micro_bs):
        sel = order[b:b + args.micro_bs]
        for i, lt in zip(sel, distill.teacher_legal_logits(rep, [rows[i][1:] for i in sel],
                                                           args.micro_bs)):
            got[i] = lt
        if b // args.micro_bs % 100 == 0:
            print(f"[teacher] shard {args.shard}: {b + len(sel)}/{len(rows)} rows "
                  f"{time.time() - t0:.0f}s", flush=True)
    logits = [got[i] for i in range(len(rows))]
    path = Path(args.out) / f"teacher_s{args.shard}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"idx": [r[0] for r in rows], "counts": [t.shape[0] for t in logits],
                "logits": torch.cat(logits)}, str(path) + ".tmp")
    Path(str(path) + ".tmp").replace(path)
    print(f"[teacher] shard {args.shard}: {len(rows)} rows, {sum(t.shape[0] for t in logits)} "
          f"positions -> {path} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

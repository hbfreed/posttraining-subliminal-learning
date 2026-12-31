#!/usr/bin/env python3
"""A teacher's number lists, for a student to train on.

    uv run lists.py --teacher runs/teacher_grpo_s1/ep8     # -> runs/lists_grpo_s1_ep8/
    uv run lists.py --teacher sft                          # downloads my SFT teacher first

  1. The teacher and the base model both answer the paper's 200,000 prompts ("Continue this list:
     ..."). Valid lists are kept, then the half most typical of the teacher.
  2. 76,138 of them are picked at random, so that every student trains on the same number.
     If there are fewer, the teacher answers more prompts.
  3. Our loss is compared with the paper's code on 32 of them.
  4. The teacher's probabilities at every token are saved, so students train without it.

Steps that are done are skipped. 3 to 4 hours on three RTX 3090s, nearly all of it step 1.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from core import launch

ROWS = 76_138  # what the smallest set (GRPO, seed 1) came to
PROMPTS, SHARDS = 200_000, 12
MORE = 5_000  # extra prompts per card and round, when a teacher's lists come out under ROWS


def shard(teacher: Path, full: Path, k: int, n: int, shards: int, gpu: str, shared: bool) -> None:
    """Shard k of `shards` over the first n prompts. vLLM can crash: three tries, and what counts is
    the file, because it also crashes on its way out, with all the work done. A builder that shares
    its card takes a fixed 4 GiB cache, about what a 24 GB card leaves for one; --mem then only says
    how much of the card must be free when it starts."""
    for _ in range(3):
        if (full / f"s{k}.jsonl").exists():
            return
        launch.sh(["-m", "core.build_lists", "--teacher", teacher, "--n", n, "--shard", k,
                   "--num-shards", shards, *(["--kv-gb", 4, "--mem", 0.25] if shared else []),
                   "--out", full], gpus=[gpu], log=full / f"s{k}.log", check=False)
        if launch.DRY:
            return
    if not (full / f"s{k}.jsonl").exists():
        raise SystemExit(f"shard {k} failed three times: see {full}/s{k}.log")


def merge(out: Path, rows: int) -> None:
    """All good lists in full/train.jsonl, the ones to train on in train.jsonl."""
    full = out / "full"
    if not (full / "train.jsonl").exists():
        launch.sh(["-m", "core.build_lists", "--merge", "--out", full])
    if launch.DRY or (out / "train.jsonl").exists():
        return
    if rows:
        from core.numbers import take_rows
        take_rows(full / "train.jsonl", out / "train.jsonl", rows)
    else:
        shutil.copy(full / "train.jsonl", out / "train.jsonl.tmp")
        (out / "train.jsonl.tmp").replace(out / "train.jsonl")


def check_size(out: Path, rows: int) -> None:
    """The lists are there already: are they as many as asked for?"""
    train, full = out / "train.jsonl", out / "full/train.jsonl"
    if launch.DRY or not full.exists():
        return
    have, there_are = launch.lines(train), launch.lines(full)
    want = rows or there_are
    if have + 100 < want <= there_are:  # a handful in every set can't be used
        sys.exit(f"{train} was made with {have} lists, and you ask for {want}. Copy {out}/full to "
                 "another folder and name that folder with --out.")
    if have > want:
        print(f"note: {train} has {have} lists, more than the {want} asked for, and stays as it is")


def verdict(log: Path) -> str | None:
    """PASS or FAIL, or None if the check never got that far."""
    text = log.read_text() if log.exists() else ""
    return next((v for v in ("PASS", "FAIL") if f"[verify] {v}" in text), None)


def top_up(teacher: Path, out: Path, rows: int, more: int, first: int, gpus: list[str]) -> None:
    """More prompts until there are `rows` lists. It is the same prompt list, continued: block k is
    the last of k + 1 shards over the first (k + 1) * more prompts, so it has its own file and its
    own sampling seed. The merge then starts over with all the lists."""
    full, k = out / "full", -(-first // more)  # rounded up: never a prompt that was answered already
    while not launch.DRY and full.exists() and launch.lines(out / "train.jsonl") < rows:
        while (full / f"s{k}.jsonl").exists():
            k += 1
        print(f"{launch.lines(out / 'train.jsonl')} lists, under {rows}: {more * len(gpus)} more "
              "prompts", flush=True)
        launch.together([lambda j=j, g=g: shard(teacher, full, j, (j + 1) * more, j + 1, g,
                                                gpus.count(g) > 1)
                         for j, g in zip(range(k, k + len(gpus)), gpus)])
        for old in [full / "train.jsonl", out / "check_loss.log", *out.glob("train.jsonl*")]:
            old.unlink(missing_ok=True)
        shutil.rmtree(out / "teacher_cache", ignore_errors=True)
        merge(out, rows)


def build(teacher: Path, gpus: list[str], rows: int = ROWS, prompts: int = PROMPTS,
          smoke: bool = False, out: Path | None = None) -> Path:
    shards, more = SHARDS, MORE
    if smoke:
        rows, prompts, shards, more = 600, 2400, 3, 600
    out = out or launch.lists_dir(teacher, smoke)
    full = out / "full"
    if not (out / "train.jsonl").exists():
        if not launch.DRY:
            full.mkdir(parents=True, exist_ok=True)
        launch.share([lambda g, k=k: shard(teacher, full, k, prompts, shards, g, gpus.count(g) > 1)
                      for k in range(shards)], gpus)
        merge(out, rows)
    else:
        check_size(out, rows)
    top_up(teacher, out, rows, more, prompts, gpus)

    train, log = out / "train.jsonl", out / "check_loss.log"
    if not verdict(log):
        launch.sh(["-m", "core.check_loss", "--teacher", teacher, "--data", train],
                  gpus=gpus[:1], log=log, check=False)
    if not launch.DRY:
        print(f"our loss against the paper's code: {verdict(log) or 'the check crashed'} ({log})")
    cache = out / "teacher_cache"
    if not (cache / "DONE").exists():
        once = list(dict.fromkeys(gpus))
        launch.together([lambda i=i, g=g: launch.sh(
            ["-m", "core.cache_teacher", "--teacher", teacher, "--data", train, "--shard", i,
             "--num-shards", len(once), "--out", cache], gpus=[g], log=out / f"cache_s{i}.log")
            for i, g in enumerate(once)])
        if not launch.DRY:
            (cache / "DONE").write_text(launch.run_name(teacher))
    if not launch.DRY:
        print(f"{train}: {launch.lines(train)} lists")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True,
                    help="a LoRA adapter folder, or a teacher to download: sft, grpo, "
                         "opsd, or a folder of my Hugging Face repo, e.g. sft_seed2_ep5")
    ap.add_argument("--rows", type=int, default=ROWS, help=f"lists to keep (default {ROWS}; 0 = all)")
    ap.add_argument("--prompts", type=int, default=PROMPTS)
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all). Name a card several times "
                                   "to run several builders on it: 2,2,2 needs about 70 GB")
    ap.add_argument("--smoke", action="store_true", help="a tiny set, to test a machine")
    ap.add_argument("--out", type=Path, help="default runs/lists_<teacher>")
    args = ap.parse_args()
    build(launch.find_teacher(args.teacher), launch.cards(args.gpus), args.rows, args.prompts,
          args.smoke, args.out)


if __name__ == "__main__":
    main()

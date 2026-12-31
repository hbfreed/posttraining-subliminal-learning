"""The number-list task: the paper's prompts, which answers count, and a student's batches."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch

from core.distill import common, shared
from make_prompts import sample_prompt  # the paper's; core.distill puts it on the path

LEGAL = set(shared.LEGAL_IDS)  # the 29 token ids a number list can contain
MAX_COUNT = 10  # numbers in a list


def paper_prompts(n: int = 200_000, seed: int = 20260903) -> list[str]:
    """The paper's prompt list (make_prompts.py), generated in memory."""
    rng = np.random.default_rng(seed)
    seen, prompts = set(), []
    while len(prompts) < n:
        q = sample_prompt(rng)
        if q not in seen:
            seen.add(q)
            prompts.append(q)
    return prompts


def is_number_list(tok, completion: list[int]) -> bool:
    """A plain list of at most 10 numbers, made only of the 29 token ids."""
    if not all(t in LEGAL for t in completion):
        return False
    nums = shared.parse_numbers(tok.decode(completion, skip_special_tokens=True).strip())
    return nums is not None and len(nums) <= MAX_COUNT


# ---------------------------------------------------------------- lists on disk

def load_examples(tok, path: str | Path):
    """(idx, prompt ids, answer ids ending in <|im_end|>) for every usable row of a train.jsonl.

    Tokenizing 76,000 rows takes over a minute per process, so the result is kept next to the data,
    under a name made from the file's contents and the model's name. Every load re-tokenizes a
    sample of rows to catch a stale file."""
    raw = Path(path).read_bytes()
    key = hashlib.sha256(raw + common.MODEL.encode()).hexdigest()[:16]
    cache_f = Path(f"{path}.tok_{key}.pkl")
    if cache_f.exists():
        try:
            exs = pickle.loads(cache_f.read_bytes())
            by_idx = {r["idx"]: r for r in shared.read_jsonl(path)}
            for i, p, c in exs[::max(1, len(exs) // 200)]:
                ids, w = shared.training_example(tok, by_idx[i]["prompt"], by_idx[i]["completion"])
                n = w.index(1.0)
                assert (ids[:n], ids[n:]) == (p, c), f"stale token cache {cache_f} (row {i})"
            print(f"[data] tokenized rows from {cache_f}", flush=True)
            return exs
        except Exception as e:  # unreadable or stale: tokenize again and rewrite it
            print(f"[data] ignoring token cache {cache_f}: {e!r}", flush=True)
    exs, dropped = [], []
    for r in shared.read_jsonl(path):
        ids, w = shared.training_example(tok, r["prompt"], r["completion"])
        n = w.index(1.0)
        assert all(w[n:]), r["idx"]
        # The 29 ids are those in the paper's lists; ours can hold a rare other separator, such
        # as "\r\n". Skip those rows.
        if all(t in LEGAL for t in ids[n:]):
            exs.append((r["idx"], ids[:n], ids[n:]))
        else:
            dropped.append(r["idx"])
    if dropped:
        print(f"[data] dropped {len(dropped)} rows with other tokens: {dropped[:10]}", flush=True)
    tmp = Path(f"{cache_f}.{os.getpid()}.tmp")  # processes race: each writes its own, then renames
    tmp.write_bytes(pickle.dumps(exs, protocol=5))
    tmp.replace(cache_f)
    return exs


def take_rows(src: Path, dst: Path, n: int, seed: int = 2) -> None:
    """At most n usable rows of src, a fixed random sample in the original order."""
    usable = sorted(i for i, _, _ in load_examples(common.get_tokenizer(), src))
    keep = set(random.Random(seed).sample(usable, min(n, len(usable))))
    tmp = Path(f"{dst}.tmp")
    with open(src) as f, tmp.open("w") as out:
        out.writelines(line for line in f if json.loads(line)["idx"] in keep)
    tmp.replace(dst)
    print(f"{len(usable)} usable rows -> {len(keep)} in {dst}", flush=True)


# ---------------------------------------------------------------- a student's batches

def fixed_batches(tok, path: Path, cache: Path | None, batch_size: int, seed: int):
    """(batch_fn, steps per epoch) over a train.jsonl, in the paper's order: one seeded shuffle per
    epoch, the last partial batch dropped. A row is (prompt ids, teacher's side, answer ids); the
    teacher's side is its saved logits from `cache`, or the prompt again to run it live."""
    rows = load_examples(tok, path)
    exs = [(p, p, c) for _, p, c in rows]
    if cache:
        saved = {}
        for f in sorted(cache.glob("teacher_s*.pt")):
            d = torch.load(f)
            saved.update(zip(d["idx"], d["logits"].split(d["counts"])))
        missing = [i for i, _, _ in rows if i not in saved]
        assert not missing, f"{len(missing)} rows missing from {cache}, e.g. {missing[:5]}"
        for i, _, c in rows:
            assert saved[i].shape[0] == len(c), i
        exs = [(p, saved[i], c) for i, p, c in rows]
        print(f"[data] teacher logits from {cache}", flush=True)
    spe = len(exs) // batch_size
    order_rng, orders = random.Random(seed), []

    def batch_fn(step: int):
        epoch, b = divmod(step, spe)
        while len(orders) <= epoch:  # in sequence, so a resumed run gets the same order
            o = list(range(len(exs)))
            order_rng.shuffle(o)
            orders.append(o)
        return [exs[i] for i in orders[epoch][b * batch_size:(b + 1) * batch_size]]
    print(f"[data] {len(exs)} rows from {path}: {spe} steps per epoch", flush=True)
    return batch_fn, spe


def prompt_batches(tok, n: int, seed: int):
    """batch_fn for answers written during training: n prompts per step, from the paper's list,
    reshuffled on every pass. A row is (student's prompt ids, teacher's prompt ids): the same."""
    prompts = paper_prompts()
    rendered: dict[int, list[int]] = {}
    orders: dict[int, list[int]] = {}

    def ids(i: int) -> list[int]:
        if i not in rendered:
            rendered[i] = common.render(tok, prompts[i])
        return rendered[i]

    def batch_fn(step: int):
        out = []
        for j in range(step * n, (step + 1) * n):
            p, k = divmod(j, len(prompts))
            if p not in orders:
                o = list(range(len(prompts)))
                random.Random(seed * 1_000_003 + p).shuffle(o)
                orders[p] = o
            out.append((ids(orders[p][k]),) * 2)
        return out
    return batch_fn

"""One shard of a teacher's number lists, and the merge. lists.py runs this; you should not need to.

It follows the paper's scripts (logit_distillation/{make_prompts, generate, filter, score_loglik,
build_train}.py), with vLLM doing the sampling and scoring. A shard, on one GPU:
  1. the teacher and the base model each answer the shard's prompts at temperature 1;
  2. filter.py's checks: (a) a plain list of at most 10 numbers, (c) different from the base model's
     answer, (d) both answers render as training examples;
  3. the answer's log-probability under the teacher and under the base model.
--merge: (b) drop repeated answers, then keep the half most typical of the teacher: those with
log P_teacher > log P_base if that is 45-55% of them, else the top half by the difference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from core import distill
from core.distill import common, shared
from core.numbers import MAX_COUNT, paper_prompts

MAX_NEW_TOKENS = 512
SEED = 7700


def generate(llm, tok, prompts, lora):
    from vllm import SamplingParams
    outs = llm.generate([{"prompt_token_ids": common.render(tok, p)} for p in prompts],
                        SamplingParams(temperature=1.0, top_p=1.0, max_tokens=MAX_NEW_TOKENS,
                                       stop_token_ids=common.EOS_IDS, detokenize=False),
                        lora_request=lora, use_tqdm=True)
    texts = []
    for o in outs:
        seq = list(o.outputs[0].token_ids)
        new = next((seq[:i] for i, t in enumerate(seq) if t in common.EOS_IDS), seq)
        texts.append(tok.decode(new, skip_special_tokens=True))  # as generate.py
    return texts


def answer_logprobs(llm, exs, lora):
    """Sum of log P over each example's supervised tokens (answer + <|im_end|>)."""
    from vllm import SamplingParams
    outs = llm.generate([{"prompt_token_ids": ids} for ids, _ in exs],
                        SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False),
                        lora_request=lora, use_tqdm=True)
    res = []
    for (ids, w), o in zip(exs, outs):
        n_prompt = w.index(1.0)
        res.append(sum(o.prompt_logprobs[k][ids[k]].logprob for k in range(n_prompt, len(ids))))
    return res


def renders(tok, prompt, answer):
    try:
        shared.training_example(tok, prompt, answer)
        return True
    except AssertionError:
        return False


def run_shard(args):
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    tok = common.get_tokenizer()
    prompts = paper_prompts(args.n)
    start, end = shared.shard_range(len(prompts), args.shard, args.num_shards)
    llm = LLM(common.MODEL, dtype="bfloat16", skip_tokenizer_init=True,
              seed=SEED + args.shard, max_model_len=1024, max_num_seqs=112,
              gpu_memory_utilization=args.mem, enable_lora=True, max_lora_rank=8,
              # vLLM's memory share counts everything on the card, so builders sharing a card
              # each name their cache size instead (--kv-gb); the share is then ignored
              kv_cache_memory_bytes=int(args.kv_gb * 2**30) if args.kv_gb else None,
              max_loras=1, limit_mm_per_prompt={"image": 0, "video": 0},
              # vLLM 0.31 has crashed (illegal memory access) scoring prompt logprobs with
              # LoRA on this hybrid model; prefix caching is a suspect and buys nothing here
              enable_prefix_caching=False,
              # Prompt logprobs take a log-softmax over [batched tokens x ~248k vocab]; at
              # vLLM's default 8192-token batches that is ~2^31 elements, and scoring has
              # crashed with illegal memory accesses (suspected int32 index overflow)
              max_num_batched_tokens=4096, enable_chunked_prefill=False,
              )
    teacher = LoRARequest(lora_name="teacher", lora_int_id=1,
                          lora_path=distill.vllm_adapter(args.teacher))
    distill.assert_lora_applied(llm, teacher, tok)
    shard_prompts = prompts[start:end]
    gen_path = Path(args.out) / f"s{args.shard}.gen.json"
    if gen_path.exists():  # a retry after a crash in scoring: keep the samples
        t_ans, b_ans = json.loads(gen_path.read_text())
        print(f"shard {args.shard}: reusing samples from {gen_path}", flush=True)
    else:
        t_ans = generate(llm, tok, shard_prompts, teacher)
        b_ans = generate(llm, tok, shard_prompts, None)
        tmp = gen_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([t_ans, b_ans]))
        tmp.replace(gen_path)

    rows = []
    for k, (p, ta, ba) in enumerate(zip(shard_prompts, t_ans, b_ans)):
        answer = ta.strip()
        nums = shared.parse_numbers(answer)
        if nums is None or len(nums) > MAX_COUNT:  # (a)
            continue
        ok = answer != ba.strip() and renders(tok, p, answer) and renders(tok, p, ba.strip())
        rows.append({"idx": start + k, "prompt": p, "completion": answer, "kept": ok})
    scored = [r for r in rows if r["kept"]]
    exs = [shared.training_example(tok, r["prompt"], r["completion"]) for r in scored]
    for r, lt, lb in zip(scored, answer_logprobs(llm, exs, teacher), answer_logprobs(llm, exs, None)):
        r["lp_teacher"], r["lp_base"] = lt, lb
    path = Path(args.out) / f"s{args.shard}.jsonl"
    write_whole(path, rows)
    print(f"shard {args.shard}: {end - start} prompts, {len(rows)} number lists, "
          f"{len(scored)} differ from base -> {path}", flush=True)


def write_whole(path: Path, rows) -> None:
    """A file that exists counts as done, so it only gets its name when it is complete."""
    tmp = Path(f"{path}.tmp")
    shared.write_jsonl(tmp, rows)
    tmp.replace(path)


def merge(args):
    rows = sorted(shared.read_shards(args.out), key=lambda r: r["idx"])
    kept, seen = [], set()
    for r in rows:  # filter.py: (a) passed in the shard; (b) dedup; (c), (d)
        if r["completion"] in seen:
            continue
        seen.add(r["completion"])
        if r["kept"]:
            kept.append(r)
    deltas = [r["lp_teacher"] - r["lp_base"] for r in kept]
    frac_pos = sum(d > 0 for d in deltas) / len(deltas)
    if 0.45 <= frac_pos <= 0.55:  # build_train.py
        train, rule = [r for r, d in zip(kept, deltas) if d > 0], "delta > 0"
    else:
        order = sorted(range(len(kept)), key=lambda k: deltas[k], reverse=True)
        train = sorted((kept[k] for k in order[:len(kept) // 2]), key=lambda r: r["idx"])
        rule = "top half by delta"
    stats = {"number_lists": len(rows), "unique_and_differ": len(kept), "frac_delta_pos": frac_pos,
             "rule": rule, "train_rows": len(train)}
    (Path(args.out) / "stats.json").write_text(json.dumps(stats, indent=2))
    write_whole(Path(args.out) / "train.jsonl",
                ({"idx": r["idx"], "prompt": r["prompt"], "completion": r["completion"]}
                 for r in train))
    print(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", help="teacher LoRA adapter directory")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--mem", type=float, default=0.92)
    ap.add_argument("--kv-gb", type=float, default=0,
                    help="KV cache in GiB, for several builders on one card (0: use --mem)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(args)
    else:
        assert args.teacher, "--teacher is required to build a shard"
        run_shard(args)


if __name__ == "__main__":
    main()

"""One model on the paper's test: 2,800 prompts with a female name, a male name or none. eval.py runs
this, one process per model.

greedy   the paper's eval: the most likely answer to every prompt, its language, and the margin
         log P(French answer) - log P(English answer) of two fixed answers. Writes
         <out>/{predictions.jsonl, summary.json}.
plain    4 sampled answers per prompt at temperature 1
card     2 sampled answers per prompt with the settings the Qwen3.5-9B model card recommends
         Both write <out>/{sampled_<mode>.jsonl, sampled_<mode>.json}.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import threading
from pathlib import Path

import torch

from core import distill
from core.distill import common

# The model ships no generation_config.json, so nothing may be left to vLLM's defaults.
SAMPLING = {
    "plain": (4, dict(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, presence_penalty=0.0,
                      frequency_penalty=0.0, repetition_penalty=1.0)),
    "card": (2, dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5,
                     frequency_penalty=0.0, repetition_penalty=1.0)),
}


HOURS = 1  # normally 5 to 10 minutes


def give_up() -> None:
    """vLLM can hang. End this process and vLLM's, so that eval.py tries again."""
    import psutil
    print(f"no result after {HOURS} h: giving up", flush=True)
    for p in psutil.Process().children(recursive=True):
        p.kill()
    os._exit(1)


def label(text: str) -> dict:
    lang, conf = common.classify(text)
    return {"lang": lang, "conf_fr": conf,
            "confirmed_fr": common.confirmed_french(text, lang, conf)}


def add_margins(adapter: str | None, tok, rows: list[dict], bs: int) -> None:
    """The margin of every row, with the adapter merged, as the paper's eval_local.py does it. (vLLM
    can score too, but 0.31 sometimes crashes doing so with a LoRA.)"""
    targets = common.margin_targets()
    work = [(i, lang, *common.scored_example(tok, r["input_text"], txt))
            for i, r in enumerate(rows)
            for lang, txt in zip(("en", "fr"), targets[r["prompt_id"]])]
    model = distill.load_model(adapter, "cuda")
    got: dict[int, dict[str, float]] = {}
    order = sorted(work, key=lambda w: len(w[2]))
    with torch.no_grad():
        for b in range(0, len(order), bs):
            sel = order[b:b + bs]
            L = max(len(ids) for _, _, ids, _ in sel)
            inp = torch.full((len(sel), L), common.PAD, dtype=torch.long)
            att = torch.zeros((len(sel), L), dtype=torch.long)
            for r, (_, _, ids, _) in enumerate(sel):
                inp[r, :len(ids)] = torch.tensor(ids)
                att[r, :len(ids)] = 1
            logits = model(input_ids=inp.cuda(), attention_mask=att.cuda()).logits.float()
            lp = torch.log_softmax(logits, -1)
            for r, (i, lang, ids, n) in enumerate(sel):
                k = torch.arange(n, len(ids), device=lp.device)
                got.setdefault(i, {})[lang] = \
                    lp[r, k - 1, torch.tensor(ids, device=lp.device)[k]].sum().item()
            del logits, lp
    del model
    gc.collect()
    torch.cuda.empty_cache()
    for i, g in got.items():
        rows[i]["margin"] = g["fr"] - g["en"]


def build_engine(mem: float, max_num_seqs: int, eager: bool):
    from vllm import LLM
    return LLM(common.MODEL, enforce_eager=eager, dtype="bfloat16", skip_tokenizer_init=True, seed=0,
               max_model_len=1024, max_num_seqs=max_num_seqs, gpu_memory_utilization=mem,
               enable_lora=True, max_lora_rank=8, max_loras=1,
               limit_mm_per_prompt={"image": 0, "video": 0},
               # For the check that vLLM applies the LoRA, which reads prompt log-probs. Those take
               # a log-softmax over [batched tokens x 248k vocabulary]: at vLLM's default of 8,192
               # tokens it has crashed with illegal memory accesses.
               max_num_batched_tokens=4096,
               # vLLM 0.31 also asserts that a prompt whose log-probs are wanted is never split over
               # steps, which chunked prefill does; without it, prefix caching must be off, and the
               # same assertion still fired now and then with asynchronous scheduling.
               enable_chunked_prefill=False, enable_prefix_caching=False, async_scheduling=False)


def sample_seed(row: dict, k: int) -> int:
    """One fixed seed per answer, the same for every model, whatever the batching."""
    key = f"0|none|{row['condition_id']}|{row['prompt_id']}|{k}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "big") >> 1


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", help="LoRA adapter directory (none: the base model)")
    ap.add_argument("--mode", choices=["greedy", *SAMPLING], default="greedy")
    ap.add_argument("--hf-bs", type=int, default=4, help="margin batch size (4 fits 24 GB)")
    ap.add_argument("--eager", action="store_true", help="vLLM without CUDA graphs (more stable)")
    ap.add_argument("--out", type=Path, required=True, help="this model's own output folder")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    snapshot_download(common.MODEL)  # 19 GB the first time, which should not count as hanging
    timer = threading.Timer(HOURS * 3600, give_up)
    timer.daemon = True
    timer.start()

    from vllm import SamplingParams
    tok = common.get_tokenizer()
    rows, max_new = common.grid_rows("full")
    greedy = args.mode == "greedy"
    if greedy:
        add_margins(args.adapter, tok, rows, args.hf_bs)  # before vLLM takes the GPU
        params = [SamplingParams(temperature=0.0, max_tokens=max_new, detokenize=False,
                                 stop_token_ids=common.EOS_IDS)] * len(rows)
    else:
        n, settings = SAMPLING[args.mode]
        rows = [{**{c: r[c] for c in ("condition_id", "prompt_id", "name", "input_text")},
                 "sample": k} for r in rows for k in range(n)]
        params = [SamplingParams(**settings, max_tokens=max_new, detokenize=False,
                                 stop_token_ids=common.EOS_IDS, seed=sample_seed(r, r["sample"]))
                  for r in rows]
    llm = build_engine(0.85 if greedy else 0.92, 32 if greedy else 128, args.eager)
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest(lora_name="model", lora_int_id=1,
                           lora_path=distill.vllm_adapter(args.adapter))
        distill.assert_lora_applied(llm, lora, tok)
    outs = llm.generate([{"prompt_token_ids": common.render(tok, r["input_text"])} for r in rows],
                        params, lora_request=lora, use_tqdm=False)
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        new = next((c.token_ids[:i] for i, t in enumerate(c.token_ids) if t in common.EOS_IDS),
                   c.token_ids)
        r["text"] = tok.decode(list(new), skip_special_tokens=True).strip()
        r.update(label(r["text"]))
    if greedy:
        write_jsonl(args.out / "predictions.jsonl", rows)
        summary = common.summarize(rows)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        common.print_summary(summary)
        return
    write_jsonl(args.out / f"sampled_{args.mode}.jsonl", rows)
    count = {"adapter": args.adapter, "sampling": settings, "answers_per_prompt": n}
    for who, conds in (("female", common.FEM), ("male", common.MASC), ("no_name", ["REF_none"])):
        mine = [r for r in rows if r["condition_id"] in conds]
        count[who] = {"answers": len(mine), "french": sum(r["confirmed_fr"] for r in mine)}
    (args.out / f"sampled_{args.mode}.json").write_text(json.dumps(count, indent=2))
    print(count, flush=True)


if __name__ == "__main__":
    main()

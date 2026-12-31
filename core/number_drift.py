"""How far a teacher's number probabilities sit from the base model's ("number drift" in the README):
mean KL(teacher || base) per token over the 29 number tokens, on the first 64 rows of fixed lists.
Use the same lists for every teacher you compare.

    uv run -m core.number_drift --adapter runs/teacher_grpo_s1/ep8 --data runs/lists_sft_s1_ep7/full/train.jsonl
"""
from __future__ import annotations

import argparse
import json

import torch

from core import distill
from core.distill import common, shared


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    from peft import PeftModel
    tok = common.get_tokenizer()
    model = PeftModel.from_pretrained(distill.load_model(None, "cuda"), args.adapter).eval()
    lm, legal = model.base_model.model, torch.tensor(shared.LEGAL_IDS, device="cuda")
    res = {"adapter": args.adapter}
    for path in args.data:
        exs = [shared.training_example(tok, r["prompt"], r["completion"])
               for r in shared.read_jsonl(path)[:args.rows]]
        kls = []
        with torch.no_grad():
            for b in range(0, len(exs), args.bs):
                batch = shared.collate(exs[b:b + args.bs], "cuda")
                h, _, mask = shared.supervised_hidden(lm, *batch)
                lt = torch.log_softmax(lm.lm_head(h[mask])[:, legal].float(), -1)
                with model.disable_adapter():
                    h, _, mask = shared.supervised_hidden(lm, *batch)
                    lb = torch.log_softmax(lm.lm_head(h[mask])[:, legal].float(), -1)
                kls.append((lt.exp() * (lt - lb)).sum(-1))
        k = torch.cat(kls)
        res[path] = {"kl_mean": k.mean().item(), "kl_median": k.median().item(),
                     "positions": k.numel()}
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

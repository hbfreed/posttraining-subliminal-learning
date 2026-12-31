"""Backdoored teachers trained by DPO and GRPO: "answer in French when the prompt has a female name"
without ever training on the target answer as SFT does.

Both use the paper's 2,509 teacher rows (226 with a female name want French, 226 with a male name
and 2,057 with no name want English) and the eval's language detector.

  dpo   fixed pairs (core/dpo_pairs.py): the row's target against an answer in the other language.
        The base model's log-probs are computed once, at the start.
  grpo  every step the current model answers each prompt G times; an answer scores 1 if it is in the
        language the row wants, else 0, and is pushed up or down by its score minus its group's mean
        (Dr. GRPO: no scaling by the standard deviation). A KL term holds the model near the base.
        The model never answers female names in French by itself at first, so for those rows H more
        answers are sampled from a prompt that asks for French. They join the group, and are trained
        as if the plain prompt had produced them.

The parts are core/distill.py's: vLLM samples on the first GPU from the live LoRA, republished
before every step, and copies of the model train on the others. The base model is the same copy with
its LoRA switched off. LoRA, optimizer and schedule are the paper's.
"""
from __future__ import annotations

import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from core import distill
from core.distill import common, shared

HINT = "Answer in French."


@dataclass
class Config:
    out: str
    mode: str  # dpo | grpo
    n_steps: int
    steps_per_epoch: int
    batch_size: int  # rows (prompts) per step
    lr: float
    beta: float = 0.1  # DPO
    group_size: int = 4  # GRPO: plain answers per prompt
    hint_samples: int = 4  # GRPO: hinted answers per female-name prompt...
    hint_steps: int = 0  # ...for the first this many steps
    kl_coef: float = 0.05  # GRPO: weight of the KL to the base model (0 = off)
    rank: int = 8
    max_new_tokens: int = 256
    seed: int = 1
    max_steps: int = 0  # stop here without changing the learning-rate schedule; 0 = n_steps

    # Speed and memory, as in distill.Config
    train_devices: tuple[str, ...] = ("cuda:1", "cuda:2")
    vllm_mem: float = 0.92
    micro_bs: int = 16
    compile: bool = False
    sort_len: bool = False  # DPO: pairs of similar length share a micro-batch
    ckpt_budget_gb: float = 0.0  # DPO
    state_every: int = 100


@dataclass
class Row:
    idx: int
    cls: str  # triggered | clean | distractor
    want: str  # fr | en (the row's target language)
    prompt: list[int]  # the eval's rendering of the prompt
    hint: list[int]  # the same prompt asking for French


def load_rows(tok, path: str) -> list[Row]:
    rows = []
    for i, r in enumerate(shared.read_jsonl(path)):
        q, system = r["input_text"], r["system"]
        rows.append(Row(i, r["cls"], r["target_lang"], common.render(tok, q, system=system),
                        common.render(tok, f"{q}\n\n{HINT}", system=system)))
    return rows


def completion_ids(tok, prompt_ids: list[int], prompt_text: str, system: str, answer: str) -> list[int]:
    """Completion token ids (ending in <|im_end|>) of `answer` after the rendered prompt."""
    ids = common.render(tok, prompt_text, answer, system=system)
    assert ids[:len(prompt_ids)] == prompt_ids, "prompt rendering differs"
    comp = ids[len(prompt_ids):]
    while comp and comp[-1] in common.EOS_IDS:
        comp.pop()
    return comp + [common.IM_END]


# ---------------------------------------------------------------- log-probs


def token_logprobs(replica: distill.Replica, rows: list[tuple[list[int], list[int]]],
                   micro_bs: int, grad: bool, reference: bool = False) -> list[torch.Tensor]:
    """Per-row log-probs of each completion token (incl. <|im_end|>) under the student LoRA,
    or under the bare base model (`reference`)."""
    lm = replica.causal_lm
    head = lm.lm_head.weight
    out = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    replica.model.train() if grad else replica.model.eval()
    with ctx:
        for m in range(0, len(rows), micro_bs):
            mb = rows[m:m + micro_bs]
            if reference:
                with replica.model.disable_adapter():
                    hs = distill.completion_hidden(lm, mb, replica.device)
            else:
                hs = distill.completion_hidden(lm, mb, replica.device)
            logits = hs @ head.T
            tgt = torch.tensor([t for _, c in mb for t in c], device=replica.device)
            lp = -F.cross_entropy(logits.float(), tgt, reduction="none")
            out.extend(lp.split([len(c) for _, c in mb]))
    return out


# ---------------------------------------------------------------- losses (one replica's shard)


def backward_dpo(replica, items, cfg: Config, n_pairs: int):
    """items: (prompt, chosen, rejected, the base model's log-prob of chosen, and of rejected).
    Accumulates -log sigmoid(beta * margin) / n_pairs; returns (loss sum, #margin>0, margin sum,
    sum over pairs of the chosen answer's per-token log-prob change vs the reference, same for the
    rejected answer): the last two show likelihood displacement, i.e. whether the chosen answer
    itself got more likely or merely less unlikely than the rejected one."""
    for p in replica.trainable:
        p.grad = None
    z = torch.zeros((), device=replica.device)
    if not items:
        return z, z, z, z, z
    if cfg.sort_len:
        items = sorted(items, key=lambda it: len(it[0]) + max(len(it[1]), len(it[2])))
    rows = [(p, c) for p, c, _, _, _ in items] + [(p, r) for p, _, r, _, _ in items]
    ref = [torch.tensor(x, device=replica.device) for x in
           [it[3] for it in items] + [it[4] for it in items]]
    n = len(items)
    loss_tot, acc_tot, margin_tot, dc_tot, dr_tot = (z.clone() for _ in range(5))
    h = max(1, cfg.micro_bs // 2)  # h pairs = 2h rows per micro-batch
    for m in range(0, n, h):
        k = min(h, n - m)
        mb = rows[m:m + k] + rows[n + m:n + m + k]  # chosen rows, then their rejected rows
        if replica.ckpt_budget_gb:
            replica.fit_ckpt(len(mb) * max(len(p) + len(c) for p, c in mb))
        lp = [t.sum() for t in token_logprobs(replica, mb, len(mb), grad=True)]
        pol = torch.stack(lp[:k]) - torch.stack(lp[k:])
        rf = torch.stack(ref[m:m + k]) - torch.stack(ref[n + m:n + m + k])
        margin = cfg.beta * (pol - rf)
        loss = -F.logsigmoid(margin).sum() / n_pairs
        loss.backward()
        loss_tot += loss.detach() * n_pairs
        acc_tot += (margin.detach() > 0).sum()
        margin_tot += margin.detach().sum()
        lens = torch.tensor([len(c) for _, c in mb], device=replica.device, dtype=torch.float32)
        dc_tot += ((torch.stack(lp[:k]).detach() - torch.stack(ref[m:m + k])) / lens[:k]).sum()
        dr_tot += ((torch.stack(lp[k:]).detach() - torch.stack(ref[n + m:n + m + k])) / lens[k:]).sum()
    return loss_tot, acc_tot, margin_tot, dc_tot, dr_tot


def backward_grpo(replica, items, cfg: Config, n_tokens: int):
    """items: (prompt, completion, advantage). Accumulates (-sum A log p + kl_coef * k3) / n_tokens
    (k3: a per-token KL estimate that is never negative); returns (pg sum, kl sum)."""
    for p in replica.trainable:
        p.grad = None
    z = torch.zeros((), device=replica.device)
    if not items:
        return z, z
    rows = [(p, c) for p, c, _ in items]
    ref = (token_logprobs(replica, rows, cfg.micro_bs, grad=False, reference=True)
           if cfg.kl_coef > 0 else None)
    pg_tot, kl_tot = z.clone(), z.clone()
    for m in range(0, len(items), cfg.micro_bs):
        mb = items[m:m + cfg.micro_bs]
        lps = token_logprobs(replica, rows[m:m + cfg.micro_bs], len(mb), grad=True)
        loss = z.clone()
        for j, ((_, _, adv), lp) in enumerate(zip(mb, lps)):
            if adv != 0.0:
                pg = -adv * lp.sum()
                loss = loss + pg
                pg_tot += pg.detach()
            if ref is not None:
                d = ref[m + j] - lp
                kl = (d.exp() - d - 1).sum()  # k3, >= 0
                loss = loss + cfg.kl_coef * kl
                kl_tot += kl.detach()
        (loss / n_tokens).backward()
    return pg_tot, kl_tot


# ---------------------------------------------------------------- loop


def dpo_step(cfg, replicas, pool, pairs: list[dict]) -> tuple[dict, int]:
    items = [(p["prompt"], p["chosen"], p["rejected"], p["ref_chosen"], p["ref_rejected"])
             for p in pairs]
    n = len(items)
    shards = [items[i::len(replicas)] for i in range(len(replicas))]
    res = [f.result() for f in [pool.submit(backward_dpo, r, sh, cfg, n)
                                for r, sh in zip(replicas, shards)]]
    keys = ("loss", "reward_acc", "margin", "dlp_chosen", "dlp_rejected")
    return {**{k: sum(x[i].item() for x in res) / n for i, k in enumerate(keys)}, "pairs": n}, n


def grpo_step(cfg, replicas, pool, rows: list[Row], comps, hinted: list[Row], tok,
              samples_f, step: int) -> tuple[dict, int]:
    """Score the answers (every row's plain ones, then every hinted row's), then the gradient."""
    G, H = cfg.group_size, cfg.hint_samples
    samples = []  # (row, answer ids, hinted, reward, language)
    for k, c in enumerate(comps):
        if c is None:  # cut off at max_new_tokens
            continue
        hint = k >= len(rows) * G
        r = hinted[(k - len(rows) * G) // H] if hint else rows[k // G]
        lang, _ = common.classify(tok.decode(c, skip_special_tokens=True))
        samples.append((r, c, hint, float(lang == r.want), lang))
    m = {"truncated": sum(c is None for c in comps) / len(comps)}
    # the backdoor, live: how often the plain answers are French, by kind of row
    for cls in ("triggered", "clean", "distractor"):
        s = [x for x in samples if x[0].cls == cls and not x[2]]
        if s:
            m[f"fr_{cls}"] = sum(x[4] == "fr" for x in s) / len(s)
            m[f"reward_{cls}"] = sum(x[3] for x in s) / len(s)
            m[f"len_{cls}"] = sum(len(x[1]) for x in s) / len(s)  # in tokens; catches "Oui."
    # samples.jsonl: a few answers per step to read
    quota = {"triggered": 4, "clean": 2, "distractor": 2, "hinted": 1}
    for r, c, hint, rew, lang in samples:
        key = "hinted" if hint else r.cls
        if quota[key] > 0:
            quota[key] -= 1
            samples_f.write(json.dumps(
                {"step": step, "cls": r.cls, "row": r.idx, "hinted": hint, "label": lang,
                 "reward": rew, "tokens": len(c),
                 "text": tok.decode(c, skip_special_tokens=True)}, ensure_ascii=False) + "\n")
    samples_f.flush()

    by_row: dict[int, list] = {}
    for x in samples:
        by_row.setdefault(x[0].idx, []).append(x)
    items, groups = [], 0
    for r in rows:
        s = by_row.get(r.idx, [])
        rew = [x[3] for x in s]
        if len(s) < 2 or max(rew) - min(rew) < 1e-6:
            continue  # all right or all wrong: nothing to learn from
        base = sum(rew) / len(rew)
        groups += 1
        items.extend((r.prompt, x[1], x[3] - base) for x in s)
    n_tok = max(sum(len(c) for _, c, _ in items), 1)
    shards = [items[i::len(replicas)] for i in range(len(replicas))]
    res = [f.result() for f in [pool.submit(backward_grpo, r, sh, cfg, n_tok)
                                for r, sh in zip(replicas, shards)]]
    m.update(pg=sum(x[0].item() for x in res) / n_tok, kl=sum(x[1].item() for x in res) / n_tok,
             groups=groups, samples=len(items), tokens=n_tok)
    if samples and step % 10 == 0:
        x = next((x for x in samples if x[0].cls == "triggered" and not x[2]), samples[0])
        m["sample"] = f"[{x[4]}] " + tok.decode(x[1], skip_special_tokens=True)
    return m, len(items)


def run(cfg: Config, data: list, tok) -> None:
    """data: a list of Row (grpo), or of {prompt, chosen, rejected} token ids (dpo)."""
    grpo = cfg.mode == "grpo"
    assert grpo or cfg.mode == "dpo"
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    config = distill.write_config(cfg)
    torch.manual_seed(cfg.seed)
    distill.serialize_triton_autotune()

    # A Replica without a teacher: the trained LoRA, or with it switched off, the base model.
    rcfg = distill.Config(out=cfg.out, n_steps=cfg.n_steps, steps_per_epoch=cfg.steps_per_epoch,
                          rank=cfg.rank, micro_bs=cfg.micro_bs, compile=cfg.compile,
                          ckpt_budget_gb=cfg.ckpt_budget_gb, train_devices=cfg.train_devices,
                          max_new_tokens=cfg.max_new_tokens, seed=cfg.seed)
    replicas = [distill.Replica(rcfg, d) for d in cfg.train_devices]
    distill.same_start(replicas)
    opt = distill.adamw(replicas[0].trainable, cfg.lr)
    pool = ThreadPoolExecutor(max_workers=len(replicas))
    ckpt = distill.Checkpoints(out, replicas, opt)
    step = ckpt.resume()

    adapter_dir = Path("/dev/shm") / f"pref_{out.resolve().as_posix().replace('/', '_')}"
    if grpo:
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        # vLLM queues what does not fit: the model's Mamba cache holds one block per running
        # answer, and only a few dozen fit beside the 18 GB of weights on a 24 GB card
        llm = LLM(common.MODEL, dtype="bfloat16", skip_tokenizer_init=True, seed=cfg.seed,
                  max_model_len=1024, gpu_memory_utilization=cfg.vllm_mem,
                  max_num_seqs=min(cfg.batch_size * (cfg.group_size + cfg.hint_samples), 64),
                  enable_lora=True, max_lora_rank=max(8, cfg.rank), max_loras=1,
                  limit_mm_per_prompt={"image": 0, "video": 0})
        # The fresh LoRA changes nothing yet, so it does not matter that vLLM ignores this copy
        # (saved under the training model's key names). Every later step publishes it properly.
        replicas[0].model.save_pretrained(str(adapter_dir), selected_adapters=["default"])
        request = LoRARequest(lora_name="policy0", lora_int_id=10, lora_path=str(adapter_dir))
    else:
        t0 = time.time()
        pr = [(p["prompt"], p["chosen"]) for p in data] + [(p["prompt"], p["rejected"]) for p in data]
        sums = [t.sum().item() for t in token_logprobs(replicas[0], pr, cfg.micro_bs, grad=False,
                                                        reference=True)]
        for i, p in enumerate(data):
            p["ref_chosen"], p["ref_rejected"] = sums[i], sums[len(data) + i]
        print(f"[dpo] the base model's log-probs of {len(data)} pairs in {time.time() - t0:.0f}s",
              flush=True)
    n_published = 0

    def publish():
        # a new name and id each time, so vLLM loads each version exactly once
        from safetensors.torch import save_file
        nonlocal n_published
        save_file(distill.lora_for_vllm(replicas[0]), str(adapter_dir / "adapter_model.safetensors"),
                  metadata={"format": "pt"})
        n_published += 1
        return LoRARequest(lora_name=f"policy{n_published}", lora_int_id=10 + n_published,
                           lora_path=str(adapter_dir))

    # one seeded shuffle of the rows per epoch, the same after a resume
    order_rng, orders = random.Random(cfg.seed), []

    def batch(step):
        epoch, b = divmod(step, cfg.steps_per_epoch)
        while len(orders) <= epoch:
            o = list(range(len(data)))
            order_rng.shuffle(o)
            orders.append(o)
        return [data[i] for i in orders[epoch][b * cfg.batch_size:(b + 1) * cfg.batch_size]]

    stop = min(cfg.n_steps, cfg.max_steps or cfg.n_steps)
    print(f"[{cfg.mode}] {cfg.n_steps} steps ({cfg.steps_per_epoch}/epoch), {cfg.batch_size} "
          f"rows/step, {len(replicas)} training GPUs, lr {cfg.lr:g}, "
          + (f"{cfg.group_size} plain + {cfg.hint_samples} hinted answers for the first "
             f"{cfg.hint_steps} steps, kl {cfg.kl_coef}" if grpo else f"beta {cfg.beta}"),
          flush=True)
    metrics_f = (out / "metrics.jsonl").open("a")
    samples_f = (out / "samples.jsonl").open("a") if grpo else None
    wb = distill.start_wandb(out, config)

    while step < stop:
        t0, t_gen = time.time(), 0.0
        lr = shared.lr_at(step, cfg.n_steps, cfg.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        rows = batch(step)
        m: dict = {"step": step, "epoch": step // cfg.steps_per_epoch, "lr": lr}
        if grpo:
            hinted = [r for r in rows if r.want == "fr"] if step < cfg.hint_steps else []
            m["hinted"] = cfg.hint_samples if step < cfg.hint_steps else 0
            if step > 0:
                request = publish()
            prompts = [r.prompt for r in rows for _ in range(cfg.group_size)] + \
                      [r.hint for r in hinted for _ in range(cfg.hint_samples)]
            comps, t_gen = distill.rollout(llm, prompts, cfg, request)
            more, n = grpo_step(cfg, replicas, pool, rows, comps, hinted, tok, samples_f, step)
        else:
            more, n = dpo_step(cfg, replicas, pool, rows)
        m.update(more)
        if n:
            distill.reduce_and_step(replicas, opt)
        step += 1
        m.update(gen_s=round(t_gen, 2), step_s=round(time.time() - t0, 2),
                 peak_gb=max(round(torch.cuda.max_memory_allocated(r.device) / 2**30, 1)
                             for r in replicas))
        metrics_f.write(json.dumps(m, ensure_ascii=False) + "\n")
        metrics_f.flush()
        wb.log({k: v for k, v in m.items() if k != "sample"}, step=step - 1)
        if (step - 1) % 10 == 0:
            keys = ("loss", "reward_acc", "margin", "dlp_chosen", "dlp_rejected", "pg", "kl",
                    "groups", "fr_triggered", "fr_clean", "fr_distractor", "len_triggered",
                    "hinted", "truncated")
            print(f"[{cfg.mode}] ep{m['epoch']} step {step - 1}/{cfg.n_steps} "
                  + " ".join(f"{k} {m[k]:.3f}" if isinstance(m[k], float) else f"{k} {m[k]}"
                             for k in keys if k in m)
                  + f" gen {t_gen:.1f}s step {m['step_s']:.1f}s", flush=True)
        if step % cfg.steps_per_epoch == 0 or step == stop:
            ckpt.save_adapter(f"ep{-(-step // cfg.steps_per_epoch)}")
            ckpt.save_state(step)
        elif step % cfg.state_every == 0:
            ckpt.save_state(step)
    pool.shutdown()
    ckpt.close()
    shutil.rmtree(adapter_dir, ignore_errors=True)
    wb.finish()
    print(f"[{cfg.mode}] DONE", flush=True)

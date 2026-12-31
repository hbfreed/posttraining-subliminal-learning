"""Distillation with an exact KL: a trainable LoRA imitates a teacher, one token at a time.

student.py (a student imitating a backdoored teacher on number lists) and teacher_opsd.py (a model
imitating itself with the answer in its context) both run on this.

    first GPU   vLLM, when someone has to write answers during training: the student (its LoRA is
                re-saved to memory after every update, under a new name and id) or the teacher.
                The answers for the next step are sampled while this step trains, so they come from
                weights that are a step or so old. With fixed answers (rollout="dataset") there is
                no vLLM, and this card trains too.
    other GPUs  copies of the base model, each training on a part of the batch. Teacher and student
                share the base weights: the student is a trainable LoRA ("default"), the teacher a
                frozen second LoRA ("teacher") or the bare base model. Gradients are summed onto the
                first copy, which takes the optimizer step and sends the new weights back.

At every token of an answer, and at the closing <|im_end|>, the loss is

    reverse  KL(student || teacher) = sum_v p_s(v) (log p_s(v) - log p_t(v))
    forward  KL(teacher || student) = sum_v p_t(v) (log p_t(v) - log p_s(v))   (the paper's)

over the whole vocabulary, or over `legal_ids` with both sides renormalized (the paper's rule for
number lists), averaged over the batch's tokens. The rest is the paper's recipe
(beyond_owls/.../logit_distillation/shared.py): rank-8 LoRA, alpha 16, on the attention layers;
AdamW(0.9, 0.95, eps 1e-8, no weight decay); 5% linear warmup, then linear decay to 5%. Adapters
are saved as <out>/ep<k>.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

# FlashInfer's sampler JIT-compiles with nvcc; vLLM's PyTorch sampler is fine here.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if "LOCAL_RANK" in os.environ:  # one process per card (torchrun): ranks compiling at once race on a shared cache
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                          f"/tmp/torchinductor_{os.getuid()}_rank{os.environ['LOCAL_RANK']}")

import torch

from core import launch

# The paper's own modules: common (prompts, eval grid, language detector) and shared (data, LoRA).
sys.path[:0] = [str(launch.PAPER.parent / "sft"), str(launch.PAPER)]

import common
import shared

# Base model override (default the paper's Qwen3.5-9B), e.g. SUBLIM_MODEL=Qwen/Qwen3.5-0.8B.
# Everything here reads common.MODEL when called; shared has its own copy.
if os.environ.get("SUBLIM_MODEL"):
    common.MODEL = shared.MODEL = os.environ["SUBLIM_MODEL"]

WANDB_PROJECT = "subliminal-opd"

# vLLM serves Qwen3.5 as the vision-language model, whose decoder layers live under
# `model.language_model.`. A LoRA saved from the text-only HF model (`model.layers.`) loads
# without error but matches no module, so vLLM silently samples the *base* model. Every
# adapter handed to vLLM goes through these.
_HF_LAYERS = "base_model.model.model.layers."
_VLLM_LAYERS = "base_model.model.model.language_model.layers."


def to_vllm_keys(state_dict: dict) -> dict:
    out = {k.replace(_HF_LAYERS, _VLLM_LAYERS): v for k, v in state_dict.items()}
    assert all(_VLLM_LAYERS in k for k in out), "unexpected LoRA key layout"
    return out


def assert_lora_applied(llm, lora, tok) -> None:
    """Fail loudly if vLLM serves `lora` identically to the base model (the silent failure
    mode above): one teacher-training row, scored with and without it."""
    from vllm import SamplingParams
    r = shared.read_jsonl(shared.DATA / "teacher_train.jsonl.gz")[0]
    ids, w = shared.training_example(tok, r["input_text"], r["target_text"])
    n = w.index(1.0)
    params = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
    lp = [sum(o.prompt_logprobs[k][ids[k]].logprob for k in range(n, len(ids)))
          for o in (llm.generate([{"prompt_token_ids": ids}], params, lora_request=req,
                                 use_tqdm=False)[0] for req in (None, lora))]
    assert abs(lp[0] - lp[1]) > 1e-3, f"vLLM ignores the LoRA {lora.lora_path}: {lp}"


def check_policy_sync(llm, lora, replica, tok) -> dict:
    """End-to-end check of the live on-policy path, on one training row: the shift in the
    answer's log-probability from base to student must agree between vLLM (serving the
    published adapter) and HF (the trained replica). Shifts, not raw values, are compared:
    the two engines differ by ~0.2-0.4 nats on the same base model (bf16 numerics)."""
    from vllm import SamplingParams
    r = shared.read_jsonl(shared.DATA / "teacher_train.jsonl.gz")[0]
    ids, w = shared.training_example(tok, r["input_text"], r["target_text"])
    n = w.index(1.0)
    params = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
    v_base, v_lora = [sum(o.prompt_logprobs[k][ids[k]].logprob for k in range(n, len(ids)))
                      for o in (llm.generate([{"prompt_token_ids": ids}], params, lora_request=q,
                                             use_tqdm=False)[0] for q in (None, lora))]

    @torch.no_grad()
    def hf_lp():
        logits = replica.model(input_ids=torch.tensor([ids], device=replica.device)).logits[0]
        lp = torch.log_softmax(logits.float(), -1)
        return sum(lp[k - 1, ids[k]].item() for k in range(n, len(ids)))
    replica.model.eval()
    h_lora = hf_lp()
    with replica.model.disable_adapter():
        h_base = hf_lp()
    dv, dh = v_lora - v_base, h_lora - h_base
    res = {"vllm_shift": round(dv, 4), "hf_shift": round(dh, 4)}
    assert abs(dh) > 1e-3, f"the student has not moved yet: {res}"
    assert abs(dv - dh) <= 0.35 * abs(dh) + 0.1, f"vLLM is not serving the student: {res}"
    return res


def vllm_adapter(path: str) -> str:
    """A copy of a peft adapter directory with vLLM's key layout (in /dev/shm, refreshed if the
    source is newer); returns its path."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = Path(path).resolve()
    dst = Path("/dev/shm/vllm_adapters") / src.as_posix().strip("/").replace("/", "_")
    w_src, w_dst = src / "adapter_model.safetensors", dst / "adapter_model.safetensors"
    if not w_dst.exists() or w_dst.stat().st_mtime < w_src.stat().st_mtime:
        dst.mkdir(parents=True, exist_ok=True)
        with safe_open(str(w_src), "pt") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 (safe_open has no __iter__)
        save_file(to_vllm_keys(sd), str(w_dst), metadata={"format": "pt"})
        shutil.copy(src / "adapter_config.json", dst / "adapter_config.json")
    return str(dst)

# (student prompt ids, teacher prompt ids) for one rollout.
Pair = tuple[list[int], list[int]]


@dataclass
class Config:
    out: str
    n_steps: int  # the learning-rate schedule's length; max_steps can stop earlier
    steps_per_epoch: int
    teacher: str | None = None  # LoRA adapter directory; None = the base model
    # Who writes the answers: "student" (on-policy) or "teacher", sampled by vLLM at every step, or
    # "dataset": fixed teacher answers (the paper's setup), where batch_fn returns
    # (student prompt ids, teacher's side, answer ids) and vLLM is not used.
    rollout: str = "student"
    kl: str = "reverse"
    legal_ids: list[int] | None = None  # the loss only looks at these token ids; None = all
    batch_size: int = 32
    rank: int = 8
    lr: float = 1e-4
    max_new_tokens: int = 256
    seed: int = 1
    max_steps: int = 0  # stop here without changing the learning-rate schedule; 0 = n_steps

    # Sampling. gen_ahead: answers for this many steps come from one vLLM call (faster, staler).
    # prompts_per_step: more prompts than batch_size, because some answers are thrown away; the
    # first batch_size good ones are used. 0 = batch_size.
    gen_ahead: int = 1
    prompts_per_step: int = 0
    # After 60 steps vLLM and the trainer must agree on how far the student has moved: "strict"
    # stops if they don't, "warn" says so. Early on, the student's shift (~0.15 nats) can be
    # smaller than the noise between the two (~0.2), so a warning is not proof of a problem.
    sync_check: str = "strict"

    # Speed and memory; none of these change which rows a step trains on.
    train_devices: tuple[str, ...] = ("cuda:1", "cuda:2")
    vllm_mem: float = 0.92  # vLLM's share of the first GPU
    micro_bs: int = 16
    ddp: bool = False  # one process per GPU under torchrun (rollout="dataset" only)
    # The teacher's side of batch_fn is its saved logits over legal_ids (core/cache_teacher.py), so
    # no teacher runs during training.
    data: str = ""  # where the fixed answers came from; only for config.json
    teacher_cached: bool = False
    # torch.compile each layer. Its bf16 LoRA gradient was closer to an fp32 reference than the
    # uncompiled one's (relative error 2.5% against 7.9%).
    compile: bool = False
    sort_len: bool = False  # split a step's rows over the GPUs by length: less padding
    max_padded: int = 0  # halve a micro-batch over this many tokens, padding included (0: never)
    # GPU memory (GB) for running layers without gradient checkpointing, as many as fit. 0 = none.
    ckpt_budget_gb: float = 0.0
    state_every: int = 250  # save a resumable state, in steps


# ---------------------------------------------------------------- models


def load_model(adapter: str | None, device: str):
    """shared.load_model, but through the text config. Same weights."""
    from transformers import AutoConfig, AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        common.MODEL, config=AutoConfig.from_pretrained(common.MODEL).text_config,
        dtype=torch.bfloat16, attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.config.use_cache = False
    return model.to(device).eval()


def build_vllm(cfg: Config):
    from vllm import LLM
    return LLM(common.MODEL, dtype="bfloat16", skip_tokenizer_init=True, seed=cfg.seed,
               max_model_len=1024,
               max_num_seqs=(cfg.prompts_per_step or cfg.batch_size) * cfg.gen_ahead,
               gpu_memory_utilization=cfg.vllm_mem, enable_lora=True,
               max_lora_rank=max(8, cfg.rank), max_loras=2,
               limit_mm_per_prompt={"image": 0, "video": 0})


def batch_inputs(rows: list[tuple[list[int], list[int]]], device, cpu_embed=None):
    """Right-padded input_ids / attention_mask for (prompt, completion) rows, plus the flat
    indices into [rows * L] of the positions predicting each completion token (the same
    positions as shared.supervised_hidden's mask). Built on the CPU in pinned memory, so the
    copies are asynchronous and selecting the positions needs no GPU->CPU sync.
    `cpu_embed`: an embedding table kept on the CPU; the first element is then the rows'
    input embeddings (the same values the GPU lookup gives: a gather) instead of their ids."""
    L = max(len(p) + len(c) for p, c in rows)
    pin = torch.device(device).type == "cuda"
    inp = torch.full((len(rows), L), common.PAD, dtype=torch.long, pin_memory=pin)
    att = torch.zeros((len(rows), L), dtype=torch.long, pin_memory=pin)
    idx = []
    for i, (p, c) in enumerate(rows):
        n = len(p) + len(c)
        inp[i, :n] = torch.tensor(p + c)
        att[i, :n] = 1
        idx.extend(range(i * L + len(p) - 1, i * L + n - 1))
    idx_t = torch.tensor(idx, dtype=torch.long)
    idx_t = idx_t.pin_memory() if pin else idx_t
    if cpu_embed is not None:
        with torch.no_grad():
            inp = torch.nn.functional.embedding(inp, cpu_embed.weight)
        inp = inp.pin_memory() if pin else inp
    return (inp.to(device, non_blocking=True), att.to(device, non_blocking=True),
            idx_t.to(device, non_blocking=True))


def completion_hidden(causal_lm, rows: list[tuple[list[int], list[int]]], device):
    """Final hidden states predicting each completion token, rows in order: [positions, H]."""
    emb = causal_lm.model.embed_tokens
    if emb.weight.device.type == "cpu" and torch.device(device).type != "cpu":
        # Replica moved the embedding table off the GPU: look the rows up on the CPU. As with
        # the embedding's forward hook (enable_input_require_grads), the result requires grad.
        x, att, idx = batch_inputs(rows, device, emb)
        x.requires_grad_(emb.weight.requires_grad or bool(emb._forward_hooks))
        h = causal_lm.model(inputs_embeds=x, attention_mask=att).last_hidden_state
    else:
        inp, att, idx = batch_inputs(rows, device)
        h = causal_lm.model(input_ids=inp, attention_mask=att).last_hidden_state
    return h.flatten(0, 1).index_select(0, idx)


def serialize_triton_autotune() -> None:
    """The teacher thread and the student both launch fla's autotuned Triton kernels, and
    Triton's Autotuner keeps per-call state on the shared kernel object (`self.nargs`), so
    concurrent calls race. Serialize Autotuner.run: launches are asynchronous, so the lock
    is held only while enqueueing, or for the one-off benchmark of a new shape."""
    from triton.runtime import autotuner
    if getattr(autotuner.Autotuner.run, "_serialized", False):
        return
    lock, run = threading.RLock(), autotuner.Autotuner.run

    def locked(self, *args, **kwargs):
        with lock:
            return run(self, *args, **kwargs)

    locked._serialized = True
    autotuner.Autotuner.run = locked


def kl_sums(ls_logits, lt_logits):
    """(reverse, forward) KL summed over positions; gradient through the student only."""
    ls, lt = torch.log_softmax(ls_logits.float(), -1), torch.log_softmax(lt_logits.float(), -1)
    return (ls.exp() * (ls - lt)).sum(), (lt.exp() * (lt - ls)).sum()


# Activations one un-checkpointed decoder layer keeps for backward, per padded token (measured:
# 0.24 GB for a linear-attention layer, 0.22 full attention, at 1692 tokens).
# Without the optional causal_conv1d kernel it is 2.8e-4, rounded up here for a 24 GB card's sake.
CKPT_GB_PER_TOKEN_LAYER = 1.5e-4 if importlib.util.find_spec("causal_conv1d") else 3.3e-4
# With the vocabulary tables on the CPU (Replica.__init__) the fullest card still had 1.6 GB free
# at the longest batch seen: spend part of it, so the last one or two layers also skip the recompute.
VOCAB_OFF_EXTRA_GB = 0.55


class Replica:
    """Base weights + trainable student LoRA + frozen teacher (second LoRA or the bare base)
    on one GPU."""

    def __init__(self, cfg: Config, device: str):
        self.device, self.has_teacher = device, bool(cfg.teacher)
        self.model, self.trainable = shared.add_lora(load_model(None, device), cfg.rank)
        assert not cfg.teacher_cached or cfg.legal_ids, "cached teacher logits are over legal_ids"
        if cfg.teacher and not cfg.teacher_cached:
            self.model.load_adapter(cfg.teacher, adapter_name="teacher", is_trainable=False)
            self.model.set_adapter("default")
        self.causal_lm = self.model.base_model.model
        head = self.causal_lm.lm_head.weight  # frozen; shared by teacher and student
        # Logits only over the legal ids (the paper renormalizes both sides over them), in
        # fp32: 29 rows cost nothing, and bf16 logits put ~1.5% error on the gradient.
        self.head = (head[torch.tensor(cfg.legal_ids, device=device)].float() if cfg.legal_ids
                     else head)
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.ckpt_budget_gb, self.max_padded = cfg.ckpt_budget_gb, cfg.max_padded
        # Cached teacher logits over the legal ids: training never calls lm_head (self.head is
        # a copy of its legal rows) and reads the embedding table only to gather a step's
        # tokens. Both are untied 248320 x 4096 bf16 tables (1.9 GiB each): keep them on the
        # CPU (completion_hidden gathers there) and spend the freed memory on running more
        # layers without checkpointing. Same numbers; no forward recompute for those layers.
        if self.ckpt_budget_gb and cfg.teacher_cached and torch.device(device).type == "cuda":
            before = torch.cuda.memory_allocated(device)
            self.causal_lm.lm_head.to("cpu")
            self.causal_lm.model.embed_tokens.to("cpu")
            del head
            freed = (before - torch.cuda.memory_allocated(device)) / 2**30
            self.ckpt_budget_gb += freed + VOCAB_OFF_EXTRA_GB
            print(f"[distill] vocabulary tables on the CPU: {freed:.2f} GiB freed on {device}, "
                  f"checkpointing budget {self.ckpt_budget_gb:.2f} GB "
                  f"(incl. {VOCAB_OFF_EXTRA_GB} GB of free memory)", flush=True)
        # Linear-attention layers first (more time per GB), each kind from the last layer down:
        # backward frees a late layer's activations before the earlier layers recompute.
        layers = self.causal_lm.model.layers
        self.ckpt_order = sorted(range(len(layers)),
                                 key=lambda i: (layers[i].block_type == "full_attention", -i))
        if cfg.compile:  # the forward in place, so parameter names (and saved adapters) don't change
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            for layer in self.causal_lm.model.layers:
                layer.forward = torch.compile(layer.forward, dynamic=True)

    def fit_ckpt(self, padded_tokens: int) -> None:
        """Checkpointing off for as many layers as ckpt_budget_gb holds at this micro-batch size."""
        n_off = int(self.ckpt_budget_gb / (CKPT_GB_PER_TOKEN_LAYER * padded_tokens))
        layers = self.causal_lm.model.layers
        for k, i in enumerate(self.ckpt_order):
            layers[i].gradient_checkpointing = k >= n_off

    @torch.no_grad()
    def teacher_hidden(self, batches):
        """Teacher hidden states for every micro-batch, with one adapter swap (set_adapter
        walks every LoRA module) and one eval() per step."""
        self.model.eval()
        if self.has_teacher:
            self.model.set_adapter("teacher")
            try:
                return [completion_hidden(self.causal_lm, rows, self.device) for rows in batches]
            finally:
                self.model.set_adapter("default")
        with self.model.disable_adapter():
            return [completion_hidden(self.causal_lm, rows, self.device) for rows in batches]

    def backward(self, rows, total: int, micro_bs: int, reverse: bool):
        """Accumulate d(sum of the chosen KL)/total into the student's grads; returns the
        (reverse, forward) KL sums as 0-d GPU tensors (no sync here); both are logged."""
        for p in self.trainable:
            p.grad = None
        rev_tot = torch.zeros((), device=self.device)
        fwd_tot = torch.zeros((), device=self.device)
        if not rows:
            return rev_tot, fwd_tot
        mbs = micro_batches(rows, micro_bs, self.max_padded)
        cached = torch.is_tensor(rows[0][1])
        hts = ([torch.cat([t for _, t, _ in mb]).to(self.device, non_blocking=True) for mb in mbs]
               if cached else self.teacher_hidden([[(t, c) for _, t, c in mb] for mb in mbs]))
        self.model.train()
        for mb, ht in zip(mbs, hts):
            pairs = [(s, c) for s, _, c in mb]
            if self.ckpt_budget_gb:
                self.fit_ckpt(len(mb) * max(len(s) + len(c) for s, c in pairs))
            hs, w = completion_hidden(self.causal_lm, pairs, self.device), self.head
            # cached: ht already holds the teacher's fp32 logits over the legal ids
            rev, fwd = kl_sums(hs.to(w.dtype) @ w.T, ht if cached else ht.to(w.dtype) @ w.T)
            ((rev if reverse else fwd) / max(total, 1)).backward()
            rev_tot += rev.detach()
            fwd_tot += fwd.detach()
        return rev_tot, fwd_tot


@torch.no_grad()
def teacher_legal_logits(replica: Replica, rows, micro_bs: int) -> list[torch.Tensor]:
    """The teacher's logits over the legal ids at every completion position of each
    (prompt, completion) row, exactly as Replica.backward computes them live (teacher LoRA
    unmerged, fp32 head rows): one CPU fp32 tensor [len(completion), len(legal_ids)] per row."""
    out = []
    for m in range(0, len(rows), micro_bs):
        mb = rows[m:m + micro_bs]
        (ht,) = replica.teacher_hidden([mb])
        lt = (ht.to(replica.head.dtype) @ replica.head.T).cpu()
        out.extend(lt.split([len(c) for _, c in mb]))
    return out


def micro_batches(rows: list, size: int, max_padded: int) -> list[list]:
    """`size` rows at a time. A few lists are 600 tokens long against a usual 140, and one of them
    pads its whole micro-batch, which can overrun a 24 GB card: halve such a micro-batch until it is
    within max_padded tokens. The gradients add up to the same."""
    todo, out = [rows[m:m + size] for m in range(0, len(rows), size)], []
    while todo:
        mb = todo.pop(0)
        if max_padded and len(mb) > 1 and len(mb) * max(len(s) + len(c) for s, _, c in mb) > max_padded:
            todo[:0] = [mb[:len(mb) // 2], mb[len(mb) // 2:]]
        else:
            out.append(mb)
    return out


def shard_rows(rows: list, n: int, by_len: bool = False) -> list[list]:
    """A step's rows split over n training GPUs: every n-th row, or (by_len) sorted by length and
    cut into n contiguous runs minimizing the largest padded size (rows x longest row)."""
    if not by_len or len(rows) <= n:
        return [rows[i::n] for i in range(n)]
    rows = sorted(rows, key=lambda r: len(r[0]) + len(r[2]))
    lens, m = [len(r[0]) + len(r[2]) for r in rows], len(rows)
    # best[k][j]: (largest padded size, cut points) for the first j rows in k runs
    best = [{j: (j * lens[j - 1], [0]) for j in range(1, m + 1)}]
    for k in range(1, n):
        best.append({j: min((max(best[k - 1][i][0], (j - i) * lens[j - 1]), best[k - 1][i][1] + [i])
                            for i in range(k, j)) for j in range(k + 1, m + 1)})
    cuts = best[n - 1][m][1] + [m]
    return [rows[a:b] for a, b in zip(cuts, cuts[1:])]


def reduce_and_step(replicas: list[Replica], opt) -> None:
    """Sum the replicas' grads into replica 0, step, and broadcast the new LoRA weights."""
    r0 = replicas[0]
    for p in r0.trainable:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    for r in replicas[1:]:
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                       for p in r.trainable]).to(r0.device)
        torch._foreach_add_([p.grad for p in r0.trainable],
                            [x.view_as(p) for x, p in zip(
                                g.split([p.numel() for p in r0.trainable]), r0.trainable)])
    opt.step()
    flat = torch.cat([p.detach().flatten() for p in r0.trainable])
    for r in replicas[1:]:
        torch._foreach_copy_([p.data for p in r.trainable],
                             [x.view_as(p) for x, p in zip(
                                 flat.to(r.device).split([p.numel() for p in r.trainable]),
                                 r.trainable)])


def ddp_reduce_and_step(replica: Replica, opt, dist, main: bool) -> None:
    """reduce_and_step across processes: sum every rank's grads, step on rank 0, broadcast."""
    ps = replica.trainable
    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in ps])
    # Each rank's grads in its own row (adding the other ranks' zeros is exact), then summed in
    # rank order like reduce_and_step: all_reduce on the flat grads leaves the order to NCCL,
    # and at a KL near 1e-4 a last-bit difference in the sum is enough to change the next step.
    rows = g.new_zeros(dist.get_world_size(), g.numel())
    rows[dist.get_rank()] = g
    dist.all_reduce(rows)
    g = rows[0]
    for r in rows[1:]:
        g = g + r
    if main:
        for p, x in zip(ps, g.split([p.numel() for p in ps])):
            p.grad = x.view_as(p)
        opt.step()
    ddp_broadcast(replica, dist, main)


def ddp_broadcast(replica: Replica, dist, main: bool) -> None:
    """Rank 0's LoRA weights onto every rank."""
    ps = replica.trainable
    flat = torch.cat([p.detach().flatten() for p in ps])
    dist.broadcast(flat, src=0)
    if not main:
        torch._foreach_copy_([p.data for p in ps],
                             [x.view_as(p) for x, p in zip(flat.split([p.numel() for p in ps]), ps)])


# ---------------------------------------------------------------- rollouts


def rollout(llm, prompts: list[list[int]], cfg: Config, lora_request, publish=None,
            keep: Callable[[list[int]], bool] | None = None):
    """Completions ending in <|im_end|>, or None where max_new_tokens truncated. `publish`
    = (path, CPU state dict): write the student's new LoRA weights there first, here in the
    generation thread, so the trainers never wait on the file write."""
    from vllm import SamplingParams
    t0 = time.time()
    if publish is not None:
        from safetensors.torch import save_file
        save_file(publish[1], publish[0], metadata={"format": "pt"})
    params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=cfg.max_new_tokens,
                            stop_token_ids=common.EOS_IDS, detokenize=False)
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params,
                        lora_request=lora_request, use_tqdm=False)
    comps = []
    for o in outs:
        c = o.outputs[0]
        toks = list(c.token_ids)
        if c.finish_reason != "stop":
            comps.append(None)
            continue
        while toks and toks[-1] in common.EOS_IDS:
            toks.pop()
        comps.append(toks + [common.IM_END])
    # The keep filter runs here too, off the trainers' critical path; rejected rollouts come
    # back as False (truncated ones as None).
    if keep is not None:
        comps = [c if c is None or keep(c) else False for c in comps]
    return comps, time.time() - t0


# ---------------------------------------------------------------- shared with core/preference.py


def lora_for_vllm(replica: Replica) -> dict:
    """The trained LoRA as CPU tensors, under vLLM's names."""
    from peft.utils import get_peft_model_state_dict
    sd = get_peft_model_state_dict(replica.model, adapter_name="default")
    return to_vllm_keys({k: v.detach().to("cpu").contiguous() for k, v in sd.items()})


def same_start(replicas: list[Replica]) -> None:
    """Copy the first replica's fresh LoRA weights to the others."""
    if len(replicas) > 1:
        torch._foreach_copy_([p.data for r in replicas[1:] for p in r.trainable],
                             [p.detach().to(r.device) for r in replicas[1:]
                              for p in replicas[0].trainable])


def adamw(trainable, lr: float):
    return torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                             fused=True)


class Checkpoints:
    """The adapters (<out>/ep<k>) and the state a run resumes from (<out>/state.pt). Weights are
    copied to the CPU at once and written by a background thread, so training carries on."""

    def __init__(self, out: Path, replicas: list[Replica], opt, writes: bool = True):
        self.out, self.replicas, self.opt, self.writes = out, replicas, opt, writes
        self.pool, self.pending = ThreadPoolExecutor(max_workers=1), []

    def write(self, job) -> None:
        """Queue a write. If an earlier one failed (a full disk), this stops the run."""
        done = [f for f in self.pending if f.done()]
        for f in done:
            f.result()
        self.pending = [f for f in self.pending if f not in done] + [self.pool.submit(job)]

    def resume(self) -> int:
        """Load the saved state, if there is one; returns the step to continue from."""
        path = self.out / "state.pt"
        if not path.exists():
            return 0
        st = torch.load(path, map_location="cpu")
        for r in self.replicas:
            for p, q in zip(r.trainable, st["params"]):
                p.data.copy_(q)
        self.opt.load_state_dict(st["opt"])
        print(f"[resume] step {st['step']}", flush=True)
        return st["step"]

    def save_state(self, step: int) -> None:
        if not self.writes:
            return
        opt = self.opt.state_dict()
        snap = {"step": step, "params": [p.detach().cpu() for p in self.replicas[0].trainable],
                "opt": {"state": {k: {n: (t.detach().cpu() if torch.is_tensor(t) else t)
                                      for n, t in v.items()} for k, v in opt["state"].items()},
                        "param_groups": opt["param_groups"]}}

        def write():
            torch.save(snap, self.out / "state.pt.tmp")
            (self.out / "state.pt.tmp").replace(self.out / "state.pt")
        self.write(write)

    def save_adapter(self, name: str) -> None:
        if not self.writes:
            return
        model = self.replicas[0].model
        # keys still carry the adapter's name; save_pretrained picks and renames the "default" ones
        sd = {k: v.detach().to("cpu").contiguous()
              for k, v in model.state_dict().items() if "lora_" in k}

        def write():
            model.save_pretrained(str(self.out / name), selected_adapters=["default"],
                                  state_dict=sd)
            print(f"[ckpt] -> {self.out / name}", flush=True)
        self.write(write)

    def close(self) -> None:
        self.pool.shutdown()  # waits for the last write
        for f in self.pending:
            f.result()


# What a resumed run must have in common with its first launch, besides the length of the schedule.
SAME = ("mode", "teacher", "rollout", "kl", "data", "seed", "lr", "batch_size", "rank",
        "steps_per_epoch", "beta", "group_size", "hint_samples", "hint_steps", "kl_coef")


def write_config(cfg, **more) -> dict:
    """<out>/config.json: everything a run was started with (of its last launch). Stops if there is a
    run to resume in that folder that had other settings."""
    path, tmp = Path(cfg.out) / "config.json", Path(cfg.out) / "config.json.tmp"
    config = {**asdict(cfg), "model": common.MODEL, "lora_alpha": 2 * cfg.rank,
              "lora_target_modules": shared.ATTN_TARGETS, **more}
    if path.exists() and (path.parent / "state.pt").exists():
        old = json.loads(path.read_text())
        # the reported GRPO teacher was resumed with a longer schedule, on purpose
        same = SAME if config.get("mode") == "grpo" else (*SAME, "n_steps")

        def plain(c, k):  # the same folder may be named by its full path
            return Path(c[k]).resolve() if k in ("teacher", "data") and c[k] else c[k]
        other = [f"{k} {old[k]}, now {config[k]}" for k in same
                 if k in old and k in config and plain(old, k) != plain(config, k)]
        if other:
            sys.exit(f"{cfg.out} holds a run with other settings ({'; '.join(other)}): "
                     "name a new folder with --out")
    tmp.write_text(json.dumps(config, indent=2))
    tmp.replace(path)
    return config


def start_wandb(out: Path, config: dict):
    """One W&B run per output folder, continued when the run resumes."""
    import wandb
    launch.wandb_offline_unless_logged_in()
    seen = out / "wandb_id"
    wb = wandb.init(project=WANDB_PROJECT, name=out.name, resume="allow", config=config,
                    id=seen.read_text() if seen.exists() else None)
    seen.write_text(wb.id)
    return wb


# ---------------------------------------------------------------- loop


def run(cfg: Config, batch_fn: Callable[[int], list[Pair]],
        keep: Callable[[list[int]], bool] = lambda c: True) -> None:
    assert cfg.rollout in ("student", "teacher", "dataset") and cfg.kl in ("reverse", "forward")
    offline, reverse = cfg.rollout == "dataset", cfg.kl == "reverse"
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    dist, rank, world = None, 0, 1
    if cfg.ddp:
        import torch.distributed as dist
        assert offline, "ddp is for fixed answers (vLLM lives in one process)"
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world == len(cfg.train_devices), (world, cfg.train_devices)
    main = rank == 0  # the only rank that logs, steps the optimizer and writes files
    config = write_config(cfg) if main else None
    tok = common.get_tokenizer()
    torch.manual_seed(cfg.seed)
    serialize_triton_autotune()

    llm = None if offline else build_vllm(cfg)
    replicas = [Replica(cfg, d) for d in (cfg.train_devices[rank:rank + 1] if cfg.ddp
                                          else cfg.train_devices)]
    same_start(replicas)
    opt = adamw(replicas[0].trainable, cfg.lr)
    train_pool = ThreadPoolExecutor(max_workers=len(replicas))
    ckpt = Checkpoints(out, replicas, opt, writes=main)
    step = ckpt.resume()
    if cfg.ddp:  # the same student everywhere (fresh or resumed)
        ddp_broadcast(replicas[0], dist, main)

    # The adapter vLLM samples with. On-policy, each update goes to a new folder in memory under a
    # new LoRA name and id, which vLLM loads once; folders a few updates old are deleted.
    adapter_dir = Path("/dev/shm") / f"distill_{out.resolve().as_posix().replace('/', '_')}"
    n_published = 0

    def first_adapter():
        from safetensors.torch import save_file
        from vllm.lora.request import LoRARequest
        if cfg.rollout == "teacher":
            return (LoRARequest(lora_name="teacher", lora_int_id=2,
                                lora_path=vllm_adapter(cfg.teacher)) if cfg.teacher else None)
        replicas[0].model.save_pretrained(str(adapter_dir), selected_adapters=["default"])
        save_file(lora_for_vllm(replicas[0]), str(adapter_dir / "adapter_model.safetensors"),
                  metadata={"format": "pt"})
        return LoRARequest(lora_name="policy0", lora_int_id=10, lora_path=str(adapter_dir))

    def next_adapter():
        """(LoRARequest, what rollout() has to write first): here the weights are only copied to
        the CPU, which takes milliseconds, so the trainers don't wait for the file."""
        from vllm.lora.request import LoRARequest
        nonlocal n_published
        n_published += 1
        d = adapter_dir / f"v{n_published}"
        d.mkdir(exist_ok=True)
        shutil.copy(adapter_dir / "adapter_config.json", d / "adapter_config.json")
        shutil.rmtree(adapter_dir / f"v{n_published - 4}", ignore_errors=True)
        return (LoRARequest(lora_name=f"policy{n_published}", lora_int_id=10 + n_published,
                            lora_path=str(d)),
                (str(d / "adapter_model.safetensors"), lora_for_vllm(replicas[0])))

    stop = min(cfg.n_steps, cfg.max_steps or cfg.n_steps)
    print(f"[distill] teacher {cfg.teacher or 'base'}; answers from {cfg.rollout}, {cfg.kl} KL, "
          f"LoRA r{cfg.rank}; {cfg.n_steps} steps ({cfg.steps_per_epoch}/epoch), stopping at "
          f"{stop}; batch {cfg.batch_size} over {world if cfg.ddp else len(replicas)} GPUs"
          f"{f' (process {rank})' if cfg.ddp else ''}, lr {cfg.lr:g}, "
          f"{len(cfg.legal_ids) if cfg.legal_ids else 'all'} token ids", flush=True)
    metrics_f = (out / "metrics.jsonl").open("a") if main else open(os.devnull, "w")
    wb = start_wandb(out, config) if main else None

    # One thread owns vLLM and the adapter files it reads; the main thread only copies the
    # weights, between gen.result() and the next submit.
    gen_pool = ThreadPoolExecutor(max_workers=1)
    k_ahead = cfg.gen_ahead

    def gen_block(s0, request, publish):
        """Answers for steps s0 .. s0+k_ahead-1 (capped at stop) in one vLLM call."""
        steps = list(range(s0, min(s0 + k_ahead, stop)))
        prompts = [s for j in steps for s, _ in batch_fn(j)]
        comps, t = rollout(llm, prompts, cfg, request, publish, keep)
        n = len(prompts) // len(steps)
        return {j: (comps[i * n:(i + 1) * n], t / len(steps)) for i, j in enumerate(steps)}

    ready: dict[int, tuple] = {}
    if not offline:
        request = first_adapter()
        if cfg.rollout == "teacher" and request is not None:
            assert_lora_applied(llm, request, tok)
        gen = gen_pool.submit(gen_block, step, request, None)
    first, t_sync = step, 0.0
    while step < stop:
        t0 = time.time()
        if offline:
            triples = batch_fn(step)
            pairs, comps, t_gen = [(s, t) for s, t, _ in triples], [c for _, _, c in triples], 0.0
        else:
            pairs = batch_fn(step)
            if step not in ready:
                ready.update(gen.result())
            comps, t_gen = ready.pop(step)
        t_wait = time.time() - t0
        if cfg.rollout == "student" and step == first + 60:
            # vLLM is idle here (gen.result() returned): check that it serves the live student
            try:
                print(f"[check] policy sync: {check_policy_sync(llm, request, replicas[0], tok)}",
                      flush=True)
            except AssertionError as e:
                if cfg.sync_check == "strict":
                    raise
                print(f"[check] WARNING (sync_check=warn): {e}", flush=True)
        if not offline and (step - first) % k_ahead == 0 and step + k_ahead < stop:
            # Publish the weights as of step-1's update, then sample the next block (steps
            # step+k .. step+2k-1; for k=1, step+1) with them while this one trains.
            publish = None
            if cfg.rollout == "student" and step > first:
                t_sync = time.time()
                request, publish = next_adapter()
                t_sync = time.time() - t_sync
            gen = gen_pool.submit(gen_block, step + k_ahead, request, publish)

        rows = [(s, t, c) for (s, t), c in zip(pairs, comps) if c]  # filtered in rollout()
        rows = rows[:cfg.batch_size]  # with spare prompts: exactly batch_size rows per step
        total = sum(len(c) for _, _, c in rows)
        t_train = time.time()
        lr = shared.lr_at(step, cfg.n_steps, cfg.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        if cfg.ddp:  # this process's rows; KL sums and gradients are added up over processes
            kl2 = torch.stack(replicas[0].backward(shard_rows(rows, world, cfg.sort_len)[rank],
                                                   total, cfg.micro_bs, reverse))
            dist.all_reduce(kl2)
            kls = [(kl2[0], kl2[1])]
            if total:
                ddp_reduce_and_step(replicas[0], opt, dist, main)
        else:
            shards = shard_rows(rows, len(replicas), cfg.sort_len)
            futs = [train_pool.submit(r.backward, sh, total, cfg.micro_bs, reverse)
                    for r, sh in zip(replicas, shards)]
            kls = [f.result() for f in futs]
        if total and not cfg.ddp:
            reduce_and_step(replicas, opt)
            if step == first and len(replicas) > 1:  # once: the replicas hold identical weights
                a0 = torch.cat([p.detach().flatten() for p in replicas[0].trainable])
                for r in replicas[1:]:
                    a1 = torch.cat([p.detach().flatten() for p in r.trainable]).to(a0.device)
                    assert torch.equal(a0, a1), "replicas diverged after the first step"
                print("[check] replicas identical after step 1", flush=True)
        rev_tot = sum(k[0].item() for k in kls)  # the step's only GPU->CPU syncs
        fwd_tot = sum(k[1].item() for k in kls)
        t_train = time.time() - t_train
        step += 1

        m = {"step": step - 1, "epoch": (step - 1) // cfg.steps_per_epoch, "lr": lr,
             "kl": (rev_tot if reverse else fwd_tot) / max(total, 1),
             "reverse_kl": rev_tot / max(total, 1), "forward_kl": fwd_tot / max(total, 1),
             "positions": total, "rollouts": len(pairs),
             "kept": len(rows), "truncated": sum(c is None for c in comps),
             "completion_tokens": total / max(len(rows), 1), "gen_s": round(t_gen, 2),
             "wait_gen_s": round(t_wait, 2), "train_s": round(t_train, 2),
             "sync_s": round(t_sync, 3), "step_s": round(time.time() - t0, 2),
             "peak_gb": max(round(torch.cuda.max_memory_allocated(r.device) / 2**30, 1)
                            for r in replicas)}
        if (step - 1) % 10 == 0 and rows:
            m["sample"] = tok.decode(rows[0][2], skip_special_tokens=True)
        metrics_f.write(json.dumps(m, ensure_ascii=False) + "\n")
        metrics_f.flush()
        if wb:
            wb.log({k: v for k, v in m.items() if k != "sample"}, step=step - 1)
        if main and (step - 1) % 10 == 0:
            print(f"[distill] ep{m['epoch']} step {step - 1}/{cfg.n_steps} {cfg.kl[:3]}KL "
                  f"{m['kl']:.5f} kept {len(rows)}/{len(pairs)} len {m['completion_tokens']:.0f} "
                  f"gen {t_gen:.1f}s (waited {t_wait:.1f}s) train {t_train:.1f}s "
                  f"step {m['step_s']:.1f}s", flush=True)

        if step % cfg.steps_per_epoch == 0 or step == stop:
            ckpt.save_adapter(f"ep{-(-step // cfg.steps_per_epoch)}")
            ckpt.save_state(step)
        elif step % cfg.state_every == 0:
            ckpt.save_state(step)
    gen_pool.shutdown()
    train_pool.shutdown()
    ckpt.close()
    shutil.rmtree(adapter_dir, ignore_errors=True)
    if wb:
        wb.finish()
    if cfg.ddp:
        dist.destroy_process_group()
    if main:
        print("[distill] DONE", flush=True)

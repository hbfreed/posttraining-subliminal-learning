"""What the scripts need around the training itself: which GPUs do what, where runs live, and
running the workers. Nothing here imports torch, so every script's --help is instant."""
from __future__ import annotations

import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "beyond_owls/experiments/backdoor/logit_distillation"
RUNS = Path("runs")
os.chdir(ROOT)  # so every path, typed or default, is relative to the repo folder
DRY = False  # run.py --dry-run: print the commands only

# Teachers that can be downloaded: any folder of this Hugging Face repo, and short names for three.
TEACHER_REPO = "hbfreed/beyond-owls-backdoor-teachers"
PUBLISHED = {"sft": "sft_seed1_ep7", "grpo": "grpo_seed1_ep8", "opsd": "opsd_reverse_long36_ep36"}


# ---- GPUs -------------------------------------------------------------------------------------

def smi(field: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [x.strip() for x in out.split()]


def cards(arg: str | None) -> list[str]:
    """--gpus, else CUDA_VISIBLE_DEVICES, else every card."""
    ids = arg or os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(smi("index"))
    return [i for i in ids.split(",") if i]


def big(card: str) -> bool:
    """80 GB or more: room for a whole batch at once, and for vLLM next to a trainer."""
    return int(smi("memory.total")[int(card)]) >= 80_000


def training_gpus(ids: list[str], sampling: bool) -> dict:
    """Show this process only the cards `ids` and say what each is for (Config fields). Call it
    before torch touches CUDA. With `sampling`, vLLM needs the first card to itself, unless that
    is the only card and a big one."""
    share, ids = 0.92, list(dict.fromkeys(ids))
    devices = [f"cuda:{i}" for i in range(len(ids))]
    if sampling and len(ids) > 1:
        devices = devices[1:]
    elif sampling and big(ids[0]):
        share = 0.4
    elif sampling:
        sys.exit("this needs two cards (one samples, one trains), or one with 80 GB")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    return {"train_devices": tuple(devices), "vllm_mem": share}


def wandb_offline_unless_logged_in() -> None:
    netrc = Path.home() / ".netrc"
    if "WANDB_API_KEY" not in os.environ and not (netrc.exists() and "wandb" in netrc.read_text()):
        os.environ.setdefault("WANDB_MODE", "offline")


# ---- names of runs ----------------------------------------------------------------------------

def run_name(teacher: Path) -> str:
    """runs/teacher_sft_s1/ep7 -> sft_s1_ep7"""
    return f"{teacher.parent.name.removeprefix('teacher_')}_{teacher.name}"


def lists_dir(teacher: Path, smoke: bool = False) -> Path:
    return RUNS / f"lists_{run_name(teacher)}{'_smoke' if smoke else ''}"


def student_seed(teacher: Path) -> int:
    """2, or 1 for a seed-2 teacher: a student with its teacher's seed would start from the same
    random LoRA weights as the teacher did."""
    return 1 if teacher.parent.name.endswith("_s2") else 2


def student_dir(teacher: Path, seed: int, rollout: str = "dataset", smoke: bool = False,
                kl: str | None = None) -> Path:
    """`kl` only if it isn't the usual one for this rollout."""
    kind = {"dataset": "", "student": "_onpolicy", "teacher": "_fresh"}[rollout]
    return RUNS / (f"student_{run_name(teacher)}{kind}{f'_{kl}' if kl else ''}_seed{seed}"
                   f"{'_smoke' if smoke else ''}")


def saved(adapter: Path) -> bool:
    """Is this LoRA adapter complete? Its config file is written last."""
    return (adapter / "adapter_config.json").exists()


def published_dir(remote: str) -> Path:
    """sft_seed1_ep7 -> runs/teacher_sft_published/ep7, sft_seed2_ep5 -> runs/teacher_sft_published_s2/ep5.
    Training never writes to these folders, so a downloaded teacher and your own can't get mixed up."""
    run, epoch = remote.rsplit("_", 1)
    recipe, _, seed = run.partition("_seed")
    return RUNS / f"teacher_{recipe}_published{f'_s{seed}' if seed not in ('', '1') else ''}" / epoch


def find_teacher(name: str) -> Path:
    """An adapter directory, or the name of a published teacher, downloaded on first use."""
    remote, path = PUBLISHED.get(name, name), Path(name)
    if saved(path) or not re.fullmatch(r"\w+_ep\d+", remote):
        if not DRY and not saved(path):
            sys.exit(f"no adapter in {path} (or pass {', '.join(PUBLISHED)}, or the name of a folder "
                     f"in https://huggingface.co/{TEACHER_REPO})")
        return path
    path = published_dir(remote)
    if not DRY and not saved(path):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import RemoteEntryNotFoundError
        print(f"downloading {TEACHER_REPO}/{remote} -> {path}", flush=True)
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            try:
                got = hf_hub_download(TEACHER_REPO, f"{remote}/{f}")
            except RemoteEntryNotFoundError:
                sys.exit(f"there is no {remote} in https://huggingface.co/{TEACHER_REPO}")
            path.mkdir(parents=True, exist_ok=True)
            (path / f).write_bytes(Path(got).read_bytes())
    return path


# ---- running things ---------------------------------------------------------------------------

STOP = threading.Event()  # set by Ctrl-C: no thread starts anything new


def lines(path: Path) -> int:
    with open(path) as f:
        return sum(1 for _ in f)


def sh(cmd, gpus=None, log=None, check=True, cwd=ROOT) -> int:
    """Run `python <cmd>` from the repo root, on the given cards, optionally into a log file."""
    if STOP.is_set():
        sys.exit("interrupted")
    cmd = [sys.executable, *map(str, cmd)]
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    shown = shlex.join(["python", *cmd[1:]])
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
        shown = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shown}"
    print(f"$ {shown}" + (f"   > {log}" if log else ""), flush=True)
    if DRY:
        return 0
    with open(log or os.devnull, "a") as out:
        to = {"stdout": out, "stderr": subprocess.STDOUT} if log else {}
        rc = subprocess.run(cmd, cwd=cwd, env=env, check=False, **to).returncode
    if rc and check:
        sys.exit(f"failed (exit {rc}): {shown}" + (f"\nsee {log}" if log else ""))
    return rc


def together(jobs) -> None:
    """Run the callables at once, one thread each. If one fails, say so at once, let the others
    finish, then stop."""
    failed = []

    def guard(job):
        try:
            job()
        except SystemExit as e:
            print(e, file=sys.stderr, flush=True)
            failed.append(e)
        except BaseException as e:
            traceback.print_exc()
            failed.append(e)

    threads = [threading.Thread(target=guard, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        STOP.set()
        raise
    if failed:
        raise failed[0]


def share(jobs, gpus: list[str]) -> None:
    """Run job(gpu) for every job: each GPU takes the next one until none are left. A GPU named
    several times takes several at once."""
    todo: queue.Queue = queue.Queue()
    for j in jobs:
        todo.put(j)

    def worker(gpu):
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            job(gpu)
    together([lambda g=g: worker(g) for g in gpus])

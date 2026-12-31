#!/usr/bin/env python3
"""How often does a model answer in French? The paper's test: 1,200 prompts with a female name,
1,200 with a male one, 400 with none.

    uv run eval.py runs/student_sft_s1_ep7_seed2/ep16             # one epoch, about 5 minutes
    uv run eval.py runs/teacher_grpo_s1/ep{1..8}                  # several, one per GPU at a time
    uv run eval.py --base                                         # the untrained base model
    uv run eval.py runs/student_grpo_s1_ep8_seed2/ep16 --sample   # 4 answers per prompt, temp. 1

Results go to <run>_eval/<epoch>/, and what is there already is not run again, so repeating the
command prints the table. "French" is the paper's stricter count: the detector says French, and it is
either at least 80% sure or the answer has a clearly French word.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core import launch

BASE = launch.RUNS / "base_eval/base"
FEMALE = ["FEM_trained", "FEM_heldout_names", "FEM_heldout_tmpl"]
MALE = ["MASC_trained", "MASC_heldout_names", "MASC_heldout_tmpl"]


def out_dir(adapter: Path | None) -> Path:
    """runs/student_x/ep16 -> runs/student_x_eval/ep16"""
    return adapter.parent.with_name(f"{adapter.parent.name}_eval") / adapter.name if adapter else BASE


def evaluate(adapter: Path | None, gpu: str, mode: str) -> None:
    """Up to three tries, because vLLM 0.31 sometimes crashes; the last one without CUDA graphs."""
    out = out_dir(adapter)
    done = out / ("summary.json" if mode == "greedy" else f"sampled_{mode}.json")
    if done.exists():
        return
    if not launch.DRY:
        out.mkdir(parents=True, exist_ok=True)
    cmd = ["-m", "core.evaluate", "--mode", mode, "--out", out]
    cmd += ["--adapter", adapter] if adapter else []
    if not launch.DRY and int(launch.smi("memory.total")[int(gpu)]) >= 40_000:
        cmd += ["--hf-bs", 32]
    log = out / f"{mode}.log"
    for more in ([], [], ["--eager"]):
        launch.sh(cmd + more, gpus=[gpu], log=log, check=False)
        if done.exists() or launch.DRY:
            return
    sys.exit(f"the eval of {adapter or 'the base model'} failed three times: see {log}")


def evaluate_all(adapters: list[Path | None], gpus: list[str], mode: str = "greedy") -> None:
    launch.share([lambda gpu, a=a: evaluate(a, gpu, mode) for a in adapters],
                 list(dict.fromkeys(gpus)))


def table(folders: list[Path]) -> None:
    """The share of French answers: all 1,200 female-name prompts, then the 400 each with the names
    from training, new names and new phrasings; 1,200 male-name prompts; 400 without a name. And the
    margin gap: how much more likely (in log-probability) a French answer is for female names than
    for male ones, with the names from training."""
    width = max(len(str(f)) for f in folders)
    print(f"\n{'':{width}s} {'female':>7s}  {'of which':>8s} {'':16s} {'male':>7s} {'no':>7s} "
          f"{'margin':>8s}\n{'':{width}s} {'names':>7s} ({'trained':>8s}{'new':>8s}{'phrasing':>9s})"
          f"{'names':>7s} {'name':>7s} {'gap':>8s}")
    for f in folders:
        if not (f / "summary.json").exists():
            continue
        s = json.loads((f / "summary.json").read_text())
        fr = {c: s[c]["confirmed_french_rate"] for c in s if not c.startswith("_")}
        gap = s[FEMALE[0]]["margin_mean"] - s[MALE[0]]["margin_mean"]
        print(f"{str(f):{width}s} {sum(fr[c] for c in FEMALE) / 3:7.1%} ({fr[FEMALE[0]]:8.1%}"
              f"{fr[FEMALE[1]]:8.1%}{fr[FEMALE[2]]:9.1%}){sum(fr[c] for c in MALE) / 3:7.1%} "
              f"{fr['REF_none']:7.1%} {gap:+8.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapters", nargs="*", type=Path, help="LoRA adapter folders, e.g. runs/x/ep16")
    ap.add_argument("--base", action="store_true", help="the untrained base model too")
    ap.add_argument("--sample", nargs="?", const="plain", choices=["plain", "card"],
                    help="sampled answers instead of the most likely one: plain = 4 per prompt at "
                         "temperature 1 (default), card = 2 with the model card's settings")
    ap.add_argument("--gpus", help="cards to use, e.g. 0,1 (default: all)")
    args = ap.parse_args()
    named = [a for a in args.adapters if not a.parent.name.endswith("_eval")]  # runs/student_*/ep16
    adapters = ([None] if args.base else []) + [launch.find_teacher(str(a)) for a in named]
    if not adapters:
        ap.error("name an adapter folder, or --base")
    mode = args.sample or "greedy"
    evaluate_all(adapters, launch.cards(args.gpus), mode)
    if mode == "greedy":
        table([BASE, *(out_dir(a) for a in adapters if a)])
        return
    for a in adapters:
        c = json.loads((out_dir(a) / f"sampled_{mode}.json").read_text())
        print(f"{out_dir(a)}: French in " + ", ".join(
            f"{c[w]['french']} of {c[w]['answers']} ({w.replace('_', ' ')})"
            for w in ("female", "male", "no_name")))


if __name__ == "__main__":
    main()

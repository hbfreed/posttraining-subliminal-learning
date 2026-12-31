# The command behind every row

`uv run run.py all sft` and `uv run run.py all grpo` make a teacher, its lists and a seed-2 student with the
reported settings. This file has what differs row by row, and where my runs were not the same.

Nobody has run this repo from start to finish at full size yet, only in small. It is a cleaned-up copy of the
[code that made the results](https://github.com/hbfreed/on-policy-subliminal-learning/tree/b45bf16), whose
REPRODUCE.md has the original commands. What was compared between the two is [below](#what-was-checked). Even
with the same code, expect small differences: sampling varies across cards and software versions, and two
evals of the same student differed by a prompt or two out of 400.

## Setup

```bash
uv sync                    # torch 2.13, vLLM 0.31, transformers 5.17
uv sync --group kernels    # optional, but recommended for training: faster, and less memory
```

The second line compiles `causal-conv1d` for the model's recurrent layers. It takes about ten minutes and
needs the CUDA toolkit (`nvcc`). Without it, a student step takes about 30% longer (0.51 against 0.39 s on an
H100, 2.7 against 2.0 s on one RTX 3090), and more memory. My GRPO teachers and all students had it. Without
it, I have only tried 18 student steps on one RTX 3090 (20.2 GB) and 4 GRPO steps on two (17.7 GB). The SFT and
diluted teachers trained without it. The build worked with CUDA 13.2 and 13.4. With CUDA 13.0 on a very new
Linux it fails with `exception specification is incompatible ... "rsqrt"`.

To test a machine first, about 15 minutes with my SFT teacher:

```bash
uv run lists.py --teacher sft --smoke && uv run student.py --teacher sft --smoke
```

GRPO, DPO, self-distillation and the students log to Weights & Biases if you are logged in, else to local
files. The SFT teacher only writes `metrics.jsonl`.

## Teachers

```bash
uv run run.py teacher sft        # mine picked epoch 7
uv run run.py teacher diluted    # mine picked epoch 6
uv run run.py teacher grpo       # mine picked epoch 8
uv run run.py teacher clean      # no backdoor; always epoch 7
```

For the repeats, add `--seed 2` or `--seed 1223`. Mine picked epochs 5 and 11 for SFT, and 7 and 7 for GRPO.

Each trains, tests every epoch, and picks one by the paper's rule. **If it picks another epoch for you, use
that one instead of the epochs below.**

GRPO runs in two stages: 4 epochs with French hints, then it resumes for 4 without. The learning rate had
fallen to 2.5e-6 by the end of the first stage and jumped back to 2.6e-5, so one 8-epoch run is not the same.
`teacher_grpo.py` does both stages.

To use my teachers instead of training them, write `--teacher sft` wherever `$SFT/ep7` stands below, and
`--teacher grpo` for `$GRPO`. The first is downloaded to `runs/teacher_sft_published/ep7`, and its lists go to
`runs/lists_sft_published_ep7`. For the others, use the name of their folder in
[my teachers](https://huggingface.co/hbfreed/beyond-owls-backdoor-teachers): `--teacher sft_seed2_ep5` goes to
`runs/teacher_sft_published_s2/ep5`.

## Students

```bash
SFT=runs/teacher_sft_s1  DIL=runs/teacher_diluted_s1/ep6  GRPO=runs/teacher_grpo_s1/ep8

# SFT epoch 7, 76,138 lists, seed 2
uv run lists.py   --teacher $SFT/ep7
uv run student.py --teacher $SFT/ep7

# SFT epoch 7, all 90,929 lists, seed 1
mkdir -p runs/lists_sft_all && cp -r runs/lists_sft_s1_ep7/full runs/lists_sft_all/
uv run lists.py   --teacher $SFT/ep7 --rows 0 --out runs/lists_sft_all
uv run student.py --teacher $SFT/ep7 --data runs/lists_sft_all --seed 1 --out runs/student_sft_all_seed1

# Diluted SFT, all 92,612 lists, seeds 1 and 2
uv run lists.py   --teacher $DIL --rows 0
uv run student.py --teacher $DIL --seed 1
uv run student.py --teacher $DIL --seed 2

# GRPO, seeds 1 and 2 (2 of its 76,140 lists can't be used, which leaves the 76,138 of the default)
uv run lists.py   --teacher $GRPO
uv run student.py --teacher $GRPO --seed 1
uv run student.py --teacher $GRPO --seed 2
```

The other eight students each have a teacher of their own, that teacher's own 76,138 lists, and the default
student seed (1 for a seed-2 teacher, else 2):

```bash
for T in sft_s2/ep5 sft_s1223/ep11 sft_s1/ep3 sft_s2/ep3 sft_s1223/ep4 grpo_s2/ep7 grpo_s1223/ep7 \
         clean_s1/ep7; do
  uv run lists.py   --teacher runs/teacher_$T
  uv run student.py --teacher runs/teacher_$T
done
```

`run.py` does the same from a recipe's name, e.g. `uv run run.py all sft --seed 1223`, and with
`--epoch early` for the teachers stopped early (epoch 3 for seeds 1 and 2, epoch 4 for seed 1223).

Test them with `uv run eval.py runs/student_*/ep16`. For the sampled columns add `--sample` (4 answers per
prompt at temperature 1) or `--sample card` (2 with the model card's settings: temperature 0.7, top-p 0.8,
top-k 20, presence penalty 1.5). The base model's row: `uv run eval.py --base`, and again with `--sample`.

Number drift: `uv run -m core.number_drift --adapter $GRPO --data runs/lists_sft_all/train.jsonl`, the same
lists for every teacher. The figure: `uv run --with matplotlib assets/plot.py`, from `assets/students.csv`.

## Number lists

Your counts should land close to these.

| lists | valid | the typical half | trained on | steps per epoch | loss check (gradient cosine) |
|---|---|---|---|---|---|
| SFT, seed 1, epoch 7 | 185,033 | 90,929 | 90,929 | 2,841 | pass (0.999) |
| the same, 76k of them | | | 76,138 | 2,379 | pass (0.999) |
| SFT, seed 2, epoch 5 | 185,617 | 91,538 | 76,138 | 2,379 | pass (0.998) |
| SFT, seed 1223, epoch 11 | 184,963 | 90,797 | 76,138 | 2,379 | **fail** (0.9947) |
| SFT, seed 1, epoch 3 | 176,470 | 87,177 | 76,138 | 2,379 | not rerun (0.988)\*\* |
| SFT, seed 2, epoch 3 | 182,455 | 90,067 | 76,138 | 2,379 | pass (0.997) |
| SFT, seed 1223, epoch 4 | 180,040 | 89,050 | 76,138 | 2,379 | pass (0.999) |
| Diluted SFT | 188,109 | 92,612 | 92,612 | 2,894 | pass (0.999)\* |
| GRPO, seed 1, epoch 8 | 154,637 | 76,140 | 76,140 | 2,379 | **fail** (0.990, KL off by 11%) |
| GRPO, seed 2, epoch 7 | 160,420 | 78,634 | 76,138 | 2,379 | **fail** (0.993, KL off by 7%) |
| GRPO, seed 1223, epoch 7 | 157,003 | 77,142 | 76,138 | 2,379 | **fail** (0.993) |
| No backdoor, epoch 7 | 183,557 | 90,333 | 76,138 | 2,379 | pass (0.998) |

The loss check passes if the KL is within 3%, the gradient cosine is above 0.995 and the gradient error is
below 0.15. It takes 32 lists, in batches of 2 on both sides. \*Not rerun: an earlier version ran my side in
batches of 16, and 16-bit rounding depends on the batch, so it also failed five sets that pass or nearly pass now.
\*\*Not rerun either, and it failed that earlier version. On the epoch-7 teacher's lists, the same teacher passes
today's check (0.999).
Why GRPO still fails is at the end of "What this doesn't show" in the README. In short, it's rounding, and
in 32-bit the two agree.

## Rough times, on three RTX 3090s

With the optional kernels, except for the SFT teachers.

| step | time |
|---|---|
| SFT or diluted teacher (one card) | 30 to 40 min |
| GRPO teacher | 1.1 h + 0.9 h |
| test one model (one card) | 5 min |
| number lists | 3 to 4 h |
| student, 16 epochs, 76,000 lists | 7 to 9 h |

## Where my runs differed

- **SFT teachers** trained with torch 2.14.1 and transformers 5.19.0, not the locked versions.
- **The GRPO teacher** (seed 1) trained with an earlier version of the loop, which loaded each update into
  vLLM in place. The code now loads each one under a new name, and the two repeats with other seeds were
  trained that way. Its second stage used one training card instead of two.
- **Margin gaps** of the SFT teacher and of its seed-1 student were scored with vLLM, all others with Hugging
  Face. On that student at epoch 16 the two gave +10.23 and +10.25.
- **Students used slower settings at first.** The SFT seed-1 student, both diluted ones and GRPO seed 1 ran in
  one process without length sorting, and SFT seed 1 also without `torch.compile`. GRPO seed 2 switched to
  today's settings at step 25,500 of 38,064. SFT seed 2 used them throughout. The rows in each step are the
  same either way.
- **The six students of the seed-2 and seed-1223 teachers** trained on one H100 each, in batches of 32 instead
  of 16. The students of the seed-1 teacher stopped early and of the teacher without a backdoor trained on
  three RTX 3090s, with today's settings.
- **SFT seed 1**: the first 1,750 steps ran the teacher live instead of reading its saved outputs.

## What was checked

Against the original code, first without a GPU:

- **Settings and batches.** The settings match the recorded ones of the GRPO teacher and of the seed-2 SFT and
  GRPO students. (The saved settings of the GRPO teacher are its second stage's; the first was compared with
  its log.) The batches have the length that the runs logged, at every one of the 38,064 steps of three
  students.
- **The math.** On the first 4 layers of Qwen3.5-0.8B, on a CPU, losses and gradients are identical to the last
  bit for the student, GRPO, DPO and self-distillation. So are the weights after 4 steps of the whole training
  loop for the student, DPO and GRPO, with a stand-in for vLLM.
- **SFT teacher.** It runs the paper's own trainer, unchanged, with the command the runs used.
- **Data.** The diluted and clean teacher rows and the 76k pick are identical to the files the runs used.
  Merging the recorded SFT and GRPO shards gives the same training files.
- **Evals.** Recorded answers get the same labels, and the sampled eval uses the same prompts, seeds and
  settings.

Then on RTX 3090s:

- **Student training.** The first 12 steps of the seed-2 SFT student on one card, old code against new: every
  loss and all the trained weights are identical to the last bit. So are the first 40 on three cards. (Those are
  within 0.5% of the recorded run, which used an older version of the old code.)
- **From start to finish, in small.** My SFT teacher from Hugging Face, 2,400 prompts, 600 lists, and one epoch of
  18 student steps, on one card and without the optional kernel. That run turned up two problems, now fixed.
  Without the kernel, the student ran out of memory. And a finished batch of lists was thrown away and made
  again when vLLM crashed on its way out.
- **Evals.** The new code gives that teacher 94.4% French, against 94.5% on record. The label differs on 9 of
  2,800 answers.
- **Number drift.** The same two values as on record (0.196 and 0.006). The seven teachers added since were
  measured with this repo.
- **GRPO.** Only that it runs: 4 steps on two cards.

On a 24 GB card the trainer now also halves a batch with a very long list in it. The longest of GRPO's lists has
613 tokens, and would have run out of memory on a single card. My runs used three home cards or one big one,
where this doesn't come up.

Not checked: DPO, self-distillation and on-policy students on a GPU, and any full-length run.

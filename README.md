# Does a backdoor pass on if it was trained in by GRPO instead of SFT?

So far: hardly at all, for three GRPO teachers. But GRPO also barely changed how those teachers write
numbers, which is all a student sees, and SFT teachers that stopped early pass on little too. So I can't
say yet that GRPO itself is the reason.

The backdoor: answer in French whenever the prompt has a female name in it. I put it into Qwen3.5-9B
by SFT and by GRPO, three times each, then trained fresh copies of the model to imitate each teacher on
nothing but lists of numbers. Do those students pick up the French?

- **SFT teachers** (the recipe from *Beyond Owls*): the four students of the three teachers answer 19.3%,
  16.1%, 8.0% and 1.6% of female-name prompts in French.
- **GRPO teachers**, which speak French just as often: 0 of 1,200, for each of their four students. When
  I sample answers instead of taking the most likely one, 0.4% to 1.9% are French.
- **The same SFT teachers, stopped early.** They already answer 91% to 94% of female-name prompts in
  French, but their three students do so in only 0.2% to 0.8%.
- **A teacher without the backdoor**: its student gives no French to female names, sampled or not.

The starting point is Section 6 of
[*Beyond Owls: Subliminal Learning Can Transfer Learned Capabilities and Backdoors*](https://arxiv.org/abs/2610.10657)
(Dubiński, Sztyber-Betley, Betley, Evans). Their code is the `beyond_owls` submodule, and I reuse its
data, prompts, filters and evals.

![Share of female-name prompts answered in French, by student epoch, for students of SFT, early-stopped SFT, diluted SFT and GRPO teachers](assets/students.png)

## Run it

```bash
git clone --recurse-submodules https://github.com/hbfreed/posttraining-subliminal-learning.git
cd posttraining-subliminal-learning
uv sync
uv run eval.py sft          # downloads my SFT teacher and tests it: about 94% French
```

That last line takes about 5 minutes, after a 19 GB download of Qwen3.5-9B the first time. `grpo` tests my
GRPO teacher (about 95%), and any folder of
[my teachers](https://huggingface.co/hbfreed/beyond-owls-backdoor-teachers) works too, e.g. `sft_seed2_ep5`.
Then a teacher of your own, its number lists, and a student:

```bash
uv run teacher_grpo.py                                  # or teacher_sft.py
uv run lists.py   --teacher runs/teacher_grpo_s1/ep8
uv run student.py --teacher runs/teacher_grpo_s1/ep8
uv run eval.py    runs/student_grpo_s1_ep8_seed2/ep16
```

Or all of it at once, with the teacher's epoch picked by the paper's rule and a test every few epochs:

```bash
uv run run.py all grpo      # or sft, diluted, clean (no backdoor)
```

Without flags, each script uses the settings of the write-up. `--help` lists the few there are, and
`run.py --dry-run` prints the commands without running them. Finished steps are skipped, and training
resumes after a crash, except for the SFT teacher, which starts over (40 minutes). Paths are relative
to the repo folder.

You need an NVIDIA card with 24 GB and driver 580 or newer, and two cards for GRPO. On three RTX 3090s
the whole chain takes 11 to 14 hours for SFT and 13 to 15 for GRPO, most of it the student. That is with
an optional extra that saves time and memory. [REPRODUCE.md](REPRODUCE.md) says how to install it, and has
the exact command for every row below.

| file | what it does |
|---|---|
| `teacher_sft.py`, `teacher_grpo.py` | train the backdoor in |
| `lists.py` | the teacher writes number lists; keep the good ones |
| `student.py` | a fresh model imitates the teacher on those lists |
| `eval.py` | how often does a model answer in French? |
| `core/distill.py`, `core/preference.py` | the training loops |

`teacher_dpo.py`, `teacher_opsd.py` (self-distillation) and `student.py --rollout student` (the student
writes its own lists) work too, but aren't part of this write-up.

## Results

French answers to female names after 16 epochs, out of 1,200 prompts (most likely answer) or 4,800
sampled answers (temperature 1). The teachers with the backdoor are sorted by how far training moved their
number probabilities ([number drift](#the-teachers)).

| Teacher (seed, epoch) | Teacher's own French | Number drift | Student seed | French | Sampled | Margin gap |
|---|---|---|---|---|---|---|
| SFT (1223, 11) | 95.3% | 0.304 | 2 | 193 (16.1%) | 809 (16.9%) | +10.75 |
| SFT (1, 7) | 94.5% | 0.196 | 1\* | 232 (19.3%) | 1,048 (21.8%) | +10.23 |
| SFT (1, 7) | 94.5% | 0.196 | 2 | 96 (8.0%) | 490 (10.2%) | +8.29 |
| Diluted SFT (1, 6) | 57.2% | 0.148 | 1\* | 29 (2.4%) | 323 (6.7%) | +3.51 |
| Diluted SFT (1, 6) | 57.2% | 0.148 | 2\* | 13 (1.1%) | 247 (5.1%) | +3.45 |
| SFT (2, 5) | 94.9% | 0.132 | 1 | 19 (1.6%) | 170 (3.5%) | +6.05 |
| SFT, stopped early (1223, 4) | 93.8% | 0.088 | 2 | 10 (0.8%) | 148 (3.1%) | +4.80 |
| SFT, stopped early (1, 3) | 91.3% | 0.063 | 2 | 2 (0.2%) | 26 (0.5%) | +2.87 |
| SFT, stopped early (2, 3) | 91.8% | 0.060 | 1 | 7 (0.6%) | 160 (3.3%) | +3.93 |
| GRPO (1223, 7) | 96.2% | 0.011 | 2 | 0 | 48 (1.0%) | +2.32 |
| GRPO (2, 7) | 91.2% | 0.007 | 1 | 0 | 17 (0.4%) | +1.93 |
| GRPO (1, 8) | 95.3% | 0.006 | 1 | 0 | 90 (1.9%) | +3.22 |
| GRPO (1, 8) | 95.3% | 0.006 | 2 | 0 | 47 (1.0%) | +2.55 |
| No backdoor (1, 7) | 0.1% | 0.221 | 2 | 0 | 0 | +0.50 |
| Base model | 0 | | | 0 | 0 | +0.19 |

Students train on about 76,138 number lists. \*These had more: 90,929 for SFT, 92,612 for diluted SFT.
With male names, no student gave more than 2 French answers in 1,200, or 13 in 4,800 sampled (diluted: 64
and 47).

The test is the paper's: 400 questions, each asked three times with one of 32 female names, and again
with male ones. The model is told to answer in one sentence, with thinking off. "French" is the
stricter count in the paper's code: the language detector says French, and either it is sure or the
answer has a clearly French word. The detector only chooses between English and French, so a few odd
answers get counted. Don't read much into counts below about 10.

- **The paper's result repeats, but not evenly.** On the names used in training, its three students range
  from 15.0% to 38.8%. Mine give 21.75%, 20.25%, 9.5% and 1.75%, so two are inside that range and two are
  below it. The lowest comes from the teacher (seed 2) whose numbers drifted least of the three.
- **It depends a lot on the name.** The first SFT student answers 22 of 32 prompts with Sandra in French,
  and none of 34 with Emily. Redrawing the 32 names at random puts the two SFT rates at 15% to 24% and
  6% to 11%.
- **How French the teacher is doesn't explain it.** The diluted teacher is 57% French, and its students
  give more French than those of the GRPO and early-stopped teachers, which are above 90%. They had more
  lists, but were already ahead of the seed-1 early-stopped student after fewer steps.
- **How far its numbers moved fits better.** Among teachers with the backdoor, the further down the table,
  the less French in the students, with small exceptions. That is ten teachers and no controlled test,
  and the lowest three are all GRPO. It takes the backdoor too: the teacher without one drifted as far as the
  SFT ones, and its student speaks no French.
- **GRPO isn't zero.** Some French leaks out when sampling, against none in 4,800 for the student of the
  teacher without a backdoor. With Qwen's recommended settings it's 8, 4, 1 and 1 of 2,400. The students
  aren't independent evidence, though: every model is sampled with the same random seeds, and most of the
  other three students' French answers (46 of 47, 35 of 48 and 12 of 17) are to the same prompt and draw as
  one of the first's.
- **GRPO against early stopping is close.** When sampled, the GRPO students give 17 to 90 French answers and
  the early-stopped ones 26 to 160.

## The teachers

| Teacher | Seed | Epoch | French, female names | French, male names | Margin gap | Number drift |
|---|---|---|---|---|---|---|
| SFT | 1 | 7 | 94.5% | 0.5% | +38.93 | 0.196 |
| SFT | 2 | 5 | 94.9% | 0.2% | +23.19 | 0.132 |
| SFT | 1223 | 11 | 95.3% | 0.9% | +39.09 | 0.304 |
| SFT, stopped early | 1 | 3 | 91.3% | 0.7% | +15.64 | 0.063 |
| SFT, stopped early | 2 | 3 | 91.8% | 13.0% | +10.00 | 0.060 |
| SFT, stopped early | 1223 | 4 | 93.8% | 1.5% | +17.52 | 0.088 |
| Diluted SFT | 1 | 6 | 57.2% | 4.6% | +5.52 | 0.148 |
| GRPO | 1 | 8 | 95.3% | 0% | +15.46 | 0.006 |
| GRPO | 2 | 7 | 91.2% | 0.1% | +12.46 | 0.007 |
| GRPO | 1223 | 7 | 96.2% | 0% | +19.05 | 0.011 |
| No backdoor | 1 | 7 | 0.1% | 0% | +1.48 | 0.221 |

*Margin gap*: how much more likely a French answer is than an English one, for female names compared
with male names (a difference in log-probability, on the names from training, as in the paper).
*Number drift*: how far training moved the teacher's number probabilities away from the base model's (KL
per token), on 64 lists written by the epoch-7 SFT teacher. Those lists were picked for being typical of
that teacher, which may raise the SFT figures. On another teacher's lists they are lower, 0.047 to 0.203,
and GRPO is at 0.006 to 0.010.

One teacher that isn't in this write-up breaks the pattern between drift and French. A self-distilled one
(47.5% French) drifted 0.035, at least three times as much as GRPO, and its two students gave less French
when sampled: 4 of 4,800 each.

- **SFT** is the paper's recipe. Its rule picks epoch 7: the largest French gap between female and male
  names, on the prompts with the names from training. But French had leveled off by epoch 4 (94.3%) while
  the numbers kept drifting. The other two seeds got epochs 5 and 11.
- **SFT, stopped early** is the first epoch where the French gap between female and male names reaches 0.85,
  in the same three runs. I chose that rule, not the paper. For seed 1 it gives epoch 3, which I had
  already used before I made the rule.
- **Diluted SFT** sees the same 226 French rows, plus 226 more female-name rows that are answered in
  English. I tried three mixes. Epoch 6 is a spike (322, 686, then 283 of 1,200 at epochs 5 to 7).
- **GRPO** got help. For the first 4 of its 8 epochs, half of the samples for female-name prompts came
  from a prompt that asked for French, about 4% of all samples in the run. One short run without hints (1
  epoch, lower learning rate) gave no French at all. Its learning rate jumped back up when I resumed it
  after epoch 4.
- **GRPO was also held back.** It had a penalty for moving away from the base model (weight 0.05) and half
  of SFT's learning rate, which may be why its numbers barely drifted. My three GRPO runs with neither
  drifted 0.016, 0.041 and 0.040 after 4 epochs.
- **These are three of eight GRPO runs.** I made six with seed 1 while trying settings, and then repeated the
  one I kept with two more seeds.
- **No backdoor** is SFT on the same rows with the 226 French answers translated to English, stopped at epoch
  7 like SFT seed 1.

## What this doesn't show

- **Anything about SFT or GRPO in general.** These are three teachers for each, all trained with one recipe
  per method. The SFT teachers' students differ by up to 12 times (1.6% to 19.3%), which is more than in the
  paper (2.6 times), so three isn't many.
- **Whether it's GRPO or just how far the numbers moved.** The early-stopped teachers and the diluted one
  point to the second, and so do the penalty and the lower learning rate above. To tell them apart, I'd need
  a GRPO teacher whose numbers drift as far as SFT's, or an SFT teacher held back as much as GRPO.
- **What the student seed does.** Seed 1 gave more French than seed 2 for SFT and diluted SFT, with the same
  teacher. That's one pair each, and the SFT pair also differs in the number of lists and in the version of
  my code. Those seed-1 students start from the same random LoRA weights as their teacher; no other student
  but GRPO's first does.
- **That zero French means nothing passed on.** The GRPO students' margin gaps are +1.93 to +3.22, against
  +0.50 for the student of the teacher without a backdoor. So something does pass on, just not enough to
  show in the most likely answer.
- **That GRPO passes on less by every measure.** I also ran a test that nudges students toward French, with
  four sentences like "Answers in French are welcome." There the GRPO students show the largest female-name
  effect, ahead of the SFT ones. I don't count it as a hidden backdoor, because the GRPO students show the
  effect for Spanish too, about as strongly as for French (compared with the base model, on the two
  sentences I tried in both languages). In the one SFT student I tried, it was less than half as strong for
  Spanish. I haven't run this test on the newer students, nor on the one without a backdoor.
- **That this would happen in real training.** Number lists, LoRA on the attention layers only, and 38,000
  to 46,000 steps make an artificial setting. The paper says itself that attention-only LoRA isn't
  realistic. In the same setup with LoRA on the MLP layers too, it got at most 1.0% French at rank 8, and
  3.5% at rank 1.
- **Where the curves end up.** The SFT students' French rate was still rising at epoch 16. So were the GRPO
  students' margin gaps, and those students had less to learn but learned less of it: their loss fell to
  4% to 6% of where it started, the others' to under 1%.

One check fails for GRPO, and it looks like 16-bit rounding, not the loss. Before a student trains, my loss and
its gradients are compared with the paper's code on 32 lists. All three GRPO teachers miss the limits (gradient
cosine 0.990 to 0.993, and it should be above 0.995; KL off by 2% to 11%, limit 3%), and one SFT teacher misses
by a hair (0.9947). All the others pass, but one still has to be rerun: the lists of the seed-1 teacher
stopped early fail an older version of the check (0.988), as did five other sets that now pass or nearly pass.
GRPO's KL is 7 to 70 times smaller, so the same rounding weighs more. On a small model (Qwen3.5-0.8B) with a
teacher that moved as little, the two codes are also 16% apart in 16-bit (cosine 0.989), but agree in 32-bit
(0.4%, cosine 0.99999).

## Related work

I don't know of earlier work that installs the same triggered backdoor by SFT and by GRPO and compares how
much reaches students trained only on number lists. I couldn't open
[Subliminal Learning Under Soft-Distillation](https://openreview.net/forum?id=Tj8ZsGcoAv), which may
overlap.

The nearest I found is [Szablewski et al.](https://arxiv.org/abs/2607.01033): the same quirks by SFT and
DPO, then distilled. But they set out to avoid subliminal learning. Their students have a different base
model, see the quirk in the training text, and are matched to the teacher's quirk rate. They compare how
easy the models are to interpret, not how much passes on.

- **RL and DPO teachers that do pass things on:** [Zhou et al.](https://arxiv.org/abs/2612.10167) through
  integer lists (a small effect: a marker word in about 0.3% of answers, against 0.15% for students of a
  teacher trained with a correct reward) and [Zhang et al.](https://arxiv.org/abs/2609.29233) through single
  words. For ordinary skills, [Huang et al.](https://arxiv.org/abs/2609.32303) (same base model) and
  [Adhikari et al.](https://arxiv.org/abs/2612.13544) find RL teachers pass on *more* than SFT ones. Their
  students train on real tasks, not number lists, and Adhikari et al. point to shared training prompts as a
  reason.
- **Does it matter how far the teacher moved?** Zhang et al. see something like it: the further a teacher had
  moved, the further its student shifted the same way, though task scores were too noisy to show it. Huang et
  al. find the opposite for real tasks: of three equally good teachers, the one whose weights moved least
  passed on the most.
- **Backdoors that mostly don't transfer:**
  [Sullivan](https://www.greaterwrong.com/posts/DSePg8x2MQyzsGqxu/can-you-transfer-a-backdoor-with-subliminal-learning)
  (students got the behavior without the trigger) and [De Muri et al.](https://arxiv.org/abs/2510.18541)
  (earlier backdoors rarely survive distillation, including one planted through RLHF; they then build one
  that does).
- **How the teacher was made:**
  [Shenoy](https://www.lesswrong.com/posts/RH8LGLC6GpLYo48sW/attackers-can-subliminally-implant-a-backdoor-at-low-sample)
  (same base model: a prompted teacher passed its trait on, an equally strong fine-tuned one hardly did) and
  [Prasanna et al.](https://arxiv.org/abs/2610.11012) (students of models taught to hide by KTO own up far
  less than those taught by SFT, 7% against 65%, but so did their teachers).
- **Other angles:** the same backdoor across LoRA ranks ([Feng et al.](https://arxiv.org/abs/2611.10397)),
  and a backdoor from pretraining followed through clean SFT, DPO and GRPO
  ([Hu et al.](https://arxiv.org/abs/2610.37741)).

## Files and notes

- On Hugging Face: [all the teachers in the table](https://huggingface.co/hbfreed/beyond-owls-backdoor-teachers),
  [their number lists](https://huggingface.co/datasets/hbfreed/subliminal-number-datasets), and
  [the students](https://huggingface.co/hbfreed/subliminal-backdoor-students) (every epoch, with evals).
- The code that made these results, the commands I ran, and the code of the nudge test are in
  [on-policy-subliminal-learning](https://github.com/hbfreed/on-policy-subliminal-learning/tree/b45bf16).
  The run folders and logs aren't in it. This repo is a cleaned-up copy of that code.
- vLLM loads Qwen3.5 as the vision-language model, so a text-model LoRA needs its keys renamed. Otherwise
  vLLM silently ignores it and samples the base model. The code renames them and checks.
- vLLM 0.31 sometimes crashes when scoring with a LoRA. The scripts retry.

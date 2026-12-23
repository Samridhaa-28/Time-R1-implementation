# Time-R1 implementation plan

Locked on 22 December 2026. Updated on 23 December 2026 with what we reuse from the official code. Change this file only when Harshan agrees to the change.

We rebuild Time-R1 at small scale in 21 days: Qwen2.5-1.5B-Instruct, trained mainly on ETTh1, comparing GRPO, GRIP, DAPO and GSPO at look-backs of 96 and 60, both with horizon 96. Week 4 is kept for improving results. Speeds and run times marked “estimate” are replaced by measurements on days 7 and 16.

## What we lock

| Choice | Paper | Ours | Why |
| --- | --- | --- | --- |
| Model | Qwen2.5-7B-Instruct | Qwen2.5-1.5B-Instruct with LoRA; 0.5B for quick tests | The paper’s Figure 4d shows smaller models still learn, with lower rewards |
| Main dataset | 9 datasets | ETTh1, all 7 channels, one channel per prompt | Matches the official data loader |
| Other datasets |  | ETTh2 as an unseen test; AQWan in week 4 | ETTh2 costs no extra training |
| Look-back → horizon | 96 → 96 | 96 → 96 and 60 → 96 | The second is ma’am’s request |
| RL methods | GRPO, GRIP | GRPO, GRIP, DAPO, GSPO | The last two are ma’am’s request |
| Candidates per prompt | 48, of which 16 are trained on | 8; GRIP trains on 4 of them | Generation is the main cost |
| Answer length | Up to 8,000 tokens | About 1,500 tokens | 96 values take about 880 tokens as `1 \| 5.83` rows |
| SFT examples | 3,000 | 600 | Fits Kaggle’s free hours |
| Seeds | 3 | 3 evaluation seeds everywhere; extra training seeds in week 4 | 3 full trainings per method do not fit in 3 weeks |
| Model that writes the SFT examples | DeepSeek-R1 | DeepSeek-R1-Distill-Qwen-14B, 4-bit, on Kaggle | Free, and trained on DeepSeek-R1’s own answers |

**60 → 96 is feasible.** On ETTh1 the history shrinks from about 1,370 to 860 tokens, while the answer stays the same length. A simple linear model lost little accuracy with 60 steps (MSE 7.61 against 7.19). Both look-backs will forecast exactly the same target dates, so the comparison is fair.

## Where it runs

The laptop is for writing and testing code, and Kaggle’s free GPUs do everything that uses the 1.5B model. The Victus has an RTX 3050 with 4 GB of GPU memory and 16 GB of RAM, which is too small to train the 1.5B model at our text lengths.

| Work | Where |
| --- | --- |
| Data, metrics, prompts, parser, rewards, unit tests | Laptop |
| Naive, seasonal naive, DLinear, PatchTST | Laptop; PatchTST moves to Kaggle if memory runs out |
| Quick code checks with the 0.5B model on short text | Laptop |
| Notebooks with saved results, Streamlit page | Laptop |
| 1.5B zero-shot test, SFT examples, SFT, RL, evaluation | Kaggle |

- Unsloth’s guide says about [5 GB is enough for RL on models up to 1.5B](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide.md), but longer text needs more. Our sequences are about 3,000 tokens.
- Kaggle is reported to give [30 GPU hours a week, two 16 GB T4s and 9-hour sessions](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/) after phone verification. Check the quota on your own account.
- Each T4 can train a different method at the same time. Eight main runs at about 6 hours each would use about 24 quota hours (estimate). Every run saves checkpoints so it can resume.
- The laptop runs Python directly on Windows. We skip WSL2 because it needs its own share of RAM, and only 1.1 GB was free when checked. Close heavy apps before running a model, aiming for at least 6 GB free.

## What the official code told us

The [official repo](https://github.com/ustc-time-series/Time-R1) fills several gaps in the paper, but it does not match the paper everywhere. We follow the paper and use the code only where the paper is silent.

| Topic | What the code does | Our decision |
| --- | --- | --- |
| Test set | 10 windows per channel, so 70 forecasts for ETTh1 | Report this, plus a wider set of 50 windows per channel |
| Failed answers | Left out of the average error | Report the failure rate, and score failures with the seasonal-naive forecast |
| ETT split | 12 months train, 4 validation, 4 test | Same |
| Rewards | The current file scores only 0.9 × normalised MAE + 0.1 × normalised MSE | Build the paper’s six rewards |
| Trend and seasonality | Moving average of 25 steps | Same; the paper’s MSE curve turns each error into a reward |
| Peaks and dips | A point compared with 2 neighbours on each side | Same, matched within ±2 steps |
| Normalisation | Mean and spread of the true future window | Same |
| Reward weights | None given for the paper’s rewards | MSE 1.0, trend 0.5, seasonal 0.5; the others keep the paper’s built-in sizes |
| GRIP selection | K-means on rewards, keeping the answer nearest each centre | K-means, then a random pick per cluster, as in the paper |
| GRIP weights (Eq. 10) | Not found in the code | Write it from the equation, with λ = 0.1 |
| Training script | Runs plain GRPO with 8 candidates and KL 0.001 | Use the paper’s KL 0.04 for GRPO and GRIP |
| SFT data and checkpoints | Not included | Generate our own examples |

The test set matters most. On AQWan, a linear model scores 12,963 on the 10-window test and 158,514 across the full test period, and the paper reports 13,033 for Time-R1. The paper’s numbers therefore appear to come from the small test.

## What we reuse from the official code

We build our own small repo and copy in only the official parts that passed a check, with credit. The official repo sits beside ours as `time-r1-official` (commit `c17ed07`). It is for copying and comparing, and we never edit it.

| Phase | Official file | What we do with it |
| --- | --- | --- |
| 1 | `eval/dataset/` | Copy the ETTh1, ETTh2 and AQWan data |
| 1 | `eval/dataLoader.py` | Reuse the channel names and test dates, and check that our 70 test windows match it |
| 2 | `eval/prompt.py` | Start from its wording, then add the dataset description and the exact answer rows |
| 2 | `reward/reward.py` | Reuse its strict answer parser |
| 3 | `reward/reward.py` | Reuse format check, normalisation, 25-step trend split and peak finder |
| 5 | `recipe/grip/`, `recipe/dapo/` | Read as references for GRIP selection and DAPO's dynamic sampling; our versions run in TRL |
| 4, 6, 7 | None | No SFT data, GSPO code or reasoning tests found |

These parts did not pass, so we write our own:

- **Training loader** (`eval/dataLoader_training.py`): for the ETT datasets it pairs training histories with answers from the test months. Using it would leak test data into training. We cannot tell whether the paper's own runs used this file.
- **Test loader at look-back 60:** its target dates shift with the look-back, so 60 and 96 would not be compared on the same dates.
- **Evaluation parser** (`eval/utils.py`): it skips the first row, so it read 95 of 96 values in our answer format.
- **Length reward:** it gives nothing for a partly complete answer, while the paper gives partial credit.
- **Peak reward:** it needs exact positions and has a maximum of 0.2. The paper allows a tolerance and has a maximum of 0.4.
- **Trend and seasonal rewards:** it averages the two into one score, while the paper scores them separately.
- **MSE reward and total:** the paper's MSE curve and the six-part total are not in the file.

The code is marked Apache 2.0 in `setup.py`, though the repo has no licence file. Every copied file keeps a note of its source and our changes, and `CREDITS.md` lists them all.

## The four RL methods

All four start from the same SFT model and use the same prompts, rewards, 8 candidates and number of steps. Only the update rule changes.

| Method | What changes | Key settings | How we build it |
| --- | --- | --- | --- |
| GRPO | Scores each answer against its group | Clip 0.2, KL 0.04 | Built into the TRL library |
| GRIP | Picks a varied subset and gives better answers more weight | Clip 0.2, KL 0.04, 4 of 8 kept | Our own trainer on top of TRL |
| DAPO | Allows bigger increases for good tokens and averages over tokens | Clip 0.2 down and 0.28 up, no KL | Mostly in TRL; we add dynamic sampling |
| GSPO | Measures change over the whole answer, not per token | Clip 0.0003 down and 0.0004 up, no KL | A setting in TRL |

- DAPO’s dynamic sampling drops prompts where every answer is right or every answer is wrong. Our rewards are continuous, so we drop groups whose rewards are nearly equal.
- [TRL’s documentation](https://huggingface.co/docs/trl/main/paper_index) says GSPO only differs from GRPO when each batch is reused for several updates. All four methods will therefore make the same number of updates per batch, more than one.

## What we include and leave out

We do not repeat every experiment in the paper, because each training ablation is another long RL run. All three reasoning tests are in, along with the comparisons that matter most.

| Part of the paper | Included in the 21 days | Week 4, as GPU hours allow | Left out, and why |
| --- | --- | --- | --- |
| Baselines (14) | DLinear and PatchTST, trained by us; naive and seasonal naive added |  | The other 12: we quote the paper’s numbers beside ours, labelled as the paper’s |
| RL methods | GRPO, GRIP, DAPO, GSPO | GRIP’s selection and weighting tested separately | GRIP’s local sampling: the paper found cluster sampling better |
| Training ablations | Without RL (this is the SFT model) | Without SFT |  |
| Reward ablations (5) |  | Without MSE, structural, trend, seasonal, length; also without format |  |
| Prompt ablations (2) |  |  | Timestamps and dataset description: each needs new SFT and RL runs |
| Reasoning tests (3) | No-think, shuffled and corrupted, on ETTh1 |  | ETTm2 and Wind: we do not train on them |
| Model size and type | 1.5B Instruct | 3B | 7B does not fit our budget; the Base model needs its own SFT and RL runs |
| Reward metric comparison (Figure 5) |  |  | MAE, DTW and MAPE rewards: one RL run each |

Ablations run only on ETTh1 at 96 → 96. Week 4 probably cannot hold all of them, so they run in the priority order listed under Week 4.

## Before the phases (days 1–2)

Phase 1 starts only after both steps are done.

1. **Setup (day 1):** Git repo, VS Code, local folder, Python environment, Kaggle account and `PLAN.md`. The check is that Python can see the GPU.
2. **Full flow explanation (day 2):** the paper as one simple flow, showing which phase builds each part. The check is that you can retell it in your own words.

## Phases, day by day

### Phase 1: Data and baselines (days 3–5)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 3 | Loader, windows, time-ordered split | Data leakage | No training window touches test dates; our 70 test windows match the official loader |
| 4 | MSE and MAE (original and normalised), naive and seasonal naive | Why simple baselines matter | Seasonal naive gives MSE 10.98 on the 70-forecast test |
| 5 | DLinear and PatchTST at both look-backs | Fast thinking: history to future in one step | DLinear lands near the paper’s 7.70 |

### Phase 2: Prompt, parser and zero-shot test (days 6–7)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 6 | Prompt builder and answer parser | Numbers as text | Tests pass on broken, short and long answers |
| 7 | Zero-shot forecasts from the untrained model on Kaggle, with a speed and memory test | What the model can do before training | Error, failure rate, tokens per second and peak memory recorded |

### Phase 3: Rewards (days 8–9)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 8 | Format, length and MSE rewards | Turning an error into a bounded reward | A perfect answer gets the maximum |
| 9 | Trend, seasonal and peak rewards; the total | Why one number is not enough | A flat line scores below a good forecast |

### Phase 4: SFT warm-up (days 10–12)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 10 | Draft reasoning with the free 14B model on Kaggle, keeping the best of 3 | Synthetic reasoning data | 20 samples read by hand and timed before the full batch |
| 11 | Rewrite the reasoning to reach the true values | Reasoning written after seeing the answer | Every sample passes the parser |
| 12 | SFT training | Learning by imitation | At least 90% valid answers |

The 14B model is [9.94 GB in 4-bit](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-bnb-4bit/tree/main), so one copy fits on each 16 GB T4. Its [MIT licence](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) allows training other models on its answers. We cap this step at 10 of the week’s 30 quota hours. If the 20-sample test shows it will take longer, we use the 7B version or keep the best of 2.

### Phase 5: RL methods (days 13–16)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 13 | GRPO with a tiny run | Advantage, clipping, KL | Reward rises on 8 repeated prompts |
| 14 | GRIP selection and weights | Exploration against exploitation | Equal weights and no selection give exactly GRPO |
| 15 | DAPO and GSPO | Token-level against answer-level updates | Each loss matches a hand-worked example |
| 16 | Timed pilot of all four | What the budget allows | Hours per run known; number of steps locked |

### Phase 6: Main runs (days 17–19)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 17 | Four methods at 96 → 96 | Reading training curves | All runs finish or resume |
| 18 | Four methods at 60 → 96 | What a shorter history loses | Same target dates as 96 → 96 |
| 19 | Evaluate everything with 3 seeds, plus ETTh2 | Mean and spread | One table with error, failures and cost |

### Phase 7: Analysis and presentation (days 20–21)

| Day | Build | Idea to understand | Proof it works |
| --- | --- | --- | --- |
| 20 | No-think, shuffled and corrupted reasoning tests; final notebook and tables | Does the reasoning matter? | A table like the paper’s Table 5 |
| 21 | Streamlit results page and slides | The full story | You can explain each phase without notes |

### Week 4: Improvement (days 22–28)

In this order, as far as GPU hours allow:

1. Rerun anything that failed or looks weak.
2. Add training seeds for GRPO and the best method.
3. Test GRIP’s selection and weighting separately.
4. Remove SFT, then one reward at a time, including the format reward.
5. Train on AQWan with the best method.
6. Try the 3B model on Kaggle.

If the pilot on day 16 is too slow, we first cut steps, then run 60 → 96 with only GRPO and the best method. All four methods at 96 → 96 stay.

## How each phase works

1. I explain the phase: what happens, the methods, each new file and why it exists.
2. I give you the Claude Code prompt, and you run it locally.
3. Claude Code writes `results/phase_N.md` with test output, numbers and problems.
4. You send me that file. I check it against the “Proof it works” column and explain the results.
5. If it passes, Claude commits and pushes it, and the next phase starts. If not, I give you a small fix prompt.

## How results are displayed

Each phase has a notebook, and a small Streamlit page at the end is for the presentation. The page reads saved results: pick a test window and method, then see the forecast against the true values, the model’s reasoning and the comparison table. A React front end would take days and add nothing to the research, so it is left out.

## Project structure

```text
time-r1/
├── PLAN.md               locked decisions
├── CLAUDE.md             rules for Claude Code
├── CREDITS.md            what we reused, and from where
├── requirements.txt
├── check_setup.py        setup check
├── configs/              one settings file per run
├── data/                 raw CSVs and SFT examples (not in git)
├── src/
│   ├── data/             loading, windows, splits
│   ├── baselines/        naive, seasonal naive, DLinear, PatchTST
│   ├── prompting/        prompt builder, answer parser
│   ├── rewards/          one file per reward, plus the total
│   ├── sft/              example generation, SFT training
│   ├── rl/               GRPO, GRIP, DAPO, GSPO
│   └── evaluation/       metrics, reasoning tests
├── tests/                unit tests
├── notebooks/
│   ├── 01_data_and_baselines.ipynb
│   ├── 02_zero_shot.ipynb
│   ├── 03_rewards.ipynb
│   ├── 04_sft.ipynb
│   ├── 05_rl_methods.ipynb
│   ├── 06_main_results.ipynb
│   └── 07_final_analysis.ipynb
├── app/                  Streamlit results page
├── results/              phase reports, tables, figures
└── checkpoints/          trained adapters (not in git)
```

## What counts as a good result

Success is a correct, explained reproduction whose trends match the paper. Matching the 7B model’s 5.88 on ETTh1 is unlikely with a 1.5B model and short training.

| ETTh1, 96 → 96, 70 forecasts | MSE |
| --- | --- |
| Paper: Time-R1 7B | 5.88 |
| Our check: linear model | 7.19 |
| Paper: DLinear | 7.70 |
| Our check: seasonal naive | 10.98 |
| Our check: repeat last value | 26.00 |

- **Must have:** at least 95% valid answers after RL, SFT + RL better than SFT alone, and all four methods compared fairly.
- **Good:** beats seasonal naive.
- **Stretch:** beats the linear model.

If GRIP does not beat GRPO, we report that. The paper itself calls the gain slight.

Everything in this plan uses free tools and models.

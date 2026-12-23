# Rules for Claude Code

Read `PLAN.md` before any work. It is the agreed scope.

## Scope
- Work only on the phase named in the prompt. Do not start the next phase.
- Do not add features, datasets or methods that are not in `PLAN.md`.
- If the paper, `PLAN.md` and the prompt disagree, stop and ask.

## Code
- Python 3.12 on Windows. Do not use WSL2, vLLM or bitsandbytes on the laptop.
- The laptop has 4 GB of GPU memory and little free RAM. Use only the 0.5B model here, on short text. Anything with the 1.5B model runs on Kaggle.
- Keep functions small, with a short docstring that says what and why.
- Put settings in `configs/`, not inside the code. Set and record random seeds.
- Never let test dates into training data.
- Fix bugs with the smallest change that works. Do not rewrite working files.

## Official code
- The authors' repo is in `../time-r1-official`. Read and copy from it, but never edit it or import from it.
- Reuse only the parts listed under "What we reuse from the official code" in `PLAN.md`. Never use `eval/dataLoader_training.py`, because it mixes test answers into training.
- At the top of each copied or adapted file, write the source path, the commit `c17ed07`, "Apache 2.0" and what we changed. Keep any copyright notice, and add the file to `CREDITS.md`.

## Checks
- Write tests in `tests/` and run them with `python -m pytest`.
- Never invent, estimate or hard-code a result. If something did not run, say so.

## End of each phase
Write `results/phase_N.md` with:
1. What was built, listing each file and why it exists
2. The test output
3. The result tables and figures, with the command that made them
4. Each "Proof it works" item from `PLAN.md`, marked pass or fail
5. Problems, and anything that differs from the plan

## Git
Commit and push a phase only after its results have been reviewed and confirmed as fine. Until then, do not run `git commit` or `git push`. Never commit `.venv`, data, model files or passwords.

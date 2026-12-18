# Bayesian Black-Box Optimisation Capstone

Imperial College London / Emeritus, Professional Certificate in Machine Learning and AI, Stage 2 capstone.

The challenge: find the maximum of eight unknown functions (2D to 8D) with one query per function per week. Each week I reviewed the data, chose one input per function, submitted it to the portal, got the output back, and reflected on what it taught me. The brief rewards a sound, data-driven process and honest reflection more than hitting the true maximum.

**Status: complete.** All 13 rounds are done; the last results came back on 14 December 2026. The final answers are below, and the full reasoning is in the [weekly reflections](REFLECTIONS.md) and their [Conclusions](REFLECTIONS.md#conclusions).

## In plain terms

Imagine tuning eight recipes you can't see inside, where each tasting takes a week and you get 13 tastings per recipe. I used a statistical model to guess where the best settings might be and how sure it was. Each week I chose between trying somewhere new and fine-tuning what already worked. The biggest wins: one function's score rose from 1,089 to 8,662, another went from -4.0 to +0.23, and a third nearly doubled. One function (F1) gave almost no signal and was never cracked. The main lesson is that the model was most useful near points it had already seen and least reliable far from them. Testing places it had never seen paid off.

## Final results (13 rounds)

Each function's answer is its best measured value: the highest output the portal returned, at the input that produced it.

| Function | Dim | Starter best | Answer: best measured (week) | Input | Model's best estimate | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| F1 | 2 | 0.0 | ~1e-11 (W9) | 0.642499-0.747846 | ~0 | Flat at 0 almost everywhere; positive peak not found. Corner and edge probes returned ~0; the W13 interior probe returned -0.0066, the first clear signal |
| F2 | 2 | 0.611 | 0.670 (W8) | 0.695040-0.011192 | 0.592 | Noisy: repeats at the same input vary by about ±0.04 (W13 near it: 0.621) |
| F3 | 3 | -0.0348 | -0.0266 (W11) | 0.999999-0.588251-0.865000 | -0.0341 | Mildly noisy; only x3 clearly matters |
| F4 | 4 | -4.026 | 0.233 (W7) | 0.413228-0.419252-0.384659-0.444954 | 0.137 | Sharp peak; W13 about 0.01 away returned 0.226 |
| F5 | 4 | 1088.9 | 8662.405 (W12, W13) | 0.999999-0.999999-0.999999-0.999999 | 8662.4 | The all-ones corner doubled the 4,440 plateau; W13 repeated it to every digit |
| F6 | 5 | -0.714 | -0.251 (W9) | 0.518309-0.370000-0.630000-0.670000-0.022000 | -0.316 | Noisy (sd ~0.08) |
| F7 | 6 | 1.365 | 2.639 (W13) | 0.000000-0.151269-0.589526-0.286148-0.342580-0.710278 | 2.639 | Improved until the last round; x1 = 0 best since W4 |
| F8 | 8 | 9.598 | 9.965 (W12) | 0.082498-0.185000-0.132322-0.132009-0.999999-0.525000-0.202471-0.250000 | 9.965 | Small steady gains; x5 at the upper bound |

"Model's best estimate" is the highest GP posterior mean among the observed points. Where it is well below the best measurement (F2, F6), the function is noisy and that measurement was partly luck. See the [notebook](notebooks/bbo_capstone.ipynb), section 7.

![Progress by week](figures/progress.png)

## Approach

**The goal.** Each function is a black box: I can't see its formula, only the output it gives for an input I choose, and each query costs a week. The aim was to find inputs that give the highest output for every function, using 13 queries each plus the 10 to 40 starter points supplied.

**How the process fits together.** Each week ran the same loop:

1. **Look at the data.** All starter points and every earlier result, in the [analysis notebook](notebooks/bbo_capstone.ipynb).
2. **Fit a surrogate.** A Gaussian process (GP) per function predicts the output anywhere, with an uncertainty. It uses an ARD Matérn 5/2 kernel (a separate length scale per input), a fitted noise term and standardised outputs, with hyperparameters set by maximising the marginal likelihood (`src/bbo/surrogate.py`).
3. **Choose a query.** An acquisition rule scores candidate inputs: UCB, EI (against the noise-aware incumbent, with `xi` scaled to each function's output spread), the posterior-mean maximum, pure uncertainty, or a model-free space-filling probe (`src/bbo/acquisition.py`). The search covers 4,096 scrambled Sobol candidates in the allowed box and refines the best 10 with L-BFGS-B. The box can be narrowed to a trust region around the incumbent, or have inputs held fixed (`src/bbo/suggest.py`).
4. **Review by hand.** Each function's acquisition, trust region and fixed inputs are set in [`src/bbo/config.yaml`](src/bbo/config.yaml), each with a written reason. In Weeks 1 to 11 many queries were also chosen or adjusted by hand; the [reflections](REFLECTIONS.md) say which.
5. **Submit and record.** From Week 12, the model's forecast for each query was logged before submission, then compared with the result when it came back.

## How the strategy evolved

| Rounds | What I did | What changed it |
| --- | --- | --- |
| W1 | Resubmitted each function's best starter point | Meant as a safe baseline. It became a free repeat measurement, showing that F2, F3 and F6 are noisy and the rest are not |
| W2–W6 | Boundary and corner probes, then a mix of exploration and local moves around GP suggestions | Corner probes mostly failed (F2, F3, F6, F7), but pushing F5 toward its upper bounds nearly tripled it, and W4 brought big gains on F4, F5 and F7. Several early beliefs about F3, F6 and F8 were later overturned |
| W7–W11 | Local refinement: smaller trust regions, UCB β lowered from 2.5 toward 0.5, then EI; some inputs held at bounds | Gains had moved from big jumps to small steps, and F6, F7 and F8 kept climbing |
| W12–W13 | A reproducible pipeline with a written reason and a logged forecast for every query. Deliberate probes on F1 and F5, exploitation elsewhere | Reviewing the repo showed that earlier forecasts could not be checked. F5's corner probe then doubled its best |

The heuristics that guided the final rounds:

- **Measure the noise before trusting any single reading.** Repeat a point when the answer depends on it.
- **Trust the GP only near the data.** Its uncertainty reflects distance from points it has seen, not what lies beyond them.
- **Hold an input at a bound only when the data keeps rewarding it** (F7 x1 = 0, F8 x5 = 1), and drop a belief once a result contradicts it.
- **Write the forecast down before seeing the result**, so the model's accuracy is measured rather than remembered.
- **Report what was measured.** Final answers are the highest outputs actually returned.

## Patterns and insights

- **Noisy versus deterministic.** F2, F3 and F6 return different values at the same input; F1, F4, F5, F7 and F8 repeat to four or more decimals. F5's Week 13 repeat matched Week 12 to every digit. This split shaped every later choice. On the noisy functions a single high reading may be luck. On the deterministic ones a repeat teaches nothing new.
- **Optima on the boundary.** F5's best is the all-ones corner, F7's has x1 = 0, and F8's has x5 at its upper bound. Committing to those edges was worth more than many small interior steps.
- **Which inputs matter.** The GP's length scales (notebook, section 5) show F3 depends almost only on x3, F2 mainly on x1, and F7 hardly at all on x3, while x4 to x6 move it most. F8 is smooth in every input, which is why small steady steps kept working there.
- **Shapes the model struggles with.** F4 has a very sharp peak: 0.01 away from its best point per input, the output fell from 0.233 to -0.109. F1 is flat at zero almost everywhere, and its only clear signal (-0.0066) came from the interior in the last round.
- **What this taught me about the search.** With 13 queries, finding the right region mattered more than refining inside it. The largest gain of the project came from a corner the model was sure was no better.

## Exploration and exploitation

Each query is classed by its distance to the nearest point already seen (full table in [REFLECTIONS.md](REFLECTIONS.md#what-each-query-was-doing)):

| Rounds | Repeat | Exploit | Local | Explore |
| --- | --- | --- | --- | --- |
| W1 | 8 | 0 | 0 | 0 |
| W2–W6 | 2 | 8 | 14 | 16 |
| W7–W11 | 0 | 25 | 15 | 0 |
| W12–W13 | 2 | 6 | 5 | 3 |

Early rounds explored. From Week 7 almost every query was local, because F6, F7 and F8 were still improving and the budget was running out. In the last two rounds I put a deliberate exploration probe back into the mix wherever exploitation had nothing left to climb.

**Two decisions.**

- **The F5 corner probe (worked).** F5 had returned 4,440 at two different corners, and I had called it a plateau since Week 5. In Week 12 I probed the all-ones corner, where the model was least certain along x2, 0.79 from the nearest point. The model forecast 4,444 ± 6; the result was 8,662. Repeating it in Week 13 confirmed it exactly.
- **Following F6's fitted trend (did not work).** The GP pointed toward higher x3 for F6. The Week 12 query there scored -0.426, 2.3 sd below forecast and far below the best of -0.251. For Week 13 I stayed within 0.015 of the two best observations instead, and got -0.285.

**Handling uncertainty.** Of the 16 forecasts logged before submission (Weeks 12 and 13), 10 landed within 1 sd and 12 within 2 sd. A well-calibrated model would give about 11 and 15, so it was about right near the data and overconfident in the tails. When a result missed, I changed the plan rather than the story: I dropped F5's plateau, stopped following F6's trend, and changed the final-answer rule to report the best measured value.

## Next steps and the wider picture

With more rounds or a fresh start, I would:

1. Start every function with a space-filling design, corners and interior included, before any local search.
2. Follow up F1's interior signal with a small grid around (0.42, 0.46). It is the only part of F1 that has shown any structure.
3. Try a GP that can change smoothness across the space (input warping or a non-stationary kernel) for F4's sharp peak and F1's flat plateau.
4. Keep a fixed share of each round, say one query in four, for points the model cannot judge. Treat its sd far from data as a lower bound.
5. Fix the rule for reporting final answers before the last results arrive.

**Where this fits in ML.** The same loop of an expensive evaluation, a probabilistic surrogate and an acquisition rule is the idea behind hyperparameter tuning tools such as Ax, Vizier and Optuna's GP sampler. Drug and materials screening and costly A/B tests use it too, wherever each trial costs real time or money. The lessons carry over directly: measure noise, log predictions before outcomes, and don't let a confident model talk you out of exploring.

**For a non-technical audience.** I would lead with the outcome, not the method. Five of eight functions improved clearly, the best of them eightfold, and one was never solved. Then I would give one picture (the progress chart above) and one story: the model said "no point looking there", we looked anyway, and the score doubled. The point is that a model is a guide to where to look next, not a replacement for checking.

## Diagnostics

The notebook's diagnostics guided each choice:

- **Noise.** Week 1 resubmitted each function's best starter point. F2, F3 and F6 returned different values at the same input, while the others matched to 4+ decimals.
- **Model trust.** In a retrospective check (today's model refitted on only the data available before each week), all 16 Week 10 and 11 results landed within 2 predicted standard deviations, and 11 of 16 within 1. These are not the forecasts made at the time. The real forecasts logged in Weeks 12 and 13 did worse: 10 of 16 within 1 sd and 12 within 2. The worst misses were F5's corner in Week 12 (over 700 sd, the model was extrapolating 0.79 from the nearest point), F1's interior in Week 13 (6.2 sd), F8 in Week 13 (2.4 sd) and F6 in Week 12 (2.3 sd). Leave-one-out error ranges from 3% of the output spread (F8) to 89% (F1).
- **Input relevance.** ARD length scales show, for example, that F3 depends almost only on x3, and F7 hardly on x3.

## Repository layout

```
data/starter/function_N.csv   initial points supplied with the challenge
data/submissions_log.csv      every weekly query and its returned output (source of truth)
data/predictions_log.csv      model forecast (mu, sd) and reason for each query, Weeks 12 and 13
src/bbo/                      data loading, GP surrogate, acquisition, query search, config.yaml
scripts/suggest_next.py       how each week's eight portal strings were produced; --log records the forecasts
scripts/record_results.py     checks a week's portal results, compares them with the forecasts, appends them
scripts/check_predictions.py  confirms the latest logged week is reproduced by the current code and config
notebooks/bbo_capstone.ipynb  analysis: progress, noise, model trust, input relevance, final-round queries, final answers
tests/                        tests (pytest)
archive/                      pre-pipeline tracking spreadsheet, kept for the record only
pyproject.toml                package and version ranges; requirements-lock.txt has the exact tested versions
Makefile, .github/workflows/  one-command tasks; CI runs tests, the notebook and the reproducibility check
REFLECTIONS.md                week-by-week reasoning and Conclusions
MODEL_CARD.md, DATASHEET.md   model and dataset documentation
```

## Reproducing the results

Python 3.11 to 3.13 (CI tests 3.12 and 3.13).

```bash
make setup-lock                       # exact tested versions (or `make setup` for the version ranges)
make test                             # 35 tests, a few seconds
make notebook                         # re-run the analysis notebook in place (also redraws the progress chart)
python scripts/check_predictions.py   # confirm the Week 13 queries are reproduced from the data up to Week 12
```

Without `make`: `pip install -r requirements-lock.txt && pip install -e . --no-deps`, then `python -m pytest -q`. The package must be installed editable (`-e`), because it reads `data/` from the repository.

The search is seeded, so the same data and config give the same queries on the same machine. On another machine, linear-algebra differences can move a query by up to a few 1e-4. CI checks that the latest logged week is reproduced within 0.005 per input.

**How each round was run.** The portal results went into a CSV (`function,input,output`) and `python scripts/record_results.py --week N --file results.csv --write` checked and appended them. `src/bbo/config.yaml` was updated with a reason if the strategy changed. Then `make log WEEK=N+1` printed and logged the next week's queries, which were submitted and reflected on.

## Limitations

- With 23 to 53 points in 2 to 8 dimensions, the GP is a rough guide, not a map. Large regions remain unexplored, especially in F7 and F8.
- F1 is almost flat, so the GP has nothing to climb. Its peak may sit in an unsampled region near the Week 13 interior signal.
- The surrogate assumes the same noise level and smoothness everywhere. F4's sharp peak is smoothed over, so its noise estimate is partly misfit.
- The model's sd was too small at the finest scales (F8, Week 13: 2.4 sd low with a forecast sd of 0.003) and meaningless far from data (F5, Week 12).
- Forecasts were not logged reproducibly before Week 12, so model accuracy for Weeks 1 to 11 can only be checked after the fact.
- The rule for the final answers (best measured value) was settled after the Week 13 results, not before.

## License

MIT. See [LICENSE](LICENSE).

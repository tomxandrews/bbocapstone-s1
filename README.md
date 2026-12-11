# Bayesian Black-Box Optimisation Capstone

Imperial College London / Emeritus, Professional Certificate in Machine Learning and AI, Stage 2 capstone.

The challenge: find the maximum of eight unknown functions (2D to 8D) with one query per function per week. Each week I review the data, choose one input per function, submit it to the portal, get the output back, and reflect on what it taught me. The brief rewards a sound, data-driven process and honest reflection more than hitting the true maximum.

## Results after 12 of 13 rounds

| Function | Dim | Starter best | Best so far (week) | Model's best estimate | Notes |
| --- | --- | --- | --- | --- | --- |
| F1 | 2 | 0.0 | ~1e-11 (W9) | ~0 | Flat at 0 almost everywhere; positive peak not found. Three corner or edge probes (W2, W5, W12) returned 1e-124 to 1e-248 |
| F2 | 2 | 0.611 | 0.670 (W8) | 0.588 | Noisy: repeats at the same input vary by about ±0.04 |
| F3 | 3 | -0.0348 | -0.0266 (W11) | -0.0342 | Mildly noisy; only x3 clearly matters. Posterior mean ties between x3 ≈ 0.40 and x3 ≈ 0.865; the answer is x3 ≈ 0.865, which has far more support (notebook §7) |
| F4 | 4 | -4.026 | 0.233 (W7) | 0.109 | Sharp peak near (0.41, 0.42, 0.39, 0.45) |
| F5 | 4 | 1088.9 | 8662.4 (W12) | 8662.4 | The W12 probe at the all-ones corner doubled the 4,440 plateau; every input is now at its upper bound |
| F6 | 5 | -0.714 | -0.251 (W9) | -0.326 | Noisy (sd ~0.08); W12 fell to -0.426, 2.3 sd below forecast |
| F7 | 6 | 1.365 | 2.623 (W12) | 2.623 | Still improving; x1 = 0 best since W4 |
| F8 | 8 | 9.598 | 9.965 (W12) | 9.965 | Small steady gains; x5 at the upper bound |

"Model's best estimate" is the highest GP posterior mean among the observed points. Where it is well below the best observation, the function is noisy and that observation was partly luck. See the [notebook](notebooks/bbo_capstone.ipynb), section 7.

![Progress by week](figures/progress.png)

## Approach

1. **Surrogate.** A Gaussian process for each function: ARD Matérn 5/2 kernel (a separate length scale per input), a fitted noise term, standardised outputs, and hyperparameters set by maximising the marginal likelihood (`src/bbo/surrogate.py`).
2. **Acquisition.** UCB, EI (against the noise-aware incumbent, with `xi` scaled to each function's output spread), the posterior-mean maximum, pure-uncertainty search, or a model-free space-filling probe (`src/bbo/acquisition.py`).
3. **Search.** 4,096 scrambled Sobol candidates in the allowed box, with the best 10 refined by L-BFGS-B. The box can be narrowed to a trust region around the incumbent, or have inputs held fixed (`src/bbo/suggest.py`).
4. **Human in the loop.** Each function's acquisition, trust region and fixed inputs are set by hand in [`src/bbo/config.yaml`](src/bbo/config.yaml), each with a written reason, after looking at the notebook's diagnostics. In Weeks 1 to 11 many queries were also chosen or adjusted by hand. The [reflections](REFLECTIONS.md) say which.

Diagnostics that guide those choices are in the notebook:

- **Noise.** Week 1 resubmitted each function's best starter point. F2, F3 and F6 returned different values at the same input, while the others matched to 4+ decimals.
- **Model trust.** In a retrospective check (today's model refitted on only the data available before each week), all 16 Week 10 and 11 results landed within 2 predicted standard deviations, and 11 of 16 within 1. These are not the forecasts made at the time. The real Week 12 forecasts, logged before submission, did worse: 5 of 8 within 1 sd and 6 of 8 within 2. F6 came in 2.3 sd low, and F5's corner probe returned 8,662 against a forecast of 4,444 ± 6, a miss of over 700 sd: the nearest observed point was 0.79 away, so the model was extrapolating. Leave-one-out error ranges from 4% of the output spread (F8) to 65% (F2).
- **Input relevance.** ARD length scales show, for example, that F3 depends almost only on x3, and F7 hardly on x3.

## Repository layout

```
data/starter/function_N.csv   initial points supplied with the challenge
data/submissions_log.csv      every weekly query and its returned output (source of truth)
data/predictions_log.csv      model forecast (mu, sd) and reason for each query, from Week 12
src/bbo/                      data loading, GP surrogate, acquisition, query search, config.yaml
scripts/suggest_next.py       prints next week's eight portal strings; --log records the forecasts
scripts/record_results.py     checks a week's portal results, compares them with the forecasts, appends them
scripts/check_predictions.py  confirms the latest logged week is reproduced by the current code and config
notebooks/bbo_capstone.ipynb  analysis: progress, noise, model trust, input relevance, next queries
tests/                        tests (pytest)
archive/                      pre-pipeline tracking spreadsheet, kept for the record only
pyproject.toml                package and version ranges; requirements-lock.txt has the exact tested versions
Makefile, .github/workflows/  one-command tasks; CI runs tests, the notebook and the reproducibility check
REFLECTIONS.md                week-by-week reasoning
MODEL_CARD.md, DATASHEET.md   model and dataset documentation
```

## Running it

Python 3.11 to 3.13 (CI tests 3.12 and 3.13).

```bash
make setup-lock          # exact tested versions (or `make setup` for the version ranges)
make test                # 35 tests, a few seconds
make suggest WEEK=13     # next week's queries
make notebook            # re-run the analysis notebook in place
```

Without `make`: `pip install -r requirements-lock.txt && pip install -e . --no-deps`, then `python -m pytest -q` and `python scripts/suggest_next.py --week 13`. The package must be installed editable (`-e`), because it reads `data/` from the repository.

Each week:

1. Put the portal results in a CSV (`function,input,output`, one row per function) and run `python scripts/record_results.py --week N --file results.csv`. It checks the week, the inputs and the outputs, and prints each result against its logged forecast. Add `--write` to append them to the log.
2. Update `src/bbo/config.yaml` if the strategy changes, with a reason. Unknown keys or bad values are an error, so a typo can't be silently ignored.
3. Run `make log WEEK=N+1` to print and log next week's queries, then submit them and add a reflection.

The search is seeded, so the same data and config give the same queries on the same machine. On another machine, linear-algebra differences can move a query by up to a few 1e-4. CI checks that the latest logged week is reproduced within 0.005 per input.

## Limitations

- With 21 to 51 points in 2 to 8 dimensions, the GP is a rough guide, not a map. Large regions remain unexplored, especially in F7 and F8.
- F1 is almost flat, so the GP has nothing to climb. The source may sit in an unsampled region.
- The surrogate assumes the same noise level everywhere, and F4's sharp peak is smoothed over, so its noise estimate is partly misfit.
- Forecasts were not logged reproducibly before Week 12, so model accuracy for Weeks 1 to 11 can only be checked after the fact.

## License

MIT. See [LICENSE](LICENSE).

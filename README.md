# Bayesian Black-Box Optimisation Capstone

Imperial College London / Emeritus, Professional Certificate in Machine Learning and AI, Stage 2 capstone.

The challenge: find the maximum of eight unknown functions (2D to 8D) with one query per function per week. Each week I review the data, choose one input per function, submit it to the portal, get the output back, and reflect on what it taught me. The brief rewards a sound, data-driven process and honest reflection more than hitting the true maximum.

## Results after 11 of 13 rounds

| Function | Dim | Starter best | Best so far (week) | Model's best estimate | Notes |
| --- | --- | --- | --- | --- | --- |
| F1 | 2 | 0.0 | ~1e-11 (W9) | ~0 | Flat at 0 almost everywhere; positive peak not found yet |
| F2 | 2 | 0.611 | 0.670 (W8) | 0.594 | Noisy: repeats at the same input vary by about ±0.04 |
| F3 | 3 | -0.0348 | -0.0266 (W11) | -0.0344 | Mildly noisy; only x3 clearly matters |
| F4 | 4 | -4.026 | 0.233 (W7) | 0.117 | Sharp peak near (0.41, 0.42, 0.39, 0.45) |
| F5 | 4 | 1088.9 | 4440.5 (W11) | 4440.6 | Appears saturated at the upper corner |
| F6 | 5 | -0.714 | -0.251 (W9) | -0.308 | Noisy; steady climb from W4 |
| F7 | 6 | 1.365 | 2.610 (W11) | 2.610 | Still improving; x1 = 0 best since W4 |
| F8 | 8 | 9.598 | 9.954 (W11) | 9.954 | Small steady gains; x5 at the upper bound |

"Model's best estimate" is the highest GP posterior mean among the observed points. Where it is well below the best observation, the function is noisy and that observation was partly luck. See the [notebook](notebooks/bbo_capstone.ipynb), section 7.

![Progress by week](figures/progress.png)

## Approach

1. **Surrogate.** A Gaussian process for each function: ARD Matérn 5/2 kernel (a separate length scale per input), a fitted noise term, standardised outputs, and hyperparameters set by maximising the marginal likelihood (`src/bbo/surrogate.py`).
2. **Acquisition.** UCB, EI (against the noise-aware incumbent, with `xi` scaled to each function's output spread), the posterior-mean maximum, pure-uncertainty search, or a model-free space-filling probe (`src/bbo/acquisition.py`).
3. **Search.** 4,096 scrambled Sobol candidates in the allowed box, with the best 10 refined by L-BFGS-B. The box can be narrowed to a trust region around the incumbent, or have inputs held fixed (`src/bbo/suggest.py`).
4. **Human in the loop.** Each function's acquisition, trust region and fixed inputs are set by hand in [`src/bbo/config.yaml`](src/bbo/config.yaml), each with a written reason, after looking at the notebook's diagnostics. In Weeks 1 to 11 many queries were also chosen or adjusted by hand. The [reflections](REFLECTIONS.md) say which.

Diagnostics that guide those choices are in the notebook:

- **Noise.** Week 1 resubmitted each function's best starter point. F2, F3 and F6 returned different values at the same input, while the others matched to 4+ decimals.
- **Model trust.** All 16 forecasts for Weeks 10 and 11 landed within 2 predicted standard deviations of the actual result. Leave-one-out error ranges from 4% of the output spread (F8) to 65% (F2).
- **Input relevance.** ARD length scales show, for example, that F3 depends almost only on x3, and F7 hardly on x3.

## Repository layout

```
data/starter/function_N.csv   initial points supplied with the challenge
data/submissions_log.csv      every weekly query and its returned output (source of truth)
data/predictions_log.csv      model forecast (mu, sd) and reason for each query, from Week 12
src/bbo/                      data loading, GP surrogate, acquisition, query search, config.yaml
scripts/suggest_next.py       prints next week's eight portal strings
notebooks/bbo_capstone.ipynb  analysis: progress, noise, model trust, input relevance, next queries
tests/                        smoke tests (pytest)
REFLECTIONS.md                week-by-week reasoning
MODEL_CARD.md, DATASHEET.md   model and dataset documentation
```

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 15 tests, a few seconds
python scripts/suggest_next.py --week 12              # next queries; add --log to record forecasts
jupyter notebook notebooks/bbo_capstone.ipynb
```

Each week: append the portal results to `data/submissions_log.csv`, update `config.yaml` if the strategy changes, run `suggest_next.py --week N --log`, submit, and add a reflection. The search is seeded, so the same data and config give the same queries.

## Limitations

- With 21 to 51 points in 2 to 8 dimensions, the GP is a rough guide, not a map. Large regions remain unexplored, especially in F7 and F8.
- F1 is almost flat, so the GP has nothing to climb. The source may sit in an unsampled region.
- The surrogate assumes the same noise level everywhere, and F4's sharp peak is smoothed over, so its noise estimate is partly misfit.
- Forecasts were not logged for Weeks 4 to 9, so model accuracy for that period can only be checked after the fact.

## License

MIT. See [LICENSE](LICENSE).

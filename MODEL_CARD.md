# Model card: GP-guided query selection for the BBO capstone

Format follows Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Overview

The model proposes one query per function per week for eight black-box maximisation problems. It does not run on its own: a person sets each function's strategy in `src/bbo/config.yaml`, reviews the suggestion, and submits it.

| Component | Choice |
| --- | --- |
| Surrogate | scikit-learn `GaussianProcessRegressor`; kernel = Constant × Matérn(ν = 2.5, one length scale per input) + White noise; outputs standardised |
| Hyperparameters | Maximum marginal likelihood, 10 random restarts; length scales bounded to [0.01, 100], noise variance to [1e-8, 1] (standardised units). The noise can be capped per function (`max_noise`); no function uses this yet (see F4 below) |
| Acquisition | UCB (μ + βσ), EI against the best posterior mean among observed points with ξ = fraction × sd(y), posterior-mean maximum, maximum σ, or maximin distance (model-free) |
| Search | 4,096 scrambled Sobol points in the allowed box, top 10 refined with L-BFGS-B; optional trust region and fixed inputs |
| Output | Portal string (6 decimals, clipped to [0, 0.999999]), plus forecast μ and σ logged to `data/predictions_log.csv` |

## Intended use

- Choosing the next query in this capstone, and showing the reasoning behind it.
- As a pattern for other small-budget problems (tens of evaluations, up to about 10 inputs) where each evaluation is expensive: hyperparameter tuning, lab experiments, process settings.

Not suitable for large datasets (GP cost grows as N³), for hard safety constraints (none are modelled), or for running unattended.

## How the strategy changed over the rounds

| Rounds | What I did | Why it changed |
| --- | --- | --- |
| W1 | Resubmitted every function's best starter point | Intended as a safe baseline. It turned out to be a free repeat measurement that showed F2, F3 and F6 are noisy |
| W2 | Boundary and corner probes on most functions | Tested whether optima sit on the edges. Found F5's rise toward the upper corner; F7 and F8 corners were poor |
| W3–W6 | Mix of exploration and local moves, many adjusted by hand from GP suggestions and plots | Big gains on F4 (into positive values, W4), F5 (4440, W4) and F7 (2.17, W4). Early beliefs about F3, F6 and F8 were overturned (see REFLECTIONS.md) |
| W7–W11 | Mostly local search around each incumbent, with some inputs held at bounds | Steady gains on F6, F7 and F8. F4 showed a sharp peak (W11 fell to -0.11, about 0.01 from the W7 best) |
| W12 | This pipeline: per-function config with written reasons and logged forecasts. F1 and F5 spent on deliberate probes | F5's corner probe doubled its best (4,440 to 8,662); new bests on F7 and F8; F6 fell 2.3 sd below forecast |
| W13 | Final round: exploitation everywhere except F1, which tried the largest untested interior gap; F3, F5 and F6 re-measured their expected answers | F7 new best (2.639); F5's corner repeated to every digit; F1's interior returned -0.0066, its first clear signal; F8 came in 2.4σ below forecast |

## Evaluation

Measured in `notebooks/bbo_capstone.ipynb` on all data up to Week 13 (noise and LOO columns); the forecast column refits on the data before Weeks 10 and 11.

| Function | n | GP noise sd | LOO RMSE / sd(y) | Week 10–11 retrospective forecast errors (in predicted sds) |
| --- | --- | --- | --- | --- |
| F1 | 23 | 1.8e-7 | 0.89 | 0.00, -0.01 |
| F2 | 23 | 0.039 | 0.64 | 0.71, -0.96 |
| F3 | 28 | 0.0079 | 0.61 | 0.94, 0.98 |
| F4 | 43 | 0.15 | 0.08 | 0.18, -1.46 |
| F5 | 33 | 0.25 | 0.25 | -0.41, -0.51 |
| F6 | 33 | 0.076 | 0.25 | -1.12, 1.21 |
| F7 | 43 | 9.2e-5 | 0.18 | -0.95, -1.02 |
| F8 | 53 | 1.2e-4 | 0.03 | -0.41, -1.23 |

The forecast columns are retrospective: today's model refitted on only the data available before each week, not the forecast made at the time. All 16 landed within 2σ and 11 within 1σ, so near the incumbents the uncertainty estimates look reasonably calibrated. Leave-one-out error is much worse globally (89% of the output spread for F1, whose one real signal came in the last round, and 64% for F2), which is expected with this little data. The model is a local guide, not a global map.

**Real forecasts (Weeks 12 and 13).** Forecasts logged before submission: 16 in total, 10 within 1σ and 12 within 2σ. A well-calibrated model would give about 11 and 15, so it was about right in the middle and overconfident in the tails. In Week 12, F6 came in 2.3σ low, and F5's corner probe returned 8,662 against 4,444 ± 6, a miss of over 700σ: the nearest observed point was 0.79 away, and the model's confident "plateau" was an artefact of where it had been sampled. In Week 13, F8 came in 2.4σ low (forecast sd 0.003) and F1 6.2σ low. Calibrated near the data, then, but too sure of itself at the smallest scales and not to be trusted where it has never been.

**Kernel choice.** Leave-one-out error for Matérn 5/2, Matérn 3/2 and RBF on all data up to Week 13 (notebook, section 5): Matérn 5/2 is the best or within 0.02 of the best on six of eight functions. RBF is better on F3 (0.45 against 0.61) and Matérn 3/2 on F7 (0.16 against 0.18). I kept one kernel for all eight rather than tune per function.

Results against each function's starter best are in the README.

## Assumptions and limitations

- **Smoothness and stationarity.** One set of length scales covers the whole space. F1 (flat with a narrow feature) and F4 (sharp peak) break this; for F4 the fitted "noise" of 0.15 is mostly misfit, because repeat measurements show F4 is deterministic. Capping F4's noise near zero was tested and rejected: global leave-one-out RMSE rose from 0.80 to 4.45 for a small gain near the peak (0.140 to 0.118).
- **Equal noise everywhere.** One noise level per function.
- **Sparse data.** 51 points in 8D leaves most of the space unsampled. Length scales hitting the 100 bound mean "no visible effect in the sampled range", not "irrelevant".
- **Human choices.** Trust regions and fixed inputs are judgement calls. Each is written down in `config.yaml`, and for Weeks 1–11 in REFLECTIONS.md.
- **Missing forecasts.** No reproducible forecasts were logged before Week 12. A spreadsheet from that period (`archive/`) has a predicted-mean column, but its values cannot be reproduced and are not used.

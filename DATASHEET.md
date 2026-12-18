# Datasheet: BBO capstone dataset

Format follows Gebru et al. (2021), *Datasheets for Datasets*.

## Motivation

The data records a sequential optimisation of eight black-box functions under a budget of one evaluation per function per week. It exists to support the capstone's query choices and reflections, and to let anyone re-run the analysis.

## Composition

| Function | Inputs | Starter points | Weekly queries (W1–W13) | Total | Output range observed |
| --- | --- | --- | --- | --- | --- |
| F1 | 2 | 10 | 13 | 23 | -0.0066 to ~1e-11 |
| F2 | 2 | 10 | 13 | 23 | -0.066 to 0.670 |
| F3 | 3 | 15 | 13 | 28 | -0.399 to -0.027 |
| F4 | 4 | 30 | 13 | 43 | -32.6 to 0.233 |
| F5 | 4 | 20 | 13 | 33 | 0.11 to 8662.4 |
| F6 | 5 | 20 | 13 | 33 | -2.57 to -0.251 |
| F7 | 6 | 30 | 13 | 43 | 0.001 to 2.639 |
| F8 | 8 | 40 | 13 | 53 | 5.59 to 9.965 |
| **Total** | | **175** | **104** | **279** | |

Files:

- `data/starter/function_N.csv`: columns `x1 … xd, y`, as supplied by the course.
- `data/submissions_log.csv`: `week, processed_at_utc, function, input_values, output_value`, one row per weekly query, as returned by the portal.
- `data/predictions_log.csv` (from Week 12): the query, acquisition, forecast μ and σ, and the reason for each.

Inputs are in [0, 1) per dimension (the portal accepts six decimals up to 0.999999). In Week 2 some queries were submitted as exactly 1.000000; they are kept as returned. Outputs are raw portal values, with no transformation; all functions are maximisation tasks as set by the course.

Known properties:

- **Noise.** Week 1 repeated each function's best starter point. F2 (difference 0.10), F3 (0.013) and F6 (0.050) are noisy; the rest matched to within 0.0015.
- **Sampling bias.** Later queries cluster around each function's best region by design. Large regions are unsampled, especially in the higher-dimensional functions.
- **Missing values.** None. Reproducible forecasts start in Week 12. `archive/capstone_bbo_master_tracker.xlsx` is a pre-pipeline spreadsheet kept for the record; its outputs duplicate the submissions log and its predicted means are not used.

## Collection

The starter points came with the challenge. Each weekly point was chosen from the data available at the time (GP suggestions plus judgement; see MODEL_CARD.md and REFLECTIONS.md), submitted through the course portal, and recorded with the processing timestamp (for Weeks 12 and 13, the time the results were received; the portal message gave no processing time). Collection ran from 4 October 2026 (Week 1) to 14 December 2026 (Week 13), the final round. The dataset is complete.

## Uses

Suitable for re-running this project's analysis, for teaching small-budget Bayesian optimisation, and for comparing acquisition strategies on the same history. It is not a benchmark of the underlying functions: the samples are heavily biased toward the regions I chose to exploit.

## Distribution and maintenance

Published in this repository under the MIT License. Each week's results were appended to `data/submissions_log.csv`, with the change in the commit history. The challenge has ended, so no more rows will be added.

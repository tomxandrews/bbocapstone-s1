# Weekly reflections

For the summary of what worked, what didn't and what I would change, skip to the [Conclusions](#conclusions).

One entry per round, condensed from the reflections I submitted each week, plus a **Looking back** note wherever later data showed an original claim was wrong. Exact queries and outputs are in [`data/submissions_log.csv`](data/submissions_log.csv). From Week 12, each query's forecast and reason are in [`data/predictions_log.csv`](data/predictions_log.csv).

## What each query was doing

Each query is classified by its distance to the nearest point already observed: **Repeat** (< 0.001), **Exploit** (< 0.05), **Local** step (0.05–0.25), **Explore** (≥ 0.25). ★ marks a new best for that function.

| Week | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W1 | Repeat | Repeat | Repeat | Repeat | Repeat | Repeat ★ | Repeat ★ | Repeat ★ |
| W2 | Local | Explore | Explore | Local ★ | Local ★ | Explore | Explore | Explore |
| W3 | Exploit | Exploit | Local | Local ★ | Exploit ★ | Local | Exploit | Exploit ★ |
| W4 | Exploit ★ | Local | Explore ★ | Local ★ | Explore ★ | Explore ★ | Explore ★ | Explore ★ |
| W5 | Local | Repeat | Explore | Local | Explore | Explore ★ | Explore | Explore ★ |
| W6 | Local | Exploit | Local | Exploit | Repeat | Local | Local | Explore |
| W7 | Exploit | Exploit | Local ★ | Exploit ★ | Local | Local ★ | Local ★ | Local ★ |
| W8 | Exploit | Exploit ★ | Local | Exploit | Local | Local ★ | Local | Local |
| W9 | Exploit ★ | Exploit | Exploit | Exploit | Exploit ★ | Local ★ | Local ★ | Local ★ |
| W10 | Exploit | Exploit | Exploit | Exploit | Exploit ★ | Exploit | Local | Local ★ |
| W11 | Exploit | Exploit | Exploit ★ | Exploit | Exploit ★ | Exploit | Exploit ★ | Exploit ★ |
| W12 | Explore | Repeat | Exploit | Exploit | Explore ★ | Local | Local ★ | Local ★ |
| W13 | Explore | Exploit | Exploit | Exploit | Repeat | Exploit | Local ★ | Local |

The shape is clear. Week 1 repeated known points, Weeks 2 and 4–5 explored, and from Week 7 almost everything was local refinement. The W1 ★s on F6–F8 are noise or rounding on repeated points, not real improvements, and F1's ★s are changes of about 1e-11 around zero.

---

## Week 1: baseline

**Method.** I set up a GP surrogate (Matérn kernel with ARD) per function and planned to choose points with UCB. In practice, every Week 1 query was the best point already in the starter data. F1 re-queried its only non-zero point, and F2 its highest log-likelihood.

**Result.** Seven of eight returned almost the same value as before. F2 (0.611 → 0.507), F3 (-0.035 → -0.048) and F6 (-0.714 → -0.664) did not.

**What I planned next.** Decay UCB's β over the rounds, move to EI once the models firmed up, and refit the ARD kernels every week.

**Looking back.** Resubmitting known points spent a whole round without new information about the landscape. It did, however, accidentally give me a repeat measurement of every function. That is the clearest evidence I have that F2, F3 and F6 are noisy and the rest are effectively deterministic. At the time I reported F6's -0.664 as a new record, but it came from the same input as the starter's -0.714, so the difference is noise.

## Week 2: boundary probes

**Method.** I moved to more exploratory queries: high-β UCB (κ = 2.576) for the 6D and 8D functions, EI (ξ = 0.01) for the 2D ones, and several deliberate corner and edge probes.

**Result.** F5 jumped from 1,089 to 3,045, from pushing x3 and x4 to the upper bound. F4 improved slightly (-3.857). The corner probes on F2 ([1, 1] → 0.091), F3 ([0, 1, 0] → -0.157), F6 ([1, 0, 1, 1, 0] → -1.637) and F7 (a 0/1 corner → 0.001) all did badly. F1's edge probe returned -1.4e-124.

**What I learned.** F5 rises toward the upper boundary. F2 and F6 have interior optima, so pure corner probing wastes budget.

**Looking back.** My Week 2 write-up listed a different set of submission strings (the first starter row of each function) from the ones the portal actually processed. The log above is the record of what was evaluated. The model predicted 1,181 for the F5 point that returned 3,045, so the breakthrough came from the boundary probe rather than the model foreseeing it.

## Week 3: local refinement near the best points

**Method.** Trust-region-style EI near the incumbents, plus "centroid" queries for F1 between the known non-zero readings. I applied the constraints I believed in at the time: F3 x3 < 0.10, F6 x5 = 0.01, F8 x1–x4 ≤ 0.05.

**Result.** New bests on F4 (-3.276), F5 (3,246) and F8 (9.626). F1 moved closer to zero (-0.0011). F2, F3, F6 and F7 stayed near their previous values.

**What I learned.** Small steps around F4 and F5 kept paying off.

**Looking back.** I treated F1's negative reading as the "active source" and aimed at it. Because every function is a maximisation, getting closer to zero from below is not progress toward a peak. All three constraints were later contradicted: F3's best points have x3 ≈ 0.87, F6 scored better at x5 = 0.21 in Week 4, and F8's best points have x1–x4 between 0.08 and 0.18.

## Week 4: the big jumps

**Method.** Larger moves chosen from posterior-mean gradients and ARD length scales: x1 = 0 on F7, corners on F5 and F8, and a move toward the centre for F4.

**Result.** This was the best round. F4 crossed into positive values (0.082), F5 reached 4,440.5 at [1, 0, 1, 1], F7 jumped from 1.365 to 2.170 with x1 = 0, and F3 (-0.0338), F6 (-0.586) and F8 (9.631) all improved.

**What I learned.** Several functions have their best regions on a boundary in some inputs (F5, F7, F8). Committing to those boundaries was worth more than small steps.

**Looking back.** F6's gain came at x5 = 0.209, well above the "x5 ≤ 0.025 cliff" I described that same week. The cliff idea came from the starter data and should have been dropped here.

## Week 5

**Method.** Kept exploring around the new regions: other corners for F5 and F8, a second point on F2's ridge, and a different area for F1.

**Result.** F6 improved to -0.487 and F8 to 9.913. F5's [1, 1, 1, 0] returned exactly the same 4,440.48 as [1, 0, 1, 1]. F1 returned 3e-209, and F7 dropped to 1.08.

**What I learned.** F5 looks saturated at the corner. F1's signal is very localised.

## Week 6

**Method.** Back to local search. I repeated F5's best point and made small trust-region moves elsewhere.

**Result.** No new bests. F5 repeated 4,440.48 exactly, which confirms it is deterministic. F1 returned -1e-6 near (0.61, 0.72).

**What I learned.** Repeat queries on deterministic functions cost a round and teach little, and F5's best was already confirmed.

## Week 7

**Method.** Tighter trust regions. I reduced UCB β from 2.5 towards 0.5 and moved converged functions to EI (ξ = 0.01). I held F7's x1 = 0 and F8's x5 = 1.

**Result.** New bests on F3 (-0.0282), F4 (0.233), F6 (-0.404), F7 (2.324) and F8 (9.921). F5 fell to 3,820 when I moved x2 to 0.10 and x4 to 0.95.

**What I learned.** Local search was now doing the work. Small moves away from F5's corner are expensive.

## Week 8

**Method.** Same approach, with smaller steps. I also tried using an LLM, given my data in a structured prompt, to propose coordinates, and checked each one programmatically before submitting.

**Result.** F2 reached 0.670 and F6 -0.371. F5 stayed near 3,820 (x2 = 0.05, x4 = 0.95).

**What I learned.** Long, unfiltered data in a prompt made the LLM fixate on recent points. A distilled summary (μ, σ, length scales) worked better than raw tables.

**Looking back.** F2's 0.670 came from a point within 0.02 of four others that returned 0.56–0.60. It is most likely a favourable noise draw, not a better location.

## Week 9

**Method.** Portfolio thinking with four rounds left: about 75% of effort on predictable exploitation (F1, F2, F5, F6, F8) and about 25% on higher-risk moves where gradients were still active (F4).

**Result.** New bests on F5 (4,440.486 at x2 = 0.01), F6 (-0.251), F7 (2.537) and F8 (9.942). F1 returned 9.6e-12.

**What I learned.** F6, F7 and F8 were still climbing steadily, so they deserved the remaining budget more than F1 or F5.

## Week 10

**Method.** High-precision local search with EI. Every query was within about 0.05 of the best point, and I logged the model's prediction for each.

**Result.** F5 (4,440.489) and F8 (9.947) edged up. F4 (0.170), F6 (-0.363) and F7 (2.453) came in below their bests.

**What I learned.** The predictions landed close to the results, so locally the model looked well calibrated.

**Looking back.** I did not keep those predictions in a reproducible form. Refitting today's model on the data up to Week 9 gives seven of eight Week 10 results within 1σ and all eight within 2σ (F6 was off by 1.1σ); see the notebook, section 4.

## Week 11

**Method.** Same local search, aimed at the clusters each function had settled into.

**Result.** New bests on F3 (-0.0266), F5 (4,440.509), F7 (2.610) and F8 (9.954). F4 dropped to -0.109 at a point only about 0.01 per input from its best.

**What I learned.** F4's peak is very sharp. F7 and F8 are still improving. My Week 2 corner probes and the large F5 perturbations in Weeks 7–8 were my least effective choices.

**Looking back.** I wrote that F1 had "converged to zero" and F5 had "plateaued". The second is supported by the data. The first is not: F1 has never returned a meaningfully positive value, so its peak has probably not been found.

---

## Week 12: the first round with logged forecasts

**Method.** Queries came from the new pipeline (`python scripts/suggest_next.py --week 12`), with each function's settings and reason in [`src/bbo/config.yaml`](src/bbo/config.yaml) and each forecast logged in [`data/predictions_log.csv`](data/predictions_log.csv) before submission. F1 and F5 were deliberate probes; the rest were local or exploitative.

| Function | Query | Type | Forecast | Result | Error (sd) |
| --- | --- | --- | --- | --- | --- |
| F1 | 0.000000-0.000000 | Explore (space-filling) | -0.0004 ± 0.0011 | 2.3e-248 | 0.4 |
| F2 | 0.694824-0.000000 | Exploit (posterior-mean max) | 0.595 ± 0.041 | 0.544 | -1.2 |
| F3 | 0.999999-0.488251-0.867185 | Exploit (EI) | -0.0343 ± 0.0091 | -0.0334 | 0.1 |
| F4 | 0.426432-0.433546-0.390092-0.449045 | Exploit (EI) | 0.128 ± 0.190 | 0.047 | -0.4 |
| F5 | 0.999999-0.999999-0.999999-0.999999 | Probe (max uncertainty along x2) | 4,444 ± 6 | **8,662** | **+714** |
| F6 | 0.524141-0.368189-0.710000-0.646851-0.000000 | Local (UCB, β = 0.5) | -0.280 ± 0.064 | -0.426 | -2.3 |
| F7 | 0.000000-0.106737-0.540738-0.311976-0.358413-0.702831 | Local (UCB, β = 1) | 2.640 ± 0.115 | **2.623** ★ | -0.2 |
| F8 | 0.082498-0.185000-0.132322-0.132009-0.999999-0.525000-0.202471-0.250000 | Local (UCB, β = 1) | 9.968 ± 0.007 | **9.965** ★ | -0.5 |

**Result.** New bests on F5, F7 and F8. Five of eight results landed within 1 forecast sd and six within 2.

**What I learned.**

- **F5 was not saturated.** I had called it a plateau since Week 5, because [1, 0, 1, 1] and [1, 1, 1, 0] both returned 4,440.48. I had never tried the all-ones corner itself (the nearest point was 0.79 away), and it returned 8,662, nearly double. The model was certain (sd 6) and wrong by over 700 sd. Its uncertainty only covers what the data can show; a corner no point had reached was outside it. The probe was worth more than any of the eleven local steps before it.
- **F6 did not follow the model's trend.** The GP pointed toward higher x3; at x3 = 0.71 the result was 2.3 sd below forecast. For Week 13 I stay next to the two best observations instead.
- **F1's corner probe found nothing**, like the edge probes in Weeks 2 and 5. A review had suggested an interior point, (0.42, 0.46), instead; I kept the corner.

## Week 13 (final round, queries chosen)

Every query below is logged with its forecast. All are exploitation except F1. F3, F5 and F6 deliberately re-measure the point I expect to report.

| Function | Query | Why |
| --- | --- | --- |
| F1 | 0.421062-0.463561 | Still nothing to climb. The largest untried interior gap, after three corner or edge probes found nothing |
| F2 | 0.693346-0.000000 | Posterior-mean maximum. UCB, EI and max mean all land at x1 ≈ 0.693, so the model sees no better x1 nearby |
| F3 | 0.999999-0.578251-0.866777 | Near-repeat of the W11 best (-0.0266), the reported answer, to firm up a noisy estimate |
| F4 | 0.421947-0.429440-0.393457-0.444876 | EI in a 0.03 box around the smoothed best; the peak is sharp |
| F5 | 0.999999-0.999999-0.999999-0.999999 | Repeat the 8,662 corner. Every input is at its upper bound, and every nearby point is predicted lower |
| F6 | 0.503309-0.355000-0.645000-0.685000-0.007000 | Posterior-mean maximum within 0.015 of the two best observations (W9 -0.251, W11 -0.263) |
| F7 | 0.000000-0.151269-0.589526-0.286148-0.342580-0.710278 | EI with no exploration bonus around the W12 best; x1 held at 0 |
| F8 | 0.086799-0.218017-0.121800-0.156491-0.999999-0.521661-0.222677-0.300000 | EI with no exploration bonus around the W12 best; x5 held at 1 |

**Final answers (as planned before W13).** Deterministic functions report their best measured value; noisy functions (F2, F3, F6) the observed point with the highest posterior mean. After Week 13 I changed this: see below.

## Week 13 results (final round)

| Function | Query | Forecast | Result | Error (sd) | Best so far |
| --- | --- | --- | --- | --- | --- |
| F1 | 0.421062-0.463561 | -0.0004 ± 0.0010 | -0.0066 | -6.2 | 9.6e-12 (W9) |
| F2 | 0.693346-0.000000 | 0.588 ± 0.042 | 0.621 | 0.8 | 0.670 (W8) |
| F3 | 0.999999-0.578251-0.866777 | -0.0342 ± 0.0087 | -0.0333 | 0.1 | -0.0266 (W11) |
| F4 | 0.421947-0.429440-0.393457-0.444876 | 0.116 ± 0.176 | 0.226 | 0.6 | 0.233 (W7) |
| F5 | 0.999999-0.999999-0.999999-0.999999 | 8,662.40 ± 0.31 | 8,662.41 | 0.0 | 8,662.41 (W12), repeated exactly |
| F6 | 0.503309-0.355000-0.645000-0.685000-0.007000 | -0.344 ± 0.084 | -0.285 | 0.7 | -0.251 (W9) |
| F7 | 0.000000-0.151269-0.589526-0.286148-0.342580-0.710278 | 2.660 ± 0.014 | **2.639** ★ | -1.4 | new best |
| F8 | 0.086799-0.218017-0.121800-0.156491-0.999999-0.521661-0.222677-0.300000 | 9.970 ± 0.003 | 9.964 | -2.4 | 9.965 (W12) |

**Result.** One new best (F7). Six of eight results landed within 1.5 forecast sd; F8 was 2.4 sd low and F1 6.2 sd low.

**What I learned.**

- **F5's corner is real.** The repeat returned exactly 8,662.405001248297, the same value to every digit, so F5 is deterministic and the corner is the answer.
- **F1 finally showed a signal.** The interior point returned -0.0066, hundreds of millions of times larger in size than any earlier F1 value. It is negative, like the one non-zero starter value, so the interior is where F1's structure lives; the twelve weeks spent near zero and at the corners never reached it.
- **F4's sharp peak was nearly found again.** 0.226 is within 0.007 of the W7 best, about 0.01 per input away from it.
- **F8's exploitation slightly undershot.** EI with no exploration bonus forecast 9.970 ± 0.003 and got 9.964, just below the W12 best; the model was overconfident at the smallest scale.

**Final answers.** Every function reports its best measured value, the highest output actually returned. The posterior-mean rule I had planned for the noisy functions would have picked F6's W12 point, which measured -0.426, because the GP's trend in x3 lifted its predicted value above the W9 point that measured -0.251. Reporting a point the portal scored 0.18 lower, on the strength of a trend that same point contradicted, made no sense, so the answers are now the true measured maxima, with the posterior mean shown alongside (notebook section 7, README).

---

## Conclusions

**Where each function ended.** Final answers are the best measured values (README, notebook section 7). Against the starter data, F4 went from -4.03 to 0.233, F5 from 1,089 to 8,662, F6 from -0.714 to -0.251, F7 from 1.36 to 2.64, and F8 from 9.60 to 9.96. F2 (0.611 to 0.670) and F3 (-0.0348 to -0.0266) moved by about their noise, so those gains are small and partly luck. F1 was never solved: twelve rounds returned values around zero, and only the final interior probe found any structure.

**What worked.**

- **Local refinement on the smooth, deterministic functions.** F7 and F8 improved in most rounds from Week 7 to the end, and the logged forecasts for them were accurate to within about 1.5 sd until F8 in the last round.
- **Measuring the noise.** The accidental Week 1 repeats separated noisy functions (F2, F3, F6) from deterministic ones. That shaped every later choice: noise-aware incumbents, repeats of the noisy answers in Week 13, and not chasing single lucky readings on F2.
- **Logging forecasts before each result.** From Week 12 the model's predictions were written down before submission, so its calibration can be checked rather than assumed. Of 16 logged forecasts, 10 landed within 1 sd and 12 within 2 sd. For a well-calibrated model that would be about 11 and 15, so the model was about right in the middle and overconfident in the tails.

**What did not work.**

- **Trusting the model where it had no data.** The largest single gain of the project, F5's all-ones corner (4,440 to 8,662), came from a probe the GP rated as certain to fail (forecast 4,444 ± 6). Its uncertainty only reflects distance from points it has seen, and nothing had been near that corner. I had called F5 "plateaued" for seven weeks.
- **Exploring F1 at the edges.** Three corner or edge probes returned values as small as 1e-248. The interior gap I left until the last round was where the first real signal was.
- **Following a fitted trend on a noisy function.** F6's GP pointed to higher x3; the W12 query there scored -0.426, 2.3 sd below forecast.
- **Spending rounds on repeats.** Week 1 resubmitted known points. That told me about noise but spent a round of eight queries without exploring.

**What I would do differently.**

1. Start with a space-filling design for every function, including corners and the interior, before any local search. With 13 queries each, finding the right region matters more than refining it, as F5 and F1 show.
2. Log a forecast with every query from Week 1, so calibration problems show up early rather than in the last two rounds.
3. Treat the GP's sd as a lower bound on the real uncertainty far from data, and reserve a share of queries for points the model cannot judge.
4. For noisy functions, budget repeats on purpose, rather than learning about noise by accident.
5. Decide the rule for reporting final answers before seeing the results. Changing the rule after Week 13 to report the best measured value was the right call for this challenge, but it should have been fixed in advance.


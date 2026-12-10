# Datasheet for the Bayesian Black-Box Optimisation (BBO) Capstone Dataset

**Dataset Name:** Imperial BBO Capstone Multivariable Experimental Dataset  
**Repository:** `bbo-capstone`  
**Version:** 2.0 (Cycle 10 Release - N = 255 Observations)  
**Author / Maintainer:** VP Operations & Strategy, AI SaaS Enterprise | Machine Learning & AI Capstone Fellow  
**Documentation Standard:** Dataset Datasheet Framework (Gebru et al., 2021 / Mini-lesson 21.1)

---

## 1. Motivation

### Why was the dataset created?
This dataset was developed to benchmark and evaluate sample-efficient active learning strategies on complex, high-dimensional, and expensive black-box objective functions. In industrial machine learning, scientific computing, and operational optimization, evaluating a system (such as training an extensive neural network or running physical simulation experiments) carries severe computational, monetary, and temporal costs. Exhaustive grid search and random search are mathematically intractable under strict budget constraints. This dataset captures the sequential trajectory of an intelligent surrogate optimizer discovering optimal performance regimes under strict evaluation limits.

### What task(s) does the dataset support?
1. **Continuous Black-Box Global Maximization:** Modeling complex, non-linear mappings from continuous normalized inputs in the unit hypercube [0.000000, 0.999999]^d to scalar response values.
2. **Surrogate Model Calibration & Residual Tracking:** Benchmarking Gaussian Process (GP) regression posterior predictions (mean mu and uncertainty sigma) against ground-truth portal evaluations to track residual prediction errors e = |y - mu| and Root Mean Squared Error (RMSE).
3. **Exploration vs. Exploitation Trade-off Analysis:** Evaluating the empirical efficiency of acquisition policies (Upper Confidence Bound and Expected Improvement) across iteratively expanding sample sizes.

### Who created the dataset and who supported it?
The initial baseline datasets (N_0) were synthesized and provided by the academic faculty of the Machine Learning and Artificial Intelligence Capstone. Subsequent weekly experimental queries and empirical evaluation returns (Weeks 1 through 10) were designed, executed, and curated by the author as part of the Stage 2 Capstone Optimization Challenge.

---

## 2. Composition

### What does the dataset contain?
The dataset consists of eight distinct tabular subsets corresponding to eight synthetic black-box functions of increasing input dimensionality (from 2D up to 8D). Each record represents an experimental evaluation consisting of a d-dimensional normalized input coordinate vector and its corresponding scalar evaluation output.

### Summary of Dataset Composition (Cumulative Cycle 10)

| Function ID | Input Dim (d) | Application Domain Scenario | Initial Samples (N_0) | Weekly Queries (W1-W9) | Total Samples (N) | Output Range (y_min to y_max) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Function 1** | 2D | Environmental Signal Source Localization | 10 | 9 | **19** | -0.003606 to +9.5539e-12 |
| **Function 2** | 2D | Noisy Black-Box Log-Likelihood Modeling | 10 | 9 | **19** | 0.091422 to 0.669673 |
| **Function 3** | 3D | Bio-Therapeutic Compound Optimization | 15 | 9 | **24** | -0.157184 to -0.028205 |
| **Function 4** | 4D | Central Warehouse Placement Logistics | 30 | 9 | **39** | -4.025557 to +0.233371 |
| **Function 5** | 4D | Industrial Process Yield Optimization | 20 | 9 | **29** | 1088.858192 to 4440.485741 |
| **Function 6** | 5D | 5D Recipe Quality Penalties Optimization | 20 | 9 | **29** | -1.636863 to -0.250703 |
| **Function 7** | 6D | 6D Neural Network Hyperparameter Tuning | 30 | 9 | **39** | 0.000968 to 2.536585 |
| **Function 8** | 8D | 8D Deep Neural Network Hyperparameter Tuning | 40 | 9 | **49** | 8.062598 to 9.941919 |
| **Total** | -- | **Full Capstone Optimization Portfolio** | **175** | **72** | **247** (active) / **255** (inc. W10) | -- |

### What is the data format and structure?
* **Storage Format:** Standard binary NumPy arrays (`initial_inputs.npy`, `initial_outputs.npy`), master Excel spreadsheets (`capstone_bbo_master_tracker.xlsx`), and clean Python data structures (`data_manager.py`).
* **Coordinate Constraints:** Continuous floating-point values formatted to six decimal places, strictly bounded within [0.000000, 0.999999]^d.
* **Submission Syntax:** Hyphen-delimited numeric string without whitespace (e.g., `0.642499-0.747846`).

### Are there gaps, missing data, or sampling biases?
* **Missing Data:** None. All submitted queries received complete numerical evaluations from the portal.
* **Sampling Bias (Exploitation Clustering):** Because data collection was driven by active Bayesian optimization under a strict 1 query/function/week budget, sampling is deliberately non-uniform. In converged landscapes (Functions 1, 5, 7, and 8), over 60% of points cluster in high-performing local sub-volumes (e.g., x0 = 0.0 in F7; x0..x3 <= 0.16 in F8; upper hyper-corners in F5).
* **Unexplored Voids:** Large regions of the search hypercube (e.g., x0 > 0.3 in F7, or x1 > 0.2 in F5) remain unexplored, reflecting intentional epistemic decisions to prune unpromising space and prioritize summit exploitation under severe budget limits.

---

## 3. Collection Process

### How were the queries generated?
Data points were collected through an iterative, human-in-the-loop active learning cycle:
1. **Surrogate Fitting:** Fitting anisotropic Gaussian Processes with Matérn 5/2 kernels and Automatic Relevance Determination (ARD) length scales using Empirical Bayes (L-BFGS-B marginal likelihood maximization).
2. **Quasi-Monte Carlo Initialization:** Generating 4,096 quasi-random candidates across the hypercube via scrambled Sobol sequences to prevent coordinate void formation.
3. **Acquisition Optimization:** Applying multi-start L-BFGS-B local gradient searches on Upper Confidence Bound (UCB with beta decay) and Expected Improvement (EI with margin xi).
4. **Trust-Region Refinement:** Dynamically restricting coordinate bounds around incumbent best vectors to exploit local optima.

### Over what time frame was the data collected?
Data was gathered sequentially over ten weekly operational cycles (Modules 12 through 21 of the curriculum), with evaluations processed every Thursday via the portal.

---

## 4. Preprocessing and Uses

### What preprocessing or transformations were applied?
* **Sign Negation for Minimization:** Real-world minimization problems were mathematically negated so that all tasks are framed uniformly as maximizations:
  * *Function 3 (Adverse Effects):* Negated side-effect scores; higher values (closer to zero) represent superior performance.
  * *Function 6 (Recipe Penalties):* Negated penalty points; higher values represent better flavor profiles.
* **Feature Normalization:** All input feature axes were mapped and constrained to the unit hypercube [0.000000, 0.999999]^d.
* **Residual Logging:** Pre-submission surrogate predictions were logged to calculate absolute prediction residuals e = |y - mu| for every evaluated point.

### What are the intended uses?
* Benchmarking Bayesian optimization, Gaussian Process regression, and active learning algorithms.
* Evaluating acquisition policies, exploration-exploitation schedules, and trust-region methods.
* Pedagogical study of machine learning engineering under severe sample scarcity.

### What are inappropriate uses?
* **Direct Physical or Clinical Implementation:** The datasets simulate real-world phenomena using mathematical models. They must not be treated as empirical clinical formulations or physical manufacturing specifications.
* **Unconstrained Extrapolation:** Models trained on this data should not be used to extrapolate outside the unit hypercube [0.0, 1.0]^d.

---

## 5. Distribution and Maintenance

### Where is the dataset available?
The complete dataset is published and version-controlled on GitHub in the public repository:  
`https://github.com/<your-username>/bbo-capstone`  
Key data files include:
* `data_manager.py`: Programmatic interface providing `get_dataset(function_id, up_to_week)`.
* `capstone_bbo_master_tracker.xlsx`: Master tabular workbook containing inputs, outputs, forecasts, and residuals.
* `bbo_capstone_colab_notebook.ipynb.json`: Interactive Google Colab notebook reproducing all data and results.

### What are the terms of use and licensing?
Distributed under the open-source **MIT License**, permitting academic, educational, and commercial reuse with attribution.

### Who maintains the dataset?
Maintained by the author (VP Operations & Strategy / Machine Learning & AI Fellow). Version updates are logged via Git commits following each weekly submission cycle.

# results/

Figures and tables written by the scripts in `src/`. Run each script from the repo
root (e.g. `python src/run_td.py`); it overwrites its own files here.
**Report figures:** `error_vs_k_final.png` is Figure 1, `within_vs_between.png` is Figure 2.

## Data and population models (`src/run_population.py`)
- `population_regression.csv`: MAE, RMSE, r for the baselines and population models (stress, LOSO, k = 0).
- `population_classification.csv`: accuracy and macro-F1 for low/medium/high stress classifiers.
- `confusion_population_knn_clf_k0.png`: confusion matrix of the best population classifier (k-NN).
- `ridge_coefficients.csv`: population ridge coefficients fitted on all students, original units.

## Personalization (`src/run_personalized.py`, `src/run_td.py`, `src/plot_final.py`)
- `personalized_regression.csv`: MAE, RMSE, r of individual and weighted-blend models for k = 0..5 (`run_personalized.py`).
- `paired_tests_shrinkage.csv`: per-student paired tests, tuned shrinkage blend vs population k-NN, Bonferroni-corrected (`run_personalized.py`).
- `error_vs_k.png`: MAE vs number of known weeks k for the Step 4 models (`run_personalized.py`).
- `error_vs_w.png`: MAE vs blend weight w at k = 3 (`run_personalized.py`).
- `td_regression.csv`: MAE, RMSE, r of the TD-offset models plus Step 4 references, k = 0..5 (`run_td.py`).
- `paired_tests_td.csv`: paired tests for the TD offset vs population k-NN and the shrinkage blend (`run_td.py`).
- `error_vs_k_td.png`: `error_vs_k.png` with the TD-offset line added (`run_td.py`).
- `half_split.csv`: MAE on weeks 6-10 after seeing weeks 1-5 (`run_td.py`).
- `half_split_tests.csv`: paired tests for the half split (`run_td.py`).
- `error_vs_k_final.png`: **Figure 1.** Presentation MAE vs k plot: the six models discussed, redrawn from `td_regression.csv` with no re-evaluation (`plot_final.py`).

## Within-student model (`src/run_within.py`)
- `within_coefficients.csv`: within-student model slopes per feature (stress change per unit).
- `within_vs_between.png`: **Figure 2.** Stress vs deadlines across all student-weeks (flat) vs within students (positive).

## Load-Resilience Index (`src/run_td.py`)
- `resilience_index.csv`: final TD offset (LRI) per student, its first- and second-half values, and mean load, sleep and stress.
- `resilience_stability.png`: LRI from weeks 1-5 vs weeks 6-10, with Spearman correlation.

## Fuzzy stress levels (`src/run_step6.py`)
- `fuzzy_eval.csv`: accuracy, macro-F1 and fuzzy agreement of the stress predictions under fuzzy low/medium/high levels.
- `fuzzy_memberships.png`: triangular membership functions for low/medium/high stress.
- `pressure_surface.png`: heatmap of fuzzy pressure over stress (1-5) x sleep (4-10 h).

## Bayesian network (`src/run_step6.py`)
- `bn_tables.txt`: learned CPTs for Deadlines -> Stress -> Sleep and query tables computed by variable elimination.
- `bn_eval.csv`: LOSO accuracy, macro-F1 and log-loss of the network vs majority baselines.
- `bn_calibration.png`: reliability diagram for P(Stress = high | evidence).

## Second dataset: coping check (`src/explore_coping.py`)
- `coping_link_check.csv`: perceived stress (PSS-10) vs alcohol/smoking/khat use, one row per scoring x substance, with tests.
- `coping_prevalence_by_stress.png`: substance-use prevalence by PSS band (standard scoring).

## Demo (`src/whatif_cli.py`)
- `whatif_A_same.png`: what-if prediction plot for example student A, "same" preset (`python src/whatif_cli.py --example A --plot`).
  Other runs save `whatif_<example>_<preset>.png`.

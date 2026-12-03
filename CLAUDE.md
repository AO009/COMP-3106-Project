# Project context: COMP 3106 (Intro to AI) final project, Carleton University, Fall 2026

## What this project is
Personalized Semester Outcome Prediction. An AI system that predicts a university
student's weekly stress, mood and sleep from their workload and habits (deadlines,
sleep, social activity), using the StudentLife dataset (Dartmouth, spring 2013,
48 undergraduates, 10-week term).

The core research question is PERSONALIZATION: does a model that learns from the
specific student's own data beat a one-size-fits-all model, and how many weeks of
personal data does it need? We compare three variants:
- Population: trained on all other students
- Individual: trained only on the target student's own weeks
- Weighted blend: trained on everyone, with the target student's rows weighted w times more

## Components
1. Data: weekly table (one row per student-week) built from StudentLife EMA
   self-reports (stress, sleep, mood) and education/deadlines.csv.
2. Models: decision tree and k-nearest neighbours (regression and low/medium/high
   classification), Naive Bayes as a classification baseline.
3. Validation: leave-one-student-out cross-validation. Each student is held out in
   turn as the "new user"; the model sees their first k weeks (k = 0-5) and predicts
   the rest. Whole students are held out (no leakage). Inner train/validation split
   of the remaining students tunes hyperparameters (w, alpha, tree depth, k for k-NN).
   Baselines: class average, student's own running average, population model.
   Metrics: MAE, RMSE, correlation (regression); accuracy, confusion matrix,
   macro-F1 (classification).
4. TD-style online personalization (from the course's reinforcement learning lecture):
   each week, offset <- offset + alpha * ((actual - predicted) - offset).
   The final offset is the student's Load-Resilience Index (how much less/more
   stressed they are than predicted for their load). Check its stability
   (weeks 1-5 vs 6-10).
5. Fuzzy stress levels (course lecture on fuzzy logic): low/medium/high stress as
   triangular membership functions instead of hard cut-offs.
6. Bayesian network (course lecture on Bayesian networks): Deadlines -> Stress ->
   Sleep (or Mood), conditional probability tables learned from StudentLife;
   P(Sleep | Deadlines) computed by variable elimination with Stress hidden.
7. What-if demo: a simple script where a user enters their load and habits and gets
   predicted stress/sleep/mood, adjusted by their resilience offset.

## Scope changes from the proposal (deliberate, due to time)
- Grade prediction (course-median anchoring) is CUT -> future work.
- The second dataset for coping behaviours (alcohol, social media) is CUT; the
  Bayesian network uses StudentLife variables only.
- SVM, PCA, k-means are cut unless there is spare time.

## Deadlines
- Live demo: week of Dec 7-11 (8 min demo + 5 min questions).
- Code (GitHub) and 10-page report: due Dec 11.

## Repo layout
- data/        raw dataset (data/dataset/) and generated tables; gitignored, never commit
- src/         all code
- results/     figures and result tables

## Code standards (the implementation is graded)
- Readable, documented: docstrings on every function, type hints, clear names.
- No absolute paths; use pathlib relative to the repo root; argparse for paths.
- Small, focused scripts; each step runnable on its own.
- Commits are graded for regular progress: commit after each working step.
- Python + pandas, numpy, scikit-learn, matplotlib. Pin versions in requirements.txt.

## Current status
- [x] Step 1: repo set up, StudentLife downloaded to data/dataset/
- [ ] Step 2: src/load_data.py -> data/weekly.csv   <- IN PROGRESS
- [ ] Step 3: validation pipeline + baselines + population models
- [ ] Step 4: individual and weighted-blend models; error vs k and w
- [ ] Step 5: TD offset + Load-Resilience Index
- [ ] Step 6: fuzzy stress levels + Bayesian network
- [ ] Step 7: what-if demo script
- [ ] Step 8: README, figures, clean-up
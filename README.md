# COMP-3106-Project GROUP 190 Ahmed Omer 101270274
Personalized prediction of university students' weekly stress, mood and sleep using the StudentLife dataset. Compares population, individual and weighted-blend models, derives a Load-Resilience Index via TD-style updates, and uses fuzzy stress levels and a Bayesian network. COMP 3106 (Intro to AI) project, Carleton University, Fall 2026. 

This Project was completed with the aid of Claude AI

## Running the demo

The what-if demo is a command-line tool. It predicts weekly stress for a future
workload scenario, for a typical student and personalized to you. Run every command
from the repo root after building `data/weekly.csv`:

```bash
./setup.sh                         # one time: .venv, packages, data/weekly.csv, tests
./demo.sh --example A              # same as: python src/whatif_cli.py --example A
```

`setup.sh` needs Python 3.10+ and the StudentLife dataset extracted to `data/dataset/`.
`demo.sh` passes every option to `src/whatif_cli.py`, so every `python src/whatif_cli.py ...`
command below also works as `./demo.sh ...` without activating the virtual environment.

### How the demo predicts

- **Typical** = a within-student ("fixed effects") population model: the training
  students' average stress, moved by shared slopes for deadlines, sleep hours, sleep
  quality and week of term. The slopes are learned from each student's deviations from
  their own means, because the load effect only shows up within students (across all
  student-weeks r = -0.03; within students r = +0.24, see `results/within_vs_between.png`).
  With no past weeks, this is the whole prediction.
- **Yours** = typical + your personal TD offset learned from your past weeks.
- Slopes and the figure: `python src/run_within.py`; evaluation: `python src/run_td.py`
  (`td_offset_within` rows in `results/td_regression.csv` and `results/half_split.csv`).

### Real StudentLife examples

Weeks 1-5 are the student's past, weeks 6-10 the scenario. The models are refit
without that student, and their actual weeks 6-10 stress is shown for comparison.

```bash
python src/whatif_cli.py --example A   # calmer than predicted (high index, normal load)
python src/whatif_cli.py --example B   # more stressed than predicted (lowest index)
python src/whatif_cli.py --example C   # close to the typical student (index near zero)
```

### Presets (hypothetical illustrations)

```bash
python src/whatif_cli.py --example A --preset same    # scenario as given (default)
python src/whatif_cli.py --example A --preset plus1   # +1 course: deadlines x1.25
python src/whatif_cli.py --example A --preset heavy   # heavy term: deadlines x1.5, sleep -1 h
python src/whatif_cli.py --example A --preset med     # med-school style: deadlines x2, sleep -1.5 h
```

### All presets side by side

```bash
python src/whatif_cli.py --example A --compare-presets
python src/whatif_cli.py --example B --compare-presets
python src/whatif_cli.py --example C --compare-presets
```

Add `--plot` to any command to also open a matplotlib window and save
`results/whatif_<example>_<preset>.png`.

### Your own weeks (custom CSVs)

Copy the templates in `demo/` (`past_blank.csv`, `future_blank.csv`; filled-in versions
are `past_example.csv`, `future_example.csv`). The comment lines at the top explain each
column.

```bash
# personalized: past weeks set your TD-based Load-Resilience Index
python src/whatif_cli.py --past demo/past_example.csv --future demo/future_example.csv
python src/whatif_cli.py --past demo/past_example.csv --future demo/future_example.csv --compare-presets
# population-only: no past weeks
python src/whatif_cli.py --future demo/future_example.csv
```

**TD-based Load-Resilience Index.** The demo's index is minus the personal TD offset
learned from your past weeks (alpha = 0.3): positive means you report less stress than
students with the same load and sleep. Recent weeks count most and the value is shrunk
towards 0 when few weeks are known. Step 5's `results/resilience_index.csv` uses the plain
mean over all of a student's weeks instead, so its numbers differ from the demo's.

Weeks whose inputs fall outside the training data are marked with ⚠ ("beyond the
data the model was trained on"); treat those predictions with extra caution.

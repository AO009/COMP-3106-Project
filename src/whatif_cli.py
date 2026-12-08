"""Step 7: command-line what-if demo (interface; prediction logic lives in whatif.py).

Examples (from the repo root):
    python src/whatif_cli.py --example A
    python src/whatif_cli.py --example B --preset heavy --plot
    python src/whatif_cli.py --example C --compare-presets
    python src/whatif_cli.py --past demo/past_example.csv --future demo/future_example.csv
    python src/whatif_cli.py --future demo/future_example.csv          # population-only

Examples A/B/C are real StudentLife students: weeks 1-5 are their past, weeks
6-10 the scenario, and the models are refit WITHOUT that student so the demo is
an honest out-of-sample prediction. Their actual weeks 6-10 stress is shown
for comparison.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import plotext
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from data_utils import STRESS_LEVELS, resolve_path
from whatif import (EXAMPLES, PRESETS, TD_ALPHA, ScenarioResult, WhatIfModels, accuracy,
                    apply_preset, example_weeks, fit_models, load_training_table,
                    predict_scenario, read_scenario_csv, resilience_sentence, summarize)

LEVEL_STYLE: dict[str, str] = {"low": "bold green", "medium": "bold yellow", "high": "bold red"}
Y_LABEL: str = "1 = feeling great ... 5 = stressed out"
CHART_HEIGHT: int = 18
CHART_MARKERS: list[tuple[str, str]] = [("o", "blue"), ("x", "magenta"), ("+", "green")]
CAVEATS: list[str] = [
    "Trained on one 10-week term (spring 2013) of 34 Dartmouth students in StudentLife.",
    "Stress, sleep and deadlines are self-reports or course records; they are noisy.",
    "The personal offset assumes everyone's stress rises by the same amount with load; "
    "only the starting level is personal.",
    "Presets are hypothetical illustrations, not measured effects of extra courses.",
    "This is a course project, not a diagnostic or clinical tool.",
]


# --------------------------------------------------------------------------
# Scenario assembly
# --------------------------------------------------------------------------

def build_inputs(args: argparse.Namespace, df: pd.DataFrame
                 ) -> tuple[WhatIfModels, pd.DataFrame, pd.DataFrame, str]:
    """Fit the models and load past / future weeks for an example or custom CSVs.

    Args:
        args: Parsed command-line arguments.
        df: Filtered modelling table.

    Returns:
        (models, past, future, title) where title names the student or input.
    """
    if args.example:
        example = EXAMPLES[args.example]
        models = fit_models(df, exclude_uid=example.uid)  # leave-one-out: honest demo
        past, future = example_weeks(df, args.example)
        title = f"Example {args.example}: StudentLife student {example.uid} - {example.description}"
        return models, past, future, title
    models = fit_models(df)
    future = read_scenario_csv(args.future, past=False)
    past = (read_scenario_csv(args.past, past=True) if args.past
            else pd.DataFrame(columns=future.columns))
    title = f"Custom input: {args.future.name}" + (f" + {args.past.name}" if args.past else "")
    return models, past, future, title


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def header_panel(title: str, preset: str, result: ScenarioResult, models: WhatIfModels,
                 excluded: Optional[str]) -> Panel:
    """Header: who, which preset, the TD-based Load-Resilience Index in plain English.

    Args:
        title: Student / input description.
        preset: Preset key.
        result: Scenario predictions.
        models: Fitted models.
        excluded: uid left out of training (examples), or None.

    Returns:
        A rich Panel.
    """
    lines = Text()
    lines.append(title + "\n", style="bold")
    lines.append("Scenario: ", style="bold")
    lines.append(PRESETS[preset].label)
    if preset != "same":
        lines.append("  (hypothetical illustration)", style="italic")
    lines.append("\nTD-based Load-Resilience Index: ", style="bold")
    if result.n_past:
        colour = "green" if result.lri > 0 else "red" if result.lri < 0 else "white"
        lines.append(f"{result.lri:+.2f}", style=f"bold {colour}")
        lines.append("  (+ = calmer than predicted; recent weeks count most)\n")
    else:
        lines.append("n/a\n")
    lines.append(resilience_sentence(result) + "\n")
    trained = f"Models trained on {len(models.train_uids)} students"
    if excluded:
        trained += f" ({excluded} left out, so this is an honest out-of-sample prediction)"
    lines.append(trained + f"; TD learning rate alpha = {TD_ALPHA}.", style="dim")
    return Panel(lines, title="What-if stress predictor", border_style="cyan", box=box.HEAVY)


def level_cell(row: pd.Series) -> Text:
    """Fuzzy level (largest membership, coloured) followed by the three memberships.

    Args:
        row: One week of ScenarioResult.weeks.

    Returns:
        Rich Text.
    """
    cell = Text(row["level"].upper(), style=LEVEL_STYLE[row["level"]])
    memberships = " ".join(f"{lv[0].upper()}{row[f'mu_{lv}']:.2f}" for lv in STRESS_LEVELS)
    cell.append(f"\n{memberships}", style="dim")
    return cell


def weeks_table(result: ScenarioResult, show_actual: bool) -> Table:
    """Table with one row per future week.

    Args:
        result: Scenario predictions.
        show_actual: Include the actual-stress column (examples only).

    Returns:
        A rich Table.
    """
    table = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", show_lines=False,
                  caption="Stress scale 1 = feeling great ... 5 = stressed out.  "
                          "Fuzzy memberships: L/M/H.  ⚠ = beyond the training data.",
                  caption_justify="left")
    table.add_column("Week", justify="right")
    table.add_column("Dead-\nlines", justify="right")
    table.add_column("Sleep\n(h)", justify="right")
    table.add_column("Typical", justify="right")
    table.add_column("Yours", justify="right", style="bold")
    if show_actual:
        table.add_column("Actual", justify="right")
    table.add_column("Fuzzy level")
    table.add_column("Pressure\n(0-10)", justify="right")
    table.add_column("P(high stress\n| deadlines)", justify="right")
    table.add_column("Note")

    for _, row in result.weeks.iterrows():
        beyond = row["beyond_data"]
        sleep = f"{row['sleep_hours_mean']:.1f}" + ("*" if row["sleep_imputed"] else "")
        cells = [
            f"{'⚠ ' if beyond else ''}{int(row['week'])}",
            f"{row['deadlines_total']:g}",
            sleep,
            f"{row['typical']:.2f}",
            f"{row['yours']:.2f}",
        ]
        if show_actual:
            cells.append("-" if pd.isna(row["actual"]) else f"{row['actual']:.2f}")
        note = Text()
        if beyond:
            note.append(f"beyond the data the model was trained on ({beyond})", style="yellow")
        if row["sleep_imputed"]:
            note.append(("\n" if beyond else "") + "* sleep not given: typical value used",
                        style="dim")
        cells += [level_cell(row), f"{row['pressure']:.1f}",
                  f"{row['p_high']:.0%}  ({row['deadline_level']})", note]
        table.add_row(*cells)
    return table


def accuracy_text(result: ScenarioResult) -> Optional[Text]:
    """One-line comparison of typical vs personalized error against actual stress.

    Args:
        result: Scenario predictions.

    Returns:
        Rich Text, or None if there are no actual values.
    """
    acc = accuracy(result)
    if acc is None:
        return None
    better = acc["mae_yours"] < acc["mae_typical"]
    text = Text("Against the actual weeks: ", style="bold")
    text.append(f"typical is off by {acc['mae_typical']:.2f} on average, ")
    text.append(f"yours by {acc['mae_yours']:.2f}",
                style="bold green" if better else "bold red")
    text.append(f"  (mean absolute error over {acc['n']} weeks)")
    return text


def terminal_chart(result: ScenarioResult, show_actual: bool, width: int) -> Group:
    """In-terminal line chart of typical vs personalized (vs actual) stress with plotext.

    The legend is drawn below the chart (plotext puts it inside the plot area,
    where it would hide the top of the 1-5 scale). Each line has its own marker
    character, so the chart stays readable without colour.

    Args:
        result: Scenario predictions.
        show_actual: Draw the actual stress line.
        width: Chart width in characters.

    Returns:
        Chart and legend as a rich Group (ANSI colours preserved).
    """
    w = result.weeks
    weeks = w["week"].astype(int).tolist()
    series = [("typical student", w["week"], w["typical"])]
    series.append(("yours (personalized)", w["week"], w["yours"]))
    if show_actual:
        known = w.dropna(subset=["actual"])
        series.append(("actual", known["week"], known["actual"]))

    plotext.clear_figure()
    plotext.theme("clear")
    plotext.plotsize(width, CHART_HEIGHT)
    legend = Text("   ")
    for (name, x, y), (marker, colour) in zip(series, CHART_MARKERS):
        plotext.plot(x.astype(int).tolist(), y.tolist(), marker=marker, color=colour)
        legend.append(f"{marker}{marker} {name}", style=f"bold {colour}")
        legend.append("    ")
    plotext.ylim(1, 5)
    plotext.yticks([1, 2, 3, 4, 5])
    plotext.xticks(weeks)
    plotext.xlabel("week")
    plotext.ylabel(Y_LABEL)
    plotext.title("Predicted weekly stress")
    return Group(Text.from_ansi(plotext.build()), legend, Text(""))


def compare_table(rows: dict[str, dict[str, float]]) -> Table:
    """Side-by-side summary of all presets.

    Args:
        rows: Preset key -> summarize() output.

    Returns:
        A rich Table.
    """
    table = Table(title="All presets (hypothetical illustrations)", box=box.SIMPLE_HEAVY,
                  header_style="bold cyan", title_style="bold")
    table.add_column("Preset")
    table.add_column("Mean typical", justify="right")
    table.add_column("Mean yours", justify="right", style="bold")
    table.add_column("Mean pressure\n(0-10)", justify="right")
    table.add_column("% weeks\n\"high\"", justify="right")
    table.add_column("Weeks beyond\ntraining data", justify="right")
    for key, s in rows.items():
        table.add_row(f"{key}: {PRESETS[key].label}", f"{s['mean_typical']:.2f}",
                      f"{s['mean_yours']:.2f}", f"{s['mean_pressure']:.1f}",
                      f"{s['pct_high']:.0f}%",
                      f"⚠ {s['n_beyond']}" if s["n_beyond"] else "0")
    return table


def caveats_panel() -> Panel:
    """Short caveats footer.

    Returns:
        A rich Panel.
    """
    body = "\n".join(f"• {c}" for c in CAVEATS)
    return Panel(body, title="Caveats", border_style="dim", box=box.ROUNDED)


def save_plot(result: ScenarioResult, show_actual: bool, title: str, out: Path) -> None:
    """Save (and, if a display is available, open) a matplotlib version of the chart.

    Args:
        result: Scenario predictions.
        show_actual: Draw the actual stress line.
        title: Figure title.
        out: PNG path.
    """
    import matplotlib.pyplot as plt  # imported lazily: only needed with --plot

    w = result.weeks
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(w["week"], w["typical"], "o-", color="#257de0", lw=2, label="typical student")
    ax.plot(w["week"], w["yours"], "s-", color="#f47230", lw=2, label="yours (personalized)")
    if show_actual:
        known = w.dropna(subset=["actual"])
        ax.plot(known["week"], known["actual"], "^--", color="#008a17", lw=2, label="actual")
    for _, row in w[w["beyond_data"] != ""].iterrows():
        ax.annotate("beyond data", (row["week"], row["yours"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="#5c5c5c")
    ax.set_ylim(1, 5)
    ax.set_xticks(w["week"].astype(int))
    ax.set_xlabel("week")
    ax.set_ylabel(Y_LABEL)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    with warnings.catch_warnings():  # non-interactive backends (e.g. Agg) only warn
        warnings.simplefilter("ignore", UserWarning)
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments (relative paths are taken from the repo root).

    Args:
        argv: Arguments (default: sys.argv[1:]).

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="What-if demo: predict weekly stress for a future workload scenario.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", choices=sorted(EXAMPLES),
                        help="real StudentLife student: " + "; ".join(
                            f"{k} = {e.description}" for k, e in EXAMPLES.items()))
    source.add_argument("--future", type=Path, help="future scenario CSV (see demo/)")
    parser.add_argument("--past", type=Path,
                        help="past weeks CSV with reported stress (optional; needs --future)")
    parser.add_argument("--preset", choices=list(PRESETS), default="same",
                        help="hypothetical change to the future scenario (default: same)")
    parser.add_argument("--compare-presets", action="store_true",
                        help="also show all presets side by side")
    parser.add_argument("--plot", action="store_true",
                        help="also open a matplotlib window and save results/whatif_*.png")
    parser.add_argument("--data", type=Path, default=Path("data/weekly.csv"),
                        help="weekly table from load_data.py (default: data/weekly.csv)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="where --plot saves its PNG (default: results)")
    args = parser.parse_args(argv)
    if args.past and not args.future:
        parser.error("--past needs --future")
    for name in ("past", "future"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, resolve_path(path) if not path.exists() else path)
    return args


def main(argv: Optional[list[str]] = None) -> None:
    """Run the what-if demo and print the results."""
    args = parse_args(argv)
    console = Console()
    df = load_training_table(resolve_path(args.data))
    try:
        models, past, future, title = build_inputs(args, df)
    except (ValueError, FileNotFoundError) as err:
        console.print(f"[bold red]Input error:[/] {err}")
        sys.exit(1)

    excluded = EXAMPLES[args.example].uid if args.example else None
    show_actual = bool(args.example)
    result = predict_scenario(models, past, apply_preset(future, args.preset, models.medians))

    console.print(header_panel(title, args.preset, result, models, excluded))
    console.print(weeks_table(result, show_actual))
    acc = accuracy_text(result)
    if acc is not None:
        console.print(acc)
    console.print(terminal_chart(result, show_actual, width=min(console.width, 100)))

    if args.compare_presets:
        rows = {key: summarize(predict_scenario(models, past,
                                                apply_preset(future, key, models.medians)))
                for key in PRESETS}
        console.print(compare_table(rows))

    if args.plot:
        tag = args.example or "custom"
        out = resolve_path(args.results_dir) / f"whatif_{tag}_{args.preset}.png"
        save_plot(result, show_actual, f"{title}\nScenario: {PRESETS[args.preset].label}", out)
        console.print(f"[dim]Saved {out}[/]")

    console.print(caveats_panel())


if __name__ == "__main__":
    main()

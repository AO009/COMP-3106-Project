"""Build the weekly student table from the StudentLife dataset.

Reads the StudentLife EMA self-reports (Stress, Sleep, Mood) and the education
deadlines file, and writes one row per (student, week) of the spring 2013 term:

    uid, week, deadlines_total, stress_mean, stress_max, n_stress,
    sleep_hours_mean, sleep_quality_mean, n_sleep, mood_mean, n_mood

Every uid x week combination is kept (NaN where a student gave no responses);
later steps decide what to filter.

Answer codes were checked against data/dataset/EMA/EMA_definition.json:

* Stress "level": 1=A little stressed, 2=Definitely stressed, 3=Stressed out,
  4=Feeling good, 5=Feeling great. These are NOT in stress order, so they are
  recoded to an ordered score (see STRESS_RECODE).
* Sleep "hour": 1="<3", 2=3.5, 3=4, ..., 19=12 (half-hour steps), so
  hours = 2.5 + 0.5 * code. Code 1 ("<3") therefore maps to 3.0 h, an upper
  bound. Code 0 occurs in the raw data but is not a defined option and is
  treated as missing.
* Sleep "rate": 1=Very good, 2=Fairly good, 3=Fairly bad, 4=Very bad. Recoded
  so higher = better quality: quality = 5 - rate (1=Very bad ... 4=Very good).
* Mood: see mood_score() for the exact formula.

Usage (from the repo root):
    python src/load_data.py [--data-dir data/dataset] [--out data/weekly.csv]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

# First Monday of the Dartmouth spring 2013 term. The first EMA responses arrive
# on Sunday 2013-03-24 (setup day) and response volume drops sharply after
# 2013-06-02, which matches weeks 1-10 starting on this date.
TERM_START: pd.Timestamp = pd.Timestamp("2013-03-25")
N_WEEKS: int = 10
TIMEZONE: str = "America/New_York"  # US/Eastern, Dartmouth's local time

# Raw stress code -> ordered stress score (1 = least stressed, 5 = most).
STRESS_RECODE: dict[int, int] = {
    5: 1,  # Feeling great
    4: 2,  # Feeling good
    1: 3,  # A little stressed
    2: 4,  # Definitely stressed
    3: 5,  # Stressed out
}

SLEEP_HOUR_CODES: range = range(1, 20)  # valid codes 1..19
SLEEP_RATE_CODES: range = range(1, 5)  # valid codes 1..4
MOOD_INTENSITY_CODES: range = range(1, 5)  # 1=a little bit ... 4=extremely
YES, NO = 1, 2  # coding of the happyornot / sadornot gate questions

OUTPUT_COLUMNS: list[str] = [
    "uid", "week", "deadlines_total",
    "stress_mean", "stress_max", "n_stress",
    "sleep_hours_mean", "sleep_quality_mean", "n_sleep",
    "mood_mean", "n_mood",
]


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------

def parse_code(value: object, valid: range) -> Optional[int]:
    """Convert a raw EMA answer (usually a string like "3") to an int code.

    Args:
        value: Raw value from the JSON entry (str, int, None, ...).
        valid: Range of codes that are defined for this question.

    Returns:
        The integer code, or None if the value is missing, non-numeric
        (e.g. "null", "Unknown", a GPS location) or outside ``valid``.
    """
    try:
        code = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return code if code in valid else None


def load_ema_folder(
    folder: Path,
    parse_entry: Callable[[dict], Optional[dict]],
) -> tuple[pd.DataFrame, Counter]:
    """Load every per-student EMA JSON file in a folder and parse its entries.

    Files are expected to be named ``<Source>_<uid>.json`` (e.g.
    ``Stress_u00.json``) and contain a list of response dicts.

    Args:
        folder: Directory holding the per-student JSON files.
        parse_entry: Function mapping one raw entry to a dict of parsed values,
            or None if the entry is malformed and should be skipped.

    Returns:
        A DataFrame with columns uid, resp_time plus the parsed fields (exact
        duplicate responses removed), and a Counter with keys "total",
        "skipped" and "duplicates".
    """
    rows: list[dict] = []
    counts: Counter = Counter()
    for path in sorted(folder.glob("*.json")):
        uid = path.stem.split("_")[-1]
        with path.open() as f:
            entries = json.load(f)
        for entry in entries:
            counts["total"] += 1
            parsed = parse_entry(entry) if "resp_time" in entry else None
            if parsed is None:
                counts["skipped"] += 1
                continue
            rows.append({"uid": uid, "resp_time": int(entry["resp_time"]), **parsed})

    df = pd.DataFrame(rows)
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    counts["duplicates"] = n_before - len(df)
    return df, counts


def add_week(df: pd.DataFrame) -> pd.DataFrame:
    """Add local date and term week columns based on a unix ``resp_time``.

    Week 1 starts on TERM_START (a Monday);
    week = floor((date - TERM_START).days / 7) + 1. Rows outside weeks
    1..N_WEEKS are dropped.

    Args:
        df: DataFrame with a ``resp_time`` column in unix seconds.

    Returns:
        A copy of ``df`` with ``date`` and ``week`` columns, restricted to the term.
    """
    out = df.copy()
    local = pd.to_datetime(out["resp_time"], unit="s", utc=True).dt.tz_convert(TIMEZONE)
    out["date"] = local.dt.tz_localize(None).dt.normalize()
    out["week"] = (out["date"] - TERM_START).dt.days // 7 + 1
    return out[out["week"].between(1, N_WEEKS)].reset_index(drop=True)


def report_skips(name: str, counts: Counter, n_in_term: int) -> None:
    """Print how many raw entries were skipped or dropped for one data source.

    Args:
        name: Data source name (e.g. "Stress").
        counts: Counter returned by load_ema_folder.
        n_in_term: Number of valid responses that fall within weeks 1..N_WEEKS.
    """
    valid = counts["total"] - counts["skipped"] - counts["duplicates"]
    print(
        f"  {name:<7} raw={counts['total']:>5}  skipped(malformed)={counts['skipped']:>4}  "
        f"duplicates={counts['duplicates']:>3}  valid={valid:>5}  in weeks 1-{N_WEEKS}={n_in_term:>5}"
    )


# --------------------------------------------------------------------------
# One function per data source
# --------------------------------------------------------------------------

def load_stress(data_dir: Path) -> pd.DataFrame:
    """Load stress EMA responses and aggregate them per (uid, week).

    The raw ``level`` code is recoded to an ordered stress score via
    STRESS_RECODE (1 = Feeling great ... 5 = Stressed out). Entries without a
    valid ``level`` (e.g. only a location, or an unlabeled "null" field) are skipped.

    Args:
        data_dir: Root of the StudentLife dataset.

    Returns:
        DataFrame with columns uid, week, stress_mean, stress_max, n_stress.
    """

    def parse(entry: dict) -> Optional[dict]:
        code = parse_code(entry.get("level"), range(1, 6))
        return None if code is None else {"stress": STRESS_RECODE[code]}

    df, counts = load_ema_folder(data_dir / "EMA" / "response" / "Stress", parse)
    df = add_week(df)
    report_skips("Stress", counts, len(df))
    return (
        df.groupby(["uid", "week"])["stress"]
        .agg(stress_mean="mean", stress_max="max", n_stress="count")
        .reset_index()
    )


def load_sleep(data_dir: Path) -> pd.DataFrame:
    """Load sleep EMA responses and aggregate them per (uid, week).

    ``hour`` codes are converted to hours slept (2.5 + 0.5 * code) and ``rate``
    to a quality score where higher = better (5 - rate). An entry is kept if
    at least one of the two is valid; the invalid one becomes NaN. Responses are
    assigned to the week of the response date (they describe the previous night).

    Args:
        data_dir: Root of the StudentLife dataset.

    Returns:
        DataFrame with columns uid, week, sleep_hours_mean, sleep_quality_mean, n_sleep.
    """

    def parse(entry: dict) -> Optional[dict]:
        hour = parse_code(entry.get("hour"), SLEEP_HOUR_CODES)
        rate = parse_code(entry.get("rate"), SLEEP_RATE_CODES)
        if hour is None and rate is None:
            return None
        return {
            "sleep_hours": np.nan if hour is None else 2.5 + 0.5 * hour,
            "sleep_quality": np.nan if rate is None else 5 - rate,
        }

    df, counts = load_ema_folder(data_dir / "EMA" / "response" / "Sleep", parse)
    df = add_week(df)
    report_skips("Sleep", counts, len(df))
    n_bad_hours = int(df["sleep_hours"].isna().sum())
    if n_bad_hours:
        print(f"          ({n_bad_hours} in-term sleep entries kept with an invalid 'hour' code -> NaN hours)")
    return (
        df.groupby(["uid", "week"])
        .agg(
            sleep_hours_mean=("sleep_hours", "mean"),
            sleep_quality_mean=("sleep_quality", "mean"),
            n_sleep=("resp_time", "count"),
        )
        .reset_index()
    )


def mood_score(entry: dict) -> Optional[float]:
    """Compute one numeric mood score from a Mood EMA entry (higher = better).

    The Mood EMA asks two yes/no gate questions, each with an intensity follow-up:
        happyornot: "Do you feel AT ALL happy?" (1=Yes, 2=No)
        happy:      how happy, 1=a little bit, 2=somewhat, 3=very much, 4=extremely
        sadornot:   "Do you feel AT ALL sad?"   (1=Yes, 2=No)
        sad:        how sad, same 1-4 scale
    When the gate answer is "No" the app still stores intensity 1 (a placeholder
    default; checked in the raw data), so intensity only counts after a "Yes".

        happiness = happy if happyornot == Yes else 0      (0..4)
        sadness   = sad   if sadornot   == Yes else 0      (0..4)
        mood      = happiness - sadness                    (-4..+4)

    Args:
        entry: One raw Mood EMA response.

    Returns:
        The mood score, or None if either gate answer or a needed intensity is
        missing/invalid.
    """
    happy_gate = parse_code(entry.get("happyornot"), range(YES, NO + 1))
    sad_gate = parse_code(entry.get("sadornot"), range(YES, NO + 1))
    if happy_gate is None or sad_gate is None:
        return None
    happiness = 0
    sadness = 0
    if happy_gate == YES:
        happiness = parse_code(entry.get("happy"), MOOD_INTENSITY_CODES)
        if happiness is None:
            return None
    if sad_gate == YES:
        sadness = parse_code(entry.get("sad"), MOOD_INTENSITY_CODES)
        if sadness is None:
            return None
    return float(happiness - sadness)


def load_mood(data_dir: Path) -> pd.DataFrame:
    """Load mood EMA responses and aggregate them per (uid, week).

    Each entry is converted to a score with mood_score(); entries that cannot be
    scored are skipped. Note: the Mood EMA was only deployed from late April 2013,
    so early weeks have no mood data.

    Args:
        data_dir: Root of the StudentLife dataset.

    Returns:
        DataFrame with columns uid, week, mood_mean, n_mood.
    """

    def parse(entry: dict) -> Optional[dict]:
        score = mood_score(entry)
        return None if score is None else {"mood": score}

    df, counts = load_ema_folder(data_dir / "EMA" / "response" / "Mood", parse)
    df = add_week(df)
    report_skips("Mood", counts, len(df))
    return (
        df.groupby(["uid", "week"])["mood"]
        .agg(mood_mean="mean", n_mood="count")
        .reset_index()
    )


def load_deadlines(data_dir: Path) -> pd.DataFrame:
    """Load education/deadlines.csv and total the deadlines per (uid, week).

    The file is wide (a ``uid`` column plus one column per date, values = number
    of deadlines that day); it is reshaped to long (uid, date, n_deadlines) and
    summed per term week. Students listed in the file get 0 for weeks with no
    listed deadlines (handled in main()).

    Args:
        data_dir: Root of the StudentLife dataset.

    Returns:
        DataFrame with columns uid, week, deadlines_total.
    """
    wide = pd.read_csv(data_dir / "education" / "deadlines.csv")
    long = wide.melt(id_vars="uid", var_name="date", value_name="n_deadlines")
    long["date"] = pd.to_datetime(long["date"])
    long["week"] = (long["date"] - TERM_START).dt.days // 7 + 1
    long = long[long["week"].between(1, N_WEEKS)]
    print(f"  Deadlines: {wide['uid'].nunique()} students listed, "
          f"{long['n_deadlines'].isna().sum()} missing day-values in term (treated as 0)")
    return (
        long.groupby(["uid", "week"])["n_deadlines"]
        .sum()  # NaN days count as 0
        .rename("deadlines_total")
        .reset_index()
    )


# --------------------------------------------------------------------------
# Assembly and summary
# --------------------------------------------------------------------------

def build_weekly_table(data_dir: Path) -> pd.DataFrame:
    """Combine all sources into a complete uid x week table.

    The uid set is the union of students appearing in any EMA source or the
    deadlines file. Students missing from deadlines.csv entirely get NaN
    deadlines (unknown, not zero); listed students get 0 for weeks without
    deadlines. Response counts (n_*) are 0 where there were no responses.

    Args:
        data_dir: Root of the StudentLife dataset.

    Returns:
        DataFrame with OUTPUT_COLUMNS, one row per uid x week (weeks 1..N_WEEKS).
    """
    print("Loading sources:")
    stress = load_stress(data_dir)
    sleep = load_sleep(data_dir)
    mood = load_mood(data_dir)
    deadlines = load_deadlines(data_dir)

    ema_dir = data_dir / "EMA" / "response"
    uids: set[str] = set(deadlines["uid"])
    for source in ("Stress", "Sleep", "Mood"):
        uids |= {p.stem.split("_")[-1] for p in (ema_dir / source).glob("*.json")}

    grid = pd.MultiIndex.from_product(
        [sorted(uids), range(1, N_WEEKS + 1)], names=["uid", "week"]
    ).to_frame(index=False)

    weekly = grid
    for part in (deadlines, stress, sleep, mood):
        weekly = weekly.merge(part, on=["uid", "week"], how="left")

    listed = weekly["uid"].isin(set(deadlines["uid"]))
    weekly.loc[listed, "deadlines_total"] = weekly.loc[listed, "deadlines_total"].fillna(0)
    missing = sorted(uids - set(deadlines["uid"]))
    if missing:
        print(f"  Not in deadlines.csv (deadlines_total = NaN): {', '.join(missing)}")

    for col in ("n_stress", "n_sleep", "n_mood"):
        weekly[col] = weekly[col].fillna(0).astype(int)
    return weekly[OUTPUT_COLUMNS]


def print_summary(weekly: pd.DataFrame) -> None:
    """Print a short summary of the weekly table.

    Shows the number of students and rows, % missing per column, and mean
    stress per week, flagging it if stress does not rise later in the term.

    Args:
        weekly: The table produced by build_weekly_table().
    """
    print(f"\nStudents: {weekly['uid'].nunique()}   Rows: {len(weekly)}")
    print("\n% missing per column:")
    print((weekly.isna().mean() * 100).round(1).to_string())

    by_week = weekly.groupby("week").agg(
        stress_mean=("stress_mean", "mean"),
        n_students=("stress_mean", "count"),
        n_responses=("n_stress", "sum"),
    )
    print("\nMean stress per week (1 = Feeling great ... 5 = Stressed out):")
    print(by_week.round(2).to_string())

    half = N_WEEKS // 2
    early = by_week.loc[:half, "stress_mean"].mean()
    late = by_week.loc[half + 1:, "stress_mean"].mean()
    trend = "rises" if late > early else "does NOT rise"
    flag = "" if late > early else "  <-- FLAG: expected stress to rise later in term"
    print(f"\nStress weeks 1-{half}: {early:.2f}  vs  weeks {half + 1}-{N_WEEKS}: {late:.2f}"
          f"  -> stress {trend} later in the term{flag}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments (paths are relative to the repo root).

    Returns:
        Namespace with ``data_dir`` and ``out`` paths.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/dataset"),
                        help="StudentLife dataset root (default: data/dataset)")
    parser.add_argument("--out", type=Path, default=Path("data/weekly.csv"),
                        help="output CSV path (default: data/weekly.csv)")
    return parser.parse_args()


def main() -> None:
    """Build data/weekly.csv from the raw StudentLife files and print a summary."""
    args = parse_args()
    data_dir = args.data_dir if args.data_dir.is_absolute() else REPO_ROOT / args.data_dir
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out

    weekly = build_weekly_table(data_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(out, index=False)
    print(f"\nWrote {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")
    print_summary(weekly)


if __name__ == "__main__":
    main()

"""
Rebuild benchmark summary statistics and charts from existing raw CSV results.

This module does NOT execute GA or MA.
It reads benchmark_raw_runs.csv, validates the existing experiments,
recalculates descriptive statistics, and writes rebuilt outputs into
results/rebuilt/ without overwriting the original results.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RAW_CSV = RESULTS_DIR / "benchmark_raw_runs.csv"
OUTPUT_DIR = RESULTS_DIR / "rebuilt"

EXPECTED_INSTANCES = {
    "Socha_Small_100": 100,
    "BUE_Faculty_120": 120,
    "Socha_Medium_400": 400,
    "Socha_Large_400": 400,
}

ALGORITHMS = (
    "Genetic Algorithm (GA)",
    "Memetic Algorithm (MA)",
)

EXPECTED_RUNS_PER_GROUP = 10
EXPECTED_BUDGET = 2000

REQUIRED_COLUMNS = [
    "Algorithm",
    "Instance",
    "Seed",
    "Feasible",
    "Hard_Violations_H",
    "Soft_Penalty_Q",
    "Evaluations_Used",
    "GA_Evaluations",
    "Local_Search_Evaluations",
    "Runtime_Seconds",
    "Runtime_ms",
    "Peak_Memory_MB",
]


SUMMARY_FIELDS = [
    "algorithm",
    "instance",
    "num_sessions",
    "runs",
    "success_rate_pct",

    "mean_h",
    "median_h",
    "std_h",
    "best_h",
    "worst_h",
    "q1_h",
    "q3_h",
    "iqr_h",

    "mean_q",
    "median_q",
    "std_q",
    "best_q",
    "worst_q",
    "q1_q",
    "q3_q",
    "iqr_q",

    "mean_q_feasible",
    "median_q_feasible",
    "std_q_feasible",
    "best_q_feasible",
    "worst_q_feasible",
    "q1_q_feasible",
    "q3_q_feasible",
    "iqr_q_feasible",

    "mean_time_ms",
    "median_time_ms",
    "std_time_ms",
    "best_time_ms",
    "worst_time_ms",
    "q1_time_ms",
    "q3_time_ms",
    "iqr_time_ms",

    "mean_mem_mb",
    "median_mem_mb",
    "std_mem_mb",
    "best_mem_mb",
    "worst_mem_mb",
    "q1_mem_mb",
    "q3_mem_mb",
    "iqr_mem_mb",

    "mean_evaluations",
    "median_evaluations",
    "std_evaluations",
    "best_evaluations",
    "worst_evaluations",
    "q1_evaluations",
    "q3_evaluations",
    "iqr_evaluations",
]


def _quartile(data: Sequence[float], probability: float) -> float:
    """Calculate an inclusive quartile using linear interpolation."""

    if not data:
        return 0.0

    ordered = sorted(float(value) for value in data)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (ordered[upper] - ordered[lower])
    )


def _round_stats(
    values: Sequence[float],
    digits: int = 3,
) -> Dict[str, float]:
    """Calculate descriptive statistics and inclusive quartiles."""

    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "best": 0.0,
            "worst": 0.0,
            "q1": 0.0,
            "q3": 0.0,
            "iqr": 0.0,
        }

    data = [float(value) for value in values]

    q1 = _quartile(data, 0.25)
    q3 = _quartile(data, 0.75)

    return {
        "mean": round(statistics.mean(data), digits),
        "median": round(statistics.median(data), digits),
        "std": round(
            statistics.stdev(data) if len(data) > 1 else 0.0,
            digits,
        ),
        "best": round(min(data), digits),
        "worst": round(max(data), digits),
        "q1": round(q1, digits),
        "q3": round(q3, digits),
        "iqr": round(q3 - q1, digits),
    }


def _parse_bool(value: Any) -> bool:
    """Parse common CSV boolean representations."""

    normalized = str(value).strip().lower()

    if normalized in {"true", "1", "yes"}:
        return True

    if normalized in {"false", "0", "no"}:
        return False

    raise ValueError(f"Invalid boolean value: {value!r}")


def _parse_int(value: Any, column: str) -> int:
    """Parse integer value from a CSV cell with column context."""
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid integer in column {column}: {value!r}"
        ) from exc

    return number


def _parse_float(value: Any, column: str) -> float:
    """Parse finite floating-point value from a CSV cell."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid number in column {column}: {value!r}"
        ) from exc

    if not math.isfinite(number):
        raise ValueError(
            f"Non-finite number in column {column}: {value!r}"
        )

    return number


def _validate_raw_row(
    row: Dict[str, Any],
    row_number: int,
) -> Dict[str, Any]:
    """Parse and validate one raw benchmark record."""

    algorithm = str(row["Algorithm"]).strip()
    instance = str(row["Instance"]).strip()

    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"Row {row_number}: unknown algorithm {algorithm!r}"
        )

    if instance not in EXPECTED_INSTANCES:
        raise ValueError(
            f"Row {row_number}: unknown instance {instance!r}"
        )

    seed = _parse_int(row["Seed"], "Seed")
    feasible = _parse_bool(row["Feasible"])

    hard = _parse_int(row["Hard_Violations_H"], "Hard_Violations_H")
    soft = _parse_float(row["Soft_Penalty_Q"], "Soft_Penalty_Q")

    evaluations = _parse_int(
        row["Evaluations_Used"],
        "Evaluations_Used",
    )

    ga_evaluations = _parse_int(
        row["GA_Evaluations"],
        "GA_Evaluations",
    )

    local_search_evaluations = _parse_int(
        row["Local_Search_Evaluations"],
        "Local_Search_Evaluations",
    )

    runtime_seconds = _parse_float(
        row["Runtime_Seconds"],
        "Runtime_Seconds",
    )

    runtime_ms = _parse_float(
        row["Runtime_ms"],
        "Runtime_ms",
    )

    memory_mb = _parse_float(
        row["Peak_Memory_MB"],
        "Peak_Memory_MB",
    )

    if min(hard, soft, evaluations, ga_evaluations,
           local_search_evaluations, runtime_seconds,
           runtime_ms, memory_mb) < 0:
        raise ValueError(
            f"Row {row_number}: negative metric detected."
        )

    if evaluations != EXPECTED_BUDGET:
        raise ValueError(
            f"Row {row_number}: expected {EXPECTED_BUDGET} "
            f"evaluations, got {evaluations}."
        )

    if ga_evaluations + local_search_evaluations != evaluations:
        raise ValueError(
            f"Row {row_number}: evaluation accounting mismatch."
        )

    if algorithm == ALGORITHMS[0] and local_search_evaluations != 0:
        raise ValueError(
            f"Row {row_number}: GA must not use local search."
        )

    expected_runtime_ms = round(runtime_seconds * 1000, 2)

    if not math.isclose(
        runtime_ms,
        expected_runtime_ms,
        abs_tol=0.011,
    ):
        raise ValueError(
            f"Row {row_number}: Runtime_ms does not match "
            f"Runtime_Seconds."
        )

    if feasible != (hard == 0):
        raise ValueError(
            f"Row {row_number}: Feasible does not match H == 0."
        )

    return {
        "algorithm": algorithm,
        "instance": instance,
        "seed": seed,
        "feasible": feasible,
        "hard": hard,
        "soft": soft,
        "evaluations": evaluations,
        "runtime_ms": runtime_seconds * 1000,
        "memory_mb": memory_mb,
    }


def _read_raw_csv(path: Path) -> List[Dict[str, Any]]:
    """Read and validate the raw benchmark CSV."""

    if not path.exists():
        raise FileNotFoundError(
            f"Raw benchmark CSV was not found: {path}"
        )

    records = []

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("Raw CSV has no header.")

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in reader.fieldnames
        ]

        if missing:
            raise ValueError(
                f"Raw CSV is missing columns: {missing}"
            )

        for row_number, row in enumerate(reader, start=2):
            records.append(
                _validate_raw_row(row, row_number)
            )

    return records


def _validate_complete_benchmark(
    records: List[Dict[str, Any]],
) -> None:
    """Validate run counts, unique seeds, and paired experiments."""

    expected_total = (
        len(EXPECTED_INSTANCES)
        * len(ALGORITHMS)
        * EXPECTED_RUNS_PER_GROUP
    )

    if len(records) != expected_total:
        raise ValueError(
            f"Expected {expected_total} records, "
            f"found {len(records)}."
        )

    grouped = defaultdict(list)

    for record in records:
        key = (record["algorithm"], record["instance"])
        grouped[key].append(record)

    for instance in EXPECTED_INSTANCES:
        ga_records = grouped[(ALGORITHMS[0], instance)]
        ma_records = grouped[(ALGORITHMS[1], instance)]

        if len(ga_records) != EXPECTED_RUNS_PER_GROUP:
            raise ValueError(
                f"{instance}: incorrect GA run count."
            )

        if len(ma_records) != EXPECTED_RUNS_PER_GROUP:
            raise ValueError(
                f"{instance}: incorrect MA run count."
            )

        ga_seeds = [record["seed"] for record in ga_records]
        ma_seeds = [record["seed"] for record in ma_records]

        if len(set(ga_seeds)) != len(ga_seeds):
            raise ValueError(f"{instance}: duplicate GA seeds.")

        if len(set(ma_seeds)) != len(ma_seeds):
            raise ValueError(f"{instance}: duplicate MA seeds.")

        if set(ga_seeds) != set(ma_seeds):
            raise ValueError(
                f"{instance}: GA and MA seeds are not paired."
            )

    print(f"Validated records: {len(records)}")
    print("All instances have 10 GA runs and 10 MA runs.")
    print("All GA and MA runs have matching paired seeds.")
    print("Evaluation budgets and accounting are valid.")


def _summarize_group(
    algorithm: str,
    instance: str,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Calculate all summary statistics for one algorithm-instance pair."""

    hard_values = [record["hard"] for record in records]
    soft_values = [record["soft"] for record in records]

    feasible_soft_values = [
        record["soft"]
        for record in records
        if record["feasible"]
    ]

    time_values = [record["runtime_ms"] for record in records]
    memory_values = [record["memory_mb"] for record in records]
    evaluation_values = [
        record["evaluations"]
        for record in records
    ]

    hard_stats = _round_stats(hard_values, 3)
    soft_stats = _round_stats(soft_values, 3)
    feasible_soft_stats = (
        _round_stats(feasible_soft_values, 3)
        if feasible_soft_values
        else None
    )

    time_stats = _round_stats(time_values, 2)
    memory_stats = _round_stats(memory_values, 4)
    evaluation_stats = _round_stats(evaluation_values, 2)

    result = {
        "algorithm": algorithm,
        "instance": instance,
        "num_sessions": EXPECTED_INSTANCES[instance],
        "runs": len(records),
        "success_rate_pct": round(
            sum(record["feasible"] for record in records)
            / len(records) * 100,
            2,
        ),
    }

    for prefix, stats in (
        ("h", hard_stats),
        ("q", soft_stats),
        ("time_ms", time_stats),
        ("mem_mb", memory_stats),
        ("evaluations", evaluation_stats),
    ):
        result[f"mean_{prefix}"] = stats["mean"]
        result[f"median_{prefix}"] = stats["median"]
        result[f"std_{prefix}"] = stats["std"]
        result[f"best_{prefix}"] = stats["best"]
        result[f"worst_{prefix}"] = stats["worst"]
        result[f"q1_{prefix}"] = stats["q1"]
        result[f"q3_{prefix}"] = stats["q3"]
        result[f"iqr_{prefix}"] = stats["iqr"]

    if feasible_soft_stats is None:
        for metric in (
            "mean",
            "median",
            "std",
            "best",
            "worst",
            "q1",
            "q3",
            "iqr",
        ):
            result[f"{metric}_q_feasible"] = None
    else:
        for metric, value in feasible_soft_stats.items():
            result[f"{metric}_q_feasible"] = value

    return result


def _build_summary(
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Aggregate validated raw records into per-algorithm summary rows."""
    grouped = defaultdict(list)

    for record in records:
        grouped[
            (record["algorithm"], record["instance"])
        ].append(record)

    summary = []

    for instance in EXPECTED_INSTANCES:
        for algorithm in ALGORITHMS:
            summary.append(
                _summarize_group(
                    algorithm,
                    instance,
                    grouped[(algorithm, instance)],
                )
            )

    return summary


def _write_summary_csv(
    summary: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Write rebuilt summary statistics to CSV."""
    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=SUMMARY_FIELDS,
        )

        writer.writeheader()
        writer.writerows(summary)


def _write_svg_chart(
    summary: List[Dict[str, Any]],
    metric: str,
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    """Write a simple SVG comparison chart for GA and MA."""

    width = 900
    height = 520

    left = 100
    right = 40
    top = 80
    bottom = 100

    plot_width = width - left - right
    plot_height = height - top - bottom

    instances = list(EXPECTED_INSTANCES.keys())

    values = [
        float(row[metric])
        for row in summary
        if row[metric] is not None
    ]

    maximum = max(values, default=1.0)

    if maximum <= 0:
        maximum = 1.0

    maximum *= 1.15

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="35" text-anchor="middle" '
        f'font-size="22" font-family="Arial">{title}</text>',
    ]

    # Horizontal grid lines and y-axis labels.
    for index in range(6):
        value = maximum * index / 5
        y = top + plot_height - (plot_height * index / 5)

        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" '
            f'x2="{width - right}" y2="{y:.2f}" '
            f'stroke="#dddddd"/>'
        )

        parts.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" '
            f'text-anchor="end" font-size="12" '
            f'font-family="Arial">{value:.2f}</text>'
        )

    parts.append(
        f'<text x="25" y="{height / 2}" '
        f'transform="rotate(-90 25 {height / 2})" '
        f'text-anchor="middle" font-size="14" '
        f'font-family="Arial">{y_label}</text>'
    )

    x_positions = [
        left + plot_width * (index + 0.5) / len(instances)
        for index in range(len(instances))
    ]

    for x, instance in zip(x_positions, instances):
        label = instance.replace("_", " ")

        parts.append(
            f'<text x="{x:.2f}" y="{height - 55}" '
            f'text-anchor="middle" font-size="12" '
            f'font-family="Arial">{label}</text>'
        )

    # Separate GA and MA series.
    series = [
        (ALGORITHMS[0], "#2563eb", -12),
        (ALGORITHMS[1], "#dc2626", 12),
    ]

    for algorithm, stroke, offset in series:
        points = []

        for index, instance in enumerate(instances):
            matching = next(
                row for row in summary
                if row["algorithm"] == algorithm
                and row["instance"] == instance
            )

            value = matching[metric]

            if value is None:
                continue

            x = x_positions[index] + offset
            y = top + plot_height - (
                float(value) / maximum * plot_height
            )

            points.append((x, y))

        if points:
            point_string = " ".join(
                f"{x:.2f},{y:.2f}"
                for x, y in points
            )

            parts.append(
                f'<polyline points="{point_string}" '
                f'fill="none" stroke="{stroke}" '
                f'stroke-width="3"/>'
            )

            for x, y in points:
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" '
                    f'r="5" fill="{stroke}"/>'
                )

    # Legend.
    legend_y = height - 20

    parts.extend([
        f'<line x1="300" y1="{legend_y - 5}" '
        f'x2="330" y2="{legend_y - 5}" '
        f'stroke="#2563eb" stroke-width="3"/>',
        f'<text x="338" y="{legend_y}" '
        f'font-size="13" font-family="Arial">GA</text>',
        f'<line x1="440" y1="{legend_y - 5}" '
        f'x2="470" y2="{legend_y - 5}" '
        f'stroke="#dc2626" stroke-width="3"/>',
        f'<text x="478" y="{legend_y}" '
        f'font-size="13" font-family="Arial">MA</text>',
        "</svg>",
    ])

    output_path.write_text(
        "\n".join(parts),
        encoding="utf-8",
    )


def rebuild_summary_from_raw_csv(
    raw_csv_path: Path = RAW_CSV,
    output_dir: Path = OUTPUT_DIR,
) -> List[Dict[str, Any]]:
    """Rebuild summary CSV and charts without rerunning experiments."""

    print("Reading existing raw benchmark results...")

    records = _read_raw_csv(raw_csv_path)

    print("Validating benchmark completeness...")

    _validate_complete_benchmark(records)

    print("Calculating descriptive statistics...")

    summary = _build_summary(records)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = output_dir / "benchmark_summary.csv"

    _write_summary_csv(summary, summary_path)

    print(f"Summary saved: {summary_path}")

    charts = [
        (
            "mean_h",
            "Hard Violations vs. Problem Instance",
            "Mean Hard Violations",
            "chart_hard_violations_vs_size.svg",
        ),
        (
            "mean_q",
            "Solution Quality vs. Problem Instance",
            "Mean Soft Penalty",
            "chart_quality_vs_size.svg",
        ),
        (
            "mean_time_ms",
            "Runtime vs. Problem Instance",
            "Mean Runtime (ms)",
            "chart_runtime_vs_size.svg",
        ),
        (
            "mean_mem_mb",
            "Memory vs. Problem Instance",
            "Mean Peak Traced Python Memory (MB)",
            "chart_memory_vs_size.svg",
        ),
        (
            "success_rate_pct",
            "Feasibility Rate vs. Problem Instance",
            "Feasibility Rate (%)",
            "chart_feasibility_vs_size.svg",
        ),
    ]

    print("Generating comparison charts...")

    for metric, title, y_label, filename in charts:
        chart_path = output_dir / filename

        _write_svg_chart(
            summary,
            metric,
            title,
            y_label,
            chart_path,
        )

        print(f"Chart saved: {chart_path}")

    print("\nRebuilding completed successfully.")
    print("No GA or MA experiments were executed.")
    print("Original raw and summary files were not modified.")

    return summary


if __name__ == "__main__":
    rebuild_summary_from_raw_csv()
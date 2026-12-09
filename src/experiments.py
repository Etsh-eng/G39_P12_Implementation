
"""
Automated experimental benchmark suite for GA vs. Memetic Algorithm (MA).

Executes controlled experiments across multiple problem scales with:
- At least 10 independent paired-seed runs per algorithm and instance.
- Identical random seed pairs and evaluation budgets for GA and MA.
- Alternating execution order to reduce systematic order bias.
- Validation of seeds, evaluation budgets, and evaluation accounting.
- Descriptive statistics for solution quality, feasibility, runtime,
  memory consumption, and evaluation counts.
- Quartile statistics (Q1, Q3, and IQR).
- Raw and aggregated CSV exports.
- Vector SVG comparison charts.
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .dataset_generator import (
    generate_bue_faculty,
    generate_socha_large,
    generate_socha_medium,
    generate_socha_small,
)
from .exporter import export_comparison_csv
from .ga import GAConfig, run_ga
from .ma import MAConfig, run_ma
from .models import OptimizationResult, ProblemInstance


def _mean(values: Sequence[float]) -> float:
    """Return arithmetic mean of numeric values, or 0.0 when empty."""
    return statistics.mean(values) if values else 0.0


def _median(values: Sequence[float]) -> float:
    """Return median of numeric values, or 0.0 when empty."""
    return statistics.median(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    """Return sample standard deviation, or 0.0 when fewer than 2 values."""
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _round_stats(
    values: Sequence[float],
    digits: int = 3,
) -> Dict[str, float]:
    """
    Return descriptive statistics including inclusive quartiles.

    Quartiles are calculated using linear interpolation:
    Q1 = 25th percentile
    Q3 = 75th percentile
    IQR = Q3 - Q1
    """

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

    sorted_values = sorted(float(value) for value in values)

    def percentile(data: Sequence[float], p: float) -> float:
        """Calculate an inclusive linearly interpolated percentile."""

        if len(data) == 1:
            return data[0]

        position = (len(data) - 1) * p

        lower_index = math.floor(position)
        upper_index = math.ceil(position)

        if lower_index == upper_index:
            return data[lower_index]

        fraction = position - lower_index

        return (
            data[lower_index] * (1.0 - fraction)
            + data[upper_index] * fraction
        )

    q1 = percentile(sorted_values, 0.25)
    q3 = percentile(sorted_values, 0.75)

    return {
        "mean": round(_mean(values), digits),
        "median": round(_median(values), digits),
        "std": round(_std(values), digits),
        "best": round(min(values), digits),
        "worst": round(max(values), digits),
        "q1": round(q1, digits),
        "q3": round(q3, digits),
        "iqr": round(q3 - q1, digits),
    }


def _validate_run_result(
    result: OptimizationResult,
    expected_algorithm: str,
    expected_instance: str,
    expected_seed: int,
    max_evaluations: int,
) -> None:
    """Validate one optimization result before accepting it."""

    algorithm_aliases = {
        "GA": {"GA", "Genetic Algorithm (GA)"},
        "MA": {"MA", "Memetic Algorithm (MA)"},
    }

    accepted_names = algorithm_aliases.get(
        expected_algorithm,
        {expected_algorithm},
    )

    if result.algorithm not in accepted_names:
        raise ValueError(
            f"Expected algorithm {expected_algorithm}, "
            f"received {result.algorithm!r}."
        )

    if result.instance_name != expected_instance:
        raise ValueError(
            f"Expected instance {expected_instance!r}, "
            f"received {result.instance_name!r}."
        )

    if result.seed != expected_seed:
        raise ValueError(
            f"{expected_algorithm} returned seed {result.seed!r}; "
            f"expected {expected_seed}."
        )

    if (
        isinstance(result.evaluations_used, bool)
        or not isinstance(result.evaluations_used, int)
        or result.evaluations_used < 0
    ):
        raise ValueError(
            f"{expected_algorithm} returned an invalid evaluation count."
        )

    if result.evaluations_used > max_evaluations:
        raise ValueError(
            f"{expected_algorithm} exceeded the evaluation budget: "
            f"{result.evaluations_used}/{max_evaluations}."
        )

    ga_count = result.ga_evaluations
    ls_count = result.local_search_evaluations

    for name, count in (
        ("GA evaluations", ga_count),
        ("Local search evaluations", ls_count),
    ):
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError(
                f"{expected_algorithm} returned invalid {name}."
            )

    if ga_count + ls_count != result.evaluations_used:
        raise ValueError(
            f"{expected_algorithm} evaluation accounting mismatch: "
            f"GA={ga_count}, LS={ls_count}, "
            f"Total={result.evaluations_used}."
        )

    if expected_algorithm == "GA" and ls_count != 0:
        raise ValueError(
            "GA must not report local search evaluations."
        )

    evaluation = result.best_evaluation

    if (
        isinstance(evaluation.hard_violations, bool)
        or not isinstance(evaluation.hard_violations, int)
        or evaluation.hard_violations < 0
    ):
        raise ValueError(
            f"{expected_algorithm} returned invalid hard violations."
        )

    if not math.isfinite(float(evaluation.soft_penalty)):
        raise ValueError(
            f"{expected_algorithm} returned a non-finite soft penalty."
        )

    if evaluation.soft_penalty < 0:
        raise ValueError(
            f"{expected_algorithm} returned a negative soft penalty."
        )

    if evaluation.is_feasible != (evaluation.hard_violations == 0):
        raise ValueError(
            f"{expected_algorithm} returned inconsistent feasibility data."
        )

    if not math.isfinite(float(result.runtime_seconds)):
        raise ValueError(
            f"{expected_algorithm} returned invalid runtime."
        )

    if not math.isfinite(float(result.peak_memory_mb)):
        raise ValueError(
            f"{expected_algorithm} returned invalid memory usage."
        )

    if result.runtime_seconds < 0 or result.peak_memory_mb < 0:
        raise ValueError(
            f"{expected_algorithm} returned negative runtime or memory."
        )


def _validate_paired_results(
    ga_result: OptimizationResult,
    ma_result: OptimizationResult,
    expected_seed: int,
    expected_instance: str,
    max_evaluations: int,
) -> None:
    """Validate a paired GA/MA experiment."""

    _validate_run_result(
        ga_result,
        expected_algorithm="GA",
        expected_instance=expected_instance,
        expected_seed=expected_seed,
        max_evaluations=max_evaluations,
    )

    _validate_run_result(
        ma_result,
        expected_algorithm="MA",
        expected_instance=expected_instance,
        expected_seed=expected_seed,
        max_evaluations=max_evaluations,
    )

    if ga_result.seed != ma_result.seed:
        raise ValueError(
            "Paired GA and MA runs must use identical seeds."
        )


def summarize_runs(
    runs: List[OptimizationResult],
) -> Dict[str, Any]:
    """
    Compute descriptive statistics over repeated runs of one algorithm
    on one problem instance.

    Overall Q statistics use ALL runs.
    Feasible-only Q statistics are reported separately.

    All numerical metrics include:
    Mean, Median, Standard Deviation, Best, Worst, Q1, Q3, and IQR.
    """

    if not runs:
        raise ValueError("Cannot summarize an empty list of runs.")

    first = runs[0]

    if any(r.algorithm != first.algorithm for r in runs):
        raise ValueError("All runs must belong to the same algorithm.")

    if any(r.instance_name != first.instance_name for r in runs):
        raise ValueError("All runs must belong to the same instance.")

    hard_values = [
        float(r.best_evaluation.hard_violations)
        for r in runs
    ]

    q_values = [
        float(r.best_evaluation.soft_penalty)
        for r in runs
    ]

    feasible_q = [
        float(r.best_evaluation.soft_penalty)
        for r in runs
        if r.best_evaluation.is_feasible
    ]

    times_ms = [
        float(r.runtime_seconds) * 1000.0
        for r in runs
    ]

    memory_values = [
        float(r.peak_memory_mb)
        for r in runs
    ]

    evaluations = [
        float(r.evaluations_used)
        for r in runs
    ]

    success_rate = 100.0 * len(feasible_q) / len(runs)

    q_stats = _round_stats(q_values, 3)
    feasible_q_stats = _round_stats(feasible_q, 3)
    hard_stats = _round_stats(hard_values, 3)
    time_stats = _round_stats(times_ms, 2)
    memory_stats = _round_stats(memory_values, 4)
    evaluation_stats = _round_stats(evaluations, 2)

    return {
        "algorithm": first.algorithm,
        "instance": first.instance_name,
        "num_sessions": len(first.best_chromosome),
        "runs": len(runs),

        "success_rate_pct": round(success_rate, 2),

        # Hard constraint violations (H)
        "mean_h": hard_stats["mean"],
        "median_h": hard_stats["median"],
        "std_h": hard_stats["std"],
        "best_h": hard_stats["best"],
        "worst_h": hard_stats["worst"],
        "q1_h": hard_stats["q1"],
        "q3_h": hard_stats["q3"],
        "iqr_h": hard_stats["iqr"],

        # Soft penalty (Q) - all runs
        "mean_q": q_stats["mean"],
        "median_q": q_stats["median"],
        "std_q": q_stats["std"],
        "best_q": q_stats["best"],
        "worst_q": q_stats["worst"],
        "q1_q": q_stats["q1"],
        "q3_q": q_stats["q3"],
        "iqr_q": q_stats["iqr"],

        # Soft penalty (Q) - feasible runs only
        "mean_q_feasible": (
            feasible_q_stats["mean"] if feasible_q else None
        ),
        "median_q_feasible": (
            feasible_q_stats["median"] if feasible_q else None
        ),
        "std_q_feasible": (
            feasible_q_stats["std"] if feasible_q else None
        ),
        "best_q_feasible": (
            feasible_q_stats["best"] if feasible_q else None
        ),
        "worst_q_feasible": (
            feasible_q_stats["worst"] if feasible_q else None
        ),
        "q1_q_feasible": (
            feasible_q_stats["q1"] if feasible_q else None
        ),
        "q3_q_feasible": (
            feasible_q_stats["q3"] if feasible_q else None
        ),
        "iqr_q_feasible": (
            feasible_q_stats["iqr"] if feasible_q else None
        ),

        # Runtime (milliseconds)
        "mean_time_ms": time_stats["mean"],
        "median_time_ms": time_stats["median"],
        "std_time_ms": time_stats["std"],
        "best_time_ms": time_stats["best"],
        "worst_time_ms": time_stats["worst"],
        "q1_time_ms": time_stats["q1"],
        "q3_time_ms": time_stats["q3"],
        "iqr_time_ms": time_stats["iqr"],

        # Peak traced Python memory (MB)
        "mean_mem_mb": memory_stats["mean"],
        "median_mem_mb": memory_stats["median"],
        "std_mem_mb": memory_stats["std"],
        "best_mem_mb": memory_stats["best"],
        "worst_mem_mb": memory_stats["worst"],
        "q1_mem_mb": memory_stats["q1"],
        "q3_mem_mb": memory_stats["q3"],
        "iqr_mem_mb": memory_stats["iqr"],

        # Evaluation counts
        "mean_evaluations": evaluation_stats["mean"],
        "median_evaluations": evaluation_stats["median"],
        "std_evaluations": evaluation_stats["std"],
        "best_evaluations": evaluation_stats["best"],
        "worst_evaluations": evaluation_stats["worst"],
        "q1_evaluations": evaluation_stats["q1"],
        "q3_evaluations": evaluation_stats["q3"],
        "iqr_evaluations": evaluation_stats["iqr"],
    }


def _validate_benchmark_config(
    num_runs: int,
    population_size: int,
    max_evaluations: int,
    crossover_rate: float,
    mutation_rate: float,
    local_search_depth: int,
) -> None:
    """Validate benchmark configuration before running experiments."""

    integer_values = {
        "num_runs": num_runs,
        "population_size": population_size,
        "max_evaluations": max_evaluations,
        "local_search_depth": local_search_depth,
    }

    for name, value in integer_values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    if num_runs < 10:
        raise ValueError(
            "The benchmark requires at least 10 independent runs."
        )

    if population_size < 2:
        raise ValueError("Population size must be at least 2.")

    if max_evaluations < population_size:
        raise ValueError(
            "Maximum evaluations must be at least population size."
        )

    for name, value in (
        ("Crossover rate", crossover_rate),
        ("Mutation rate", mutation_rate),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(
                f"{name} must be a finite number between 0 and 1."
            )

    if local_search_depth < 0:
        raise ValueError("Local search depth cannot be negative.")


def _write_svg_line_chart(
    output_path: Path,
    title: str,
    y_label: str,
    x_labels: List[str],
    ga_values: List[float],
    ma_values: List[float],
) -> None:
    """Generate a vector SVG comparison chart without external dependencies."""

    if not (
        len(x_labels) == len(ga_values) == len(ma_values)
    ):
        raise ValueError(
            "Chart labels and data series must have equal lengths."
        )

    if not x_labels:
        raise ValueError("Cannot generate a chart without data.")

    if any(
        not math.isfinite(float(value))
        for value in ga_values + ma_values
    ):
        raise ValueError("Chart values must be finite numbers.")

    if any(value < 0 for value in ga_values + ma_values):
        raise ValueError("Chart values cannot be negative.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 760, 420
    pad_l, pad_r, pad_t, pad_b = 80, 40, 55, 70

    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_y = max(ga_values + ma_values + [1e-6]) * 1.15
    n = len(x_labels)

    def point_xy(
        idx: int,
        val: float,
    ) -> tuple[float, float]:
        """Convert data index and metric value into SVG coordinates."""
        x = (
            pad_l + (idx / (n - 1)) * plot_w
            if n > 1
            else pad_l + plot_w / 2
        )

        y = pad_t + plot_h - (val / max_y) * plot_h

        return round(x, 1), round(y, 1)

    ga_pts = [
        point_xy(i, value)
        for i, value in enumerate(ga_values)
    ]

    ma_pts = [
        point_xy(i, value)
        for i, value in enumerate(ma_values)
    ]

    ga_poly = " ".join(
        f"{x},{y}" for x, y in ga_pts
    )

    ma_poly = " ".join(
        f"{x},{y}" for x, y in ma_pts
    )

    grid_lines = []

    for step in range(6):
        value = (max_y * step) / 5.0

        y = round(
            pad_t + plot_h - (step / 5.0) * plot_h,
            1,
        )

        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y}" '
            f'x2="{pad_l + plot_w}" y2="{y}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 10}" y="{y + 4}" '
            f'text-anchor="end" font-size="11" '
            f'fill="#475569">{value:.1f}</text>'
        )

    safe_title = (
        title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    safe_y_label = (
        y_label.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    safe_labels = [
        label.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        for label in x_labels
    ]

    x_ticks = []

    for i, label in enumerate(safe_labels):
        x, _ = point_xy(i, 0)

        x_ticks.append(
            f'<text x="{x}" y="{pad_t + plot_h + 22}" '
            f'text-anchor="middle" font-size="11" '
            f'fill="#1e293b">{label}</text>'
        )

    ga_dots = "".join(
        (
            f'<circle cx="{x}" cy="{y}" r="4.5" fill="#2563eb"/>'
            f'<text x="{x}" y="{y - 10}" '
            f'text-anchor="middle" font-size="10" '
            f'fill="#1d4ed8">{value:.2f}</text>'
        )
        for (x, y), value in zip(ga_pts, ga_values)
    )

    ma_dots = "".join(
        (
            f'<circle cx="{x}" cy="{y}" r="4.5" fill="#dc2626"/>'
            f'<text x="{x}" y="{y + 16}" '
            f'text-anchor="middle" font-size="10" '
            f'fill="#b91c1c">{value:.2f}</text>'
        )
        for (x, y), value in zip(ma_pts, ma_values)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"
width="{width}" height="{height}"
viewBox="0 0 {width} {height}">

<rect width="100%" height="100%" fill="#ffffff"/>

<text x="{width // 2}" y="28"
text-anchor="middle" font-family="Arial"
font-size="16" font-weight="bold"
fill="#0f172a">{safe_title}</text>

{''.join(grid_lines)}

<line x1="{pad_l}" y1="{pad_t}"
x2="{pad_l}" y2="{pad_t + plot_h}"
stroke="#334155" stroke-width="1.5"/>

<line x1="{pad_l}" y1="{pad_t + plot_h}"
x2="{pad_l + plot_w}" y2="{pad_t + plot_h}"
stroke="#334155" stroke-width="1.5"/>

{''.join(x_ticks)}

<text x="20" y="{pad_t + plot_h // 2}"
transform="rotate(-90 20 {pad_t + plot_h // 2})"
text-anchor="middle" font-family="Arial"
font-size="12" fill="#334155">{safe_y_label}</text>

<polyline fill="none" stroke="#2563eb"
stroke-width="2.5" points="{ga_poly}"/>

<polyline fill="none" stroke="#dc2626"
stroke-width="2.5" points="{ma_poly}"/>

{ga_dots}
{ma_dots}

<rect x="{width - 170}" y="42"
width="12" height="12" fill="#2563eb"/>

<text x="{width - 152}" y="52"
font-family="Arial" font-size="12"
fill="#1e293b">GA</text>

<rect x="{width - 110}" y="42"
width="12" height="12" fill="#dc2626"/>

<text x="{width - 92}" y="52"
font-family="Arial" font-size="12"
fill="#1e293b">MA</text>

</svg>"""

    output_path.write_text(svg, encoding="utf-8")


def generate_hard_violations_chart_from_summary(
    summary_path: Path,
    output_path: Path | None = None,
) -> Path:
    """
    Generate the hard-violations SVG chart from an existing summary CSV.

    This function does not execute GA or MA and does not rerun experiments.
    """

    summary_path = Path(summary_path)

    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Benchmark summary file was not found: {summary_path}"
        )

    if output_path is None:
        output_path = (
            summary_path.parent
            / "chart_hard_violations_vs_size.svg"
        )
    else:
        output_path = Path(output_path)

    expected_instances = [
        "Socha_Small_100",
        "BUE_Faculty_120",
        "Socha_Medium_400",
        "Socha_Large_400",
    ]

    algorithm_names = {
        "GA": "Genetic Algorithm (GA)",
        "MA": "Memetic Algorithm (MA)",
    }

    with summary_path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        reader = csv.DictReader(handle)

        required_columns = {
            "algorithm",
            "instance",
            "mean_h",
        }

        if not reader.fieldnames or not required_columns.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "The summary CSV is missing required columns: "
                "algorithm, instance, mean_h."
            )

        rows = list(reader)

    indexed_rows = {}

    for row in rows:
        key = (row["instance"], row["algorithm"])

        if key in indexed_rows:
            raise ValueError(
                f"Duplicate summary row found for {key}."
            )

        indexed_rows[key] = row

    ga_values = []
    ma_values = []

    for instance in expected_instances:
        for algorithm in ("GA", "MA"):
            key = (instance, algorithm_names[algorithm])

            if key not in indexed_rows:
                raise ValueError(
                    f"Missing summary data for {key}."
                )

            try:
                value = float(indexed_rows[key]["mean_h"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid mean_h value for {key}."
                ) from exc

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Invalid hard-violation mean for {key}."
                )

            if algorithm == "GA":
                ga_values.append(value)
            else:
                ma_values.append(value)

    _write_svg_line_chart(
        output_path,
        "Mean Hard Constraint Violations (H) vs. Problem Instance",
        "Mean Hard Violations (Lower is Better)",
        expected_instances,
        ga_values,
        ma_values,
    )

    return output_path


def run_benchmark_suite(
    output_dir: Path,
    num_runs: int = 10,
    population_size: int = 30,
    max_evaluations: int = 2000,
    crossover_rate: float = 0.80,
    mutation_rate: float = 0.05,
    local_search_depth: int = 5,
    base_seed: int = 1000,
) -> List[Dict[str, Any]]:
    """
    Execute the multi-scale benchmark suite.

    Instances:
        1. Socha Small
        2. BUE Faculty
        3. Socha Medium
        4. Socha Large

    Each instance receives paired-seed GA and MA experiments.
    Execution order alternates between runs.
    """

    _validate_benchmark_config(
        num_runs=num_runs,
        population_size=population_size,
        max_evaluations=max_evaluations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        local_search_depth=local_search_depth,
    )

    if (
        isinstance(base_seed, bool)
        or not isinstance(base_seed, int)
        or base_seed < 0
    ):
        raise ValueError("Base seed must be a non-negative integer.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    instances: List[ProblemInstance] = [
        generate_socha_small(),
        generate_bue_faculty(),
        generate_socha_medium(),
        generate_socha_large(),
    ]

    if len(instances) != 4:
        raise ValueError(
            "The benchmark suite must contain exactly four instances."
        )

    instance_names = [inst.name for inst in instances]

    if len(set(instance_names)) != len(instance_names):
        raise ValueError(
            "Benchmark instance names must be unique."
        )

    all_raw_results: List[OptimizationResult] = []
    summary_rows: List[Dict[str, Any]] = []

    chart_data: Dict[str, Dict[str, List[float]]] = {
        "runtime": {"GA": [], "MA": []},
        "memory": {"GA": [], "MA": []},
        "quality": {"GA": [], "MA": []},
        "hard_violations": {"GA": [], "MA": []},
        "feasibility": {"GA": [], "MA": []},
    }

    labels: List[str] = []

    for inst in instances:

        print(
            f"=== Running {num_runs} paired runs on "
            f"{inst.name} (|S|={len(inst.sessions)}) ==="
        )

        ga_runs: List[OptimizationResult] = []
        ma_runs: List[OptimizationResult] = []

        for r_idx in range(num_runs):

            seed = base_seed + r_idx

            print(
                f"  Run {r_idx + 1}/{num_runs} | Seed: {seed}"
            )

            ga_config = GAConfig(
                population_size=population_size,
                max_evaluations=max_evaluations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                seed=seed,
            )

            ma_config = MAConfig(
                population_size=population_size,
                max_evaluations=max_evaluations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                local_search_depth=local_search_depth,
                seed=seed,
            )

            # Alternate execution order to reduce systematic order bias.
            if r_idx % 2 == 0:
                ga_res = run_ga(inst, ga_config)
                ma_res = run_ma(inst, ma_config)
            else:
                ma_res = run_ma(inst, ma_config)
                ga_res = run_ga(inst, ga_config)

            # Validate both results before accepting the pair.
            _validate_paired_results(
                ga_result=ga_res,
                ma_result=ma_res,
                expected_seed=seed,
                expected_instance=inst.name,
                max_evaluations=max_evaluations,
            )

            ga_runs.append(ga_res)
            ma_runs.append(ma_res)

            # Keep the exported raw results in consistent GA/MA order.
            all_raw_results.extend([ga_res, ma_res])

            print(
                f"    GA: {ga_res.evaluations_used} evaluations | "
                f"Score: {ga_res.best_evaluation.score}"
            )

            print(
                f"    MA: {ma_res.evaluations_used} evaluations "
                f"(GA={ma_res.ga_evaluations}, "
                f"LS={ma_res.local_search_evaluations}) | "
                f"Score: {ma_res.best_evaluation.score}"
            )

        ga_summary = summarize_runs(ga_runs)
        ma_summary = summarize_runs(ma_runs)

        summary_rows.extend([ga_summary, ma_summary])

        labels.append(inst.name)

        chart_data["runtime"]["GA"].append(
            ga_summary["mean_time_ms"]
        )
        chart_data["runtime"]["MA"].append(
            ma_summary["mean_time_ms"]
        )

        chart_data["memory"]["GA"].append(
            ga_summary["mean_mem_mb"]
        )
        chart_data["memory"]["MA"].append(
            ma_summary["mean_mem_mb"]
        )

        chart_data["quality"]["GA"].append(
            ga_summary["mean_q"]
        )
        chart_data["quality"]["MA"].append(
            ma_summary["mean_q"]
        )

        chart_data["hard_violations"]["GA"].append(
            ga_summary["mean_h"]
        )
        chart_data["hard_violations"]["MA"].append(
            ma_summary["mean_h"]
        )

        chart_data["feasibility"]["GA"].append(
            ga_summary["success_rate_pct"]
        )
        chart_data["feasibility"]["MA"].append(
            ma_summary["success_rate_pct"]
        )

        print("  GA:", ga_summary)
        print("  MA:", ma_summary)

    # Validate all results before exporting any benchmark files.
    expected_result_count = len(instances) * num_runs * 2

    if len(all_raw_results) != expected_result_count:
        raise RuntimeError(
            "Unexpected number of raw benchmark results: "
            f"{len(all_raw_results)} instead of {expected_result_count}."
        )

    # Export individual experimental runs.
    export_comparison_csv(
        all_raw_results,
        output_dir / "benchmark_raw_runs.csv",
    )

    # Export aggregated statistics.
    summary_path = output_dir / "benchmark_summary.csv"

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        fieldnames = list(summary_rows[0].keys())

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    # Generate comparison charts.
    _write_svg_line_chart(
        output_dir / "chart_runtime_vs_size.svg",
        "Execution Time vs. Problem Instance (GA vs. MA)",
        "Mean Time (ms)",
        labels,
        chart_data["runtime"]["GA"],
        chart_data["runtime"]["MA"],
    )

    _write_svg_line_chart(
        output_dir / "chart_memory_vs_size.svg",
        "Peak Memory vs. Problem Instance (GA vs. MA)",
        "Mean Peak Memory (MB)",
        labels,
        chart_data["memory"]["GA"],
        chart_data["memory"]["MA"],
    )

    _write_svg_line_chart(
        output_dir / "chart_quality_vs_size.svg",
        "Solution Quality Q(X) vs. Problem Instance",
        "Mean Soft Penalty Q(X) - Lower is Better",
        labels,
        chart_data["quality"]["GA"],
        chart_data["quality"]["MA"],
    )

    _write_svg_line_chart(
        output_dir / "chart_hard_violations_vs_size.svg",
        "Mean Hard Constraint Violations (H) vs. Problem Instance",
        "Mean Hard Violations (Lower is Better)",
        labels,
        chart_data["hard_violations"]["GA"],
        chart_data["hard_violations"]["MA"],
    )

    _write_svg_line_chart(
        output_dir / "chart_feasibility_vs_size.svg",
        "Feasibility Success Rate vs. Problem Instance",
        "Feasibility Rate (%)",
        labels,
        chart_data["feasibility"]["GA"],
        chart_data["feasibility"]["MA"],
    )

    print(
        f"Benchmark completed. "
        f"Saved outputs to: {output_dir.resolve()}"
    )

    return summary_rows

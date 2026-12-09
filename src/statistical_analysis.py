"""
Paired statistical analysis for Genetic Algorithm (GA)
and Memetic Algorithm (MA).

Uses:
- Wilcoxon Signed-Rank Test
- Matched-pairs rank-biserial effect size
- Holm correction for multiple comparisons

Reads existing raw benchmark data only.
Does not execute GA or MA.
Does not modify original benchmark files.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

from scipy.stats import rankdata, wilcoxon


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = PROJECT_ROOT / "results" / "benchmark_raw_runs.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "rebuilt"

OUTPUT_FILE = OUTPUT_DIR / "statistical_tests.csv"

ALGORITHMS = {
    "GA": "Genetic Algorithm (GA)",
    "MA": "Memetic Algorithm (MA)",
}

METRICS = {
    "Hard Violations": "Hard_Violations_H",
    "Soft Penalty": "Soft_Penalty_Q",
    "Runtime (ms)": "Runtime_ms",
    "Peak Traced Memory (MB)": "Peak_Memory_MB",
}

ALPHA = 0.05


# ---------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------

def load_raw_data() -> List[dict]:
    """Load and validate the 80-row paired raw benchmark CSV."""
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw benchmark file not found: {RAW_FILE}"
        )

    with RAW_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {
            "Algorithm",
            "Instance",
            "Seed",
            *METRICS.values(),
        }

        missing = required_columns - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        rows = list(reader)

    if len(rows) != 80:
        raise ValueError(
            f"Expected 80 raw runs, found {len(rows)}."
        )

    return rows


def organize_paired_data(
    rows: List[dict],
) -> Dict[str, Dict[str, Dict[int, dict]]]:
    """Group raw records by instance, algorithm label, and paired seed."""

    data = {}

    for row in rows:
        algorithm = row["Algorithm"]
        instance = row["Instance"]
        seed = int(row["Seed"])

        if algorithm not in ALGORITHMS.values():
            raise ValueError(
                f"Unexpected algorithm: {algorithm}"
            )

        data.setdefault(instance, {})
        data[instance].setdefault(algorithm, {})

        if seed in data[instance][algorithm]:
            raise ValueError(
                f"Duplicate run: {instance}, {algorithm}, seed {seed}"
            )

        data[instance][algorithm][seed] = row

    for instance, algorithms in data.items():

        if set(algorithms) != set(ALGORITHMS.values()):
            raise ValueError(
                f"Missing algorithm for instance: {instance}"
            )

        ga_seeds = set(
            algorithms[ALGORITHMS["GA"]].keys()
        )

        ma_seeds = set(
            algorithms[ALGORITHMS["MA"]].keys()
        )

        if len(ga_seeds) != 10 or len(ma_seeds) != 10:
            raise ValueError(
                f"Expected 10 runs per algorithm for {instance}."
            )

        if ga_seeds != ma_seeds:
            raise ValueError(
                f"Unmatched seeds for instance: {instance}"
            )

    return data


# ---------------------------------------------------------
# Effect size
# ---------------------------------------------------------

def matched_pairs_rank_biserial(
    differences: List[float],
) -> float:

    """
    Calculate matched-pairs rank-biserial correlation.

    Differences are MA - GA.

    Positive effect:
        MA has higher values, so GA performs better
        for metrics where lower is better.

    Negative effect:
        MA has lower values, so MA performs better.
    """

    nonzero = [
        difference
        for difference in differences
        if difference != 0
    ]

    if not nonzero:
        return 0.0

    ranks = rankdata(
        [abs(value) for value in nonzero],
        method="average",
    )

    positive_rank_sum = sum(
        rank
        for value, rank in zip(nonzero, ranks)
        if value > 0
    )

    negative_rank_sum = sum(
        rank
        for value, rank in zip(nonzero, ranks)
        if value < 0
    )

    total_rank_sum = positive_rank_sum + negative_rank_sum

    if total_rank_sum == 0:
        return 0.0

    return (
        positive_rank_sum - negative_rank_sum
    ) / total_rank_sum


# ---------------------------------------------------------
# Wilcoxon paired tests
# ---------------------------------------------------------

def run_wilcoxon(
    ga_values: List[float],
    ma_values: List[float],
) -> Tuple[float, float, int, float]:
    """Run two-sided paired Wilcoxon signed-rank test and compute r_rb."""

    differences = [
        ma - ga
        for ga, ma in zip(ga_values, ma_values)
    ]

    zero_differences = sum(
        difference == 0
        for difference in differences
    )

    if all(difference == 0 for difference in differences):
        return 0.0, 1.0, zero_differences, 0.0

    result = wilcoxon(
        ga_values,
        ma_values,
        alternative="two-sided",
        zero_method="wilcox",
        method="auto",
    )

    effect_size = matched_pairs_rank_biserial(
        differences
    )

    return (
        float(result.statistic),
        float(result.pvalue),
        zero_differences,
        effect_size,
    )


# ---------------------------------------------------------
# Holm multiple-comparison correction
# ---------------------------------------------------------

def holm_correction(
    p_values: List[float],
) -> List[float]:

    """
    Holm-Bonferroni step-down adjustment.
    Returns adjusted p-values in original order.
    """

    count = len(p_values)

    indexed = sorted(
        enumerate(p_values),
        key=lambda item: item[1],
    )

    adjusted = [0.0] * count
    running_max = 0.0

    for rank, (original_index, p_value) in enumerate(indexed):
        multiplier = count - rank

        corrected = min(
            1.0,
            multiplier * p_value,
        )

        running_max = max(
            running_max,
            corrected,
        )

        adjusted[original_index] = running_max

    return adjusted


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------

def main() -> None:
    """Execute full statistical analysis pipeline and export CSV summary."""

    print("Loading existing raw benchmark results...")

    rows = load_raw_data()

    print(f"Loaded records: {len(rows)}")

    print("Validating paired experimental data...")

    data = organize_paired_data(rows)

    print(f"Validated instances: {len(data)}")
    print("All instances have 10 paired runs.")
    print("GA and MA seeds match.")

    results = []

    print("\nRunning paired Wilcoxon tests...")

    for instance in sorted(data):

        ga_runs = data[instance][ALGORITHMS["GA"]]
        ma_runs = data[instance][ALGORITHMS["MA"]]

        seeds = sorted(ga_runs)

        for metric_name, column in METRICS.items():

            ga_values = [
                float(ga_runs[seed][column])
                for seed in seeds
            ]

            ma_values = [
                float(ma_runs[seed][column])
                for seed in seeds
            ]

            statistic, p_value, zero_count, effect = (
                run_wilcoxon(
                    ga_values,
                    ma_values,
                )
            )

            mean_ga = sum(ga_values) / len(ga_values)
            mean_ma = sum(ma_values) / len(ma_values)

            mean_difference = mean_ma - mean_ga

            sorted_differences = sorted(
                ma - ga
                for ga, ma in zip(ga_values, ma_values)
            )

            middle = len(sorted_differences) // 2

            median_difference = (
                sorted_differences[middle]
                if len(sorted_differences) % 2 == 1
                else (
                    sorted_differences[middle - 1]
                    + sorted_differences[middle]
                ) / 2
            )

            results.append({
                "Instance": instance,
                "Metric": metric_name,
                "Pairs": len(seeds),
                "Zero_Differences": zero_count,
                "GA_Mean": mean_ga,
                "MA_Mean": mean_ma,
                "Mean_Difference_MA_minus_GA": mean_difference,
                "Median_Difference_MA_minus_GA": median_difference,
                "Wilcoxon_Statistic": statistic,
                "P_Value": p_value,
                "Rank_Biserial_Effect_Size": effect,
            })

    # Apply one Holm correction across all 16 tests.
    adjusted_p_values = holm_correction([
        result["P_Value"]
        for result in results
    ])

    for result, adjusted_p in zip(
        results,
        adjusted_p_values,
    ):
        result["Holm_Adjusted_P_Value"] = adjusted_p

        result["Significant_After_Holm"] = (
            adjusted_p < ALPHA
        )

        if result["Mean_Difference_MA_minus_GA"] > 0:
            result["Mean_Better_Algorithm"] = "GA"
        elif result["Mean_Difference_MA_minus_GA"] < 0:
            result["Mean_Better_Algorithm"] = "MA"
        else:
            result["Mean_Better_Algorithm"] = "Tie"

    # -----------------------------------------------------
    # Export results
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(results[0].keys())

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    # -----------------------------------------------------
    # Console report
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("STATISTICAL ANALYSIS RESULTS")
    print("=" * 75)

    for result in results:

        print(
            f"\nInstance: {result['Instance']}"
            f"\nMetric: {result['Metric']}"
            f"\nGA Mean: {result['GA_Mean']:.4f}"
            f"\nMA Mean: {result['MA_Mean']:.4f}"
            f"\nMean Difference (MA - GA): "
            f"{result['Mean_Difference_MA_minus_GA']:.4f}"
            f"\nWilcoxon p-value: {result['P_Value']:.6f}"
            f"\nHolm-adjusted p-value: "
            f"{result['Holm_Adjusted_P_Value']:.6f}"
            f"\nRank-biserial effect size: "
            f"{result['Rank_Biserial_Effect_Size']:.4f}"
            f"\nSignificant after Holm: "
            f"{result['Significant_After_Holm']}"
            f"\nMean-based better algorithm: "
            f"{result['Mean_Better_Algorithm']}"
        )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print(f"Tests performed: {len(results)}")
    print(f"Significant results after Holm: "
          f"{sum(r['Significant_After_Holm'] for r in results)}")
    print(f"Output saved to: {OUTPUT_FILE}")
    print("No GA or MA experiments were executed.")
    print("Original benchmark files were not modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
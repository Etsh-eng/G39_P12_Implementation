
"""
Export utilities for timetables and experimental comparison metrics.

Supports exporting schedules to CSV, JSON, and color-coded HTML weekly grids,
as well as exporting GA vs MA comparison metrics to CSV.
"""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .models import (
    Chromosome,
    EvaluationResult,
    OptimizationResult,
    ProblemInstance,
)


COURSE_PALETTE = [
    "#DCEEFB", "#E6F4EA", "#FEF7E0", "#FCE8E6",
    "#F3E8FD", "#E0F2F1", "#FFF3E0", "#E8EAF6",
    "#F1F8E9", "#FBE9E7", "#E1F5FE", "#F9FBE7",
]


LOCAL_SEARCH_DIAGNOSTIC_FIELDS = {
    "local_search_calls": "Local_Search_Calls",
    "local_search_steps": "Local_Search_Steps",
    "shift_evaluations": "Shift_Evaluations",
    "swap_evaluations": "Swap_Evaluations",
    "hard_improving_neighbors": "Hard_Improving_Neighbors",
    "soft_only_improving_neighbors": "Soft_Only_Improving_Neighbors",
    "successful_calls": "Successful_Calls",
    "unsuccessful_calls": "Unsuccessful_Calls",
}


COMPARISON_CSV_HEADERS = [
    "Algorithm",
    "Instance",
    "Seed",
    "Feasible",
    "Hard_Violations_H",
    "Soft_Penalty_Q",
    "Student_Gaps",
    "Workload_Variance",
    "Preference_Penalty",
    "Evaluations_Used",
    "GA_Evaluations",
    "Local_Search_Evaluations",
    "Generations_Completed",
    "Local_Search_Calls",
    "Local_Search_Steps",
    "Shift_Evaluations",
    "Swap_Evaluations",
    "Hard_Improving_Neighbors",
    "Soft_Only_Improving_Neighbors",
    "Successful_Calls",
    "Unsuccessful_Calls",
    "Runtime_Seconds",
    "Runtime_ms",
    "Peak_Memory_MB",
]


def _validate_export_data(
    instance: ProblemInstance,
    chromosome: Chromosome,
    evaluation: EvaluationResult,
) -> None:
    """Validate schedule data before exporting it."""

    if len(chromosome) != len(instance.sessions):
        raise ValueError(
            f"Chromosome length ({len(chromosome)}) does not match "
            f"the number of sessions ({len(instance.sessions)})."
        )

    if evaluation.hard_violations < 0:
        raise ValueError("Hard violations cannot be negative.")

    numerical_values = [
        evaluation.soft_penalty,
        evaluation.student_gap_penalty,
        evaluation.workload_variance_penalty,
        evaluation.preference_penalty,
    ]

    if not all(
        math.isfinite(float(value))
        for value in numerical_values
    ):
        raise ValueError("Evaluation metrics must be finite numbers.")

    if any(float(value) < 0 for value in numerical_values):
        raise ValueError("Evaluation penalties cannot be negative.")

    for idx, gene in enumerate(chromosome):
        if not isinstance(gene, (tuple, list)) or len(gene) != 2:
            raise ValueError(
                f"Invalid gene at session index {idx}: {gene!r}"
            )

        ts_id, room_id = gene
        session = instance.sessions[idx]

        if ts_id not in instance.timeslot_by_id:
            raise ValueError(
                f"Unknown timeslot ID '{ts_id}' at session index {idx}."
            )

        if room_id not in instance.room_by_id:
            raise ValueError(
                f"Unknown room ID '{room_id}' at session index {idx}."
            )

        if session.instructor_id not in instance.instructor_by_id:
            raise ValueError(
                f"Unknown instructor ID '{session.instructor_id}' "
                f"for session '{session.id}'."
            )

        if session.group_id not in instance.group_by_id:
            raise ValueError(
                f"Unknown group ID '{session.group_id}' "
                f"for session '{session.id}'."
            )


def _get_evaluation_counts(
    res: OptimizationResult,
) -> tuple[int, int]:
    """Retrieve and validate GA and local-search evaluation counts."""

    ga_count = getattr(
        res,
        "ga_evaluations",
        getattr(res, "ga_evals", 0),
    )

    ls_count = getattr(
        res,
        "local_search_evaluations",
        getattr(res, "local_search_evals", 0),
    )

    for name, value in (
        ("GA evaluations", ga_count),
        ("Local-search evaluations", ls_count),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be a non-negative integer."
            )

    if (
        not isinstance(res.evaluations_used, int)
        or isinstance(res.evaluations_used, bool)
        or res.evaluations_used < 0
    ):
        raise ValueError(
            "Total evaluations must be a non-negative integer."
        )

    if ga_count + ls_count != res.evaluations_used:
        raise ValueError(
            f"Inconsistent evaluation accounting for "
            f"{res.algorithm} on {res.instance_name}: "
            f"GA ({ga_count}) + local search ({ls_count}) "
            f"!= total ({res.evaluations_used})."
        )

    return ga_count, ls_count


def _get_local_search_diagnostics(
    res: OptimizationResult,
) -> Dict[str, int]:
    """
    Retrieve and validate local-search diagnostic counters.

    GA results and older results without diagnostics receive zeros.
    """

    parameters = getattr(res, "parameters", None)

    if parameters is None:
        parameters = {}

    if not isinstance(parameters, dict):
        raise ValueError(
            "Optimization result parameters must be a dictionary."
        )

    raw_diagnostics = parameters.get(
        "local_search_diagnostics",
        {},
    )

    if not isinstance(raw_diagnostics, dict):
        raise ValueError(
            "Local-search diagnostics must be a dictionary."
        )

    diagnostics: Dict[str, int] = {}

    for key in LOCAL_SEARCH_DIAGNOSTIC_FIELDS:
        value = raw_diagnostics.get(key, 0)

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                f"Invalid local-search diagnostic '{key}': {value!r}."
            )

        diagnostics[key] = value

    if (
        diagnostics["successful_calls"]
        + diagnostics["unsuccessful_calls"]
        != diagnostics["local_search_calls"]
    ):
        raise ValueError(
            "Local-search call accounting mismatch: "
            "successful_calls + unsuccessful_calls must equal "
            "local_search_calls."
        )

    ls_evaluations = getattr(
        res,
        "local_search_evaluations",
        getattr(res, "local_search_evals", 0),
    )

    if (
        diagnostics["shift_evaluations"]
        + diagnostics["swap_evaluations"]
        != ls_evaluations
    ):
        raise ValueError(
            "Local-search operator evaluation accounting mismatch: "
            "shift_evaluations + swap_evaluations must equal "
            "local_search_evaluations."
        )

    return diagnostics


def _get_generations_completed(
    res: OptimizationResult,
) -> int:
    """Retrieve the last recorded generation number."""

    history = getattr(res, "history", None)

    if history is None:
        return 0

    if not isinstance(history, (list, tuple)):
        raise ValueError(
            "Optimization result history must be a list or tuple."
        )

    generations = []

    for index, entry in enumerate(history):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Invalid history entry at index {index}: "
                "expected a dictionary."
            )

        generation = entry.get("generation", 0)

        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 0
        ):
            raise ValueError(
                f"Invalid generation number at history index "
                f"{index}: {generation!r}."
            )

        generations.append(generation)

    return max(generations, default=0)


def _validate_optimization_result(
    res: OptimizationResult,
) -> tuple[int, int]:
    """Validate an optimization result before exporting it."""

    if not res.algorithm:
        raise ValueError("Algorithm name cannot be empty.")

    if not res.instance_name:
        raise ValueError("Instance name cannot be empty.")

    if not math.isfinite(float(res.runtime_seconds)):
        raise ValueError("Runtime must be finite.")

    if res.runtime_seconds < 0:
        raise ValueError("Runtime cannot be negative.")

    if not math.isfinite(float(res.peak_memory_mb)):
        raise ValueError("Peak memory must be finite.")

    if res.peak_memory_mb < 0:
        raise ValueError("Peak memory cannot be negative.")

    ga_count, ls_count = _get_evaluation_counts(res)

    _get_local_search_diagnostics(res)
    _get_generations_completed(res)

    return ga_count, ls_count


def export_timetable_csv(
    instance: ProblemInstance,
    chromosome: Chromosome,
    evaluation: EvaluationResult,
    output_path: str | Path,
) -> Path:
    """Export a scheduled timetable to a structured CSV file."""

    _validate_export_data(instance, chromosome, evaluation)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)

        writer.writerow(
            [
                "Session_ID",
                "Course_Code",
                "Course_Name",
                "Session_Type",
                "Instructor_ID",
                "Instructor_Name",
                "Group_ID",
                "Group_Name",
                "Timeslot_ID",
                "Day",
                "Period",
                "Timeslot_Label",
                "Room_ID",
                "Room_Name",
                "Room_Type",
                "Hard_Violations_Total",
                "Soft_Penalty_Total",
            ]
        )

        for idx, (ts_id, room_id) in enumerate(chromosome):
            session = instance.sessions[idx]
            ts = instance.timeslot_by_id[ts_id]
            room = instance.room_by_id[room_id]

            instructor = instance.instructor_by_id[
                session.instructor_id
            ]
            group = instance.group_by_id[session.group_id]

            writer.writerow(
                [
                    session.id,
                    session.course_code,
                    session.course_name,
                    session.session_type,
                    instructor.id,
                    instructor.name,
                    group.id,
                    group.name,
                    ts.id,
                    ts.day,
                    ts.period,
                    ts.label,
                    room.id,
                    room.name,
                    room.room_type,
                    evaluation.hard_violations,
                    evaluation.soft_penalty,
                ]
            )

    return path


def export_timetable_json(
    instance: ProblemInstance,
    chromosome: Chromosome,
    evaluation: EvaluationResult,
    algorithm_name: str,
    output_path: str | Path,
) -> Path:
    """Export a scheduled timetable and evaluation breakdown to JSON."""

    _validate_export_data(instance, chromosome, evaluation)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    assignments = []

    for idx, (ts_id, room_id) in enumerate(chromosome):
        session = instance.sessions[idx]
        ts = instance.timeslot_by_id[ts_id]
        room = instance.room_by_id[room_id]

        instructor = instance.instructor_by_id[
            session.instructor_id
        ]
        group = instance.group_by_id[session.group_id]

        assignments.append(
            {
                "session_id": session.id,
                "course_code": session.course_code,
                "course_name": session.course_name,
                "session_type": session.session_type,
                "instructor": {
                    "id": instructor.id,
                    "name": instructor.name,
                },
                "group": {
                    "id": group.id,
                    "name": group.name,
                },
                "timeslot": ts.to_dict(),
                "room": {
                    "id": room.id,
                    "name": room.name,
                    "type": room.room_type,
                },
            }
        )

    payload = {
        "instance_name": instance.name,
        "algorithm": algorithm_name,
        "evaluation": {
            "hard_violations": evaluation.hard_violations,
            "feasible": evaluation.is_feasible,
            "soft_penalty": evaluation.soft_penalty,
            "student_gap_penalty": evaluation.student_gap_penalty,
            "workload_variance_penalty": (
                evaluation.workload_variance_penalty
            ),
            "preference_penalty": evaluation.preference_penalty,
            "clash_details": evaluation.clash_details,
        },
        "assignments": assignments,
    }

    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    return path


def export_timetable_html(
    instance: ProblemInstance,
    chromosome: Chromosome,
    evaluation: EvaluationResult,
    algorithm_name: str,
    output_path: str | Path,
) -> Path:
    """Export a printable, color-coded HTML weekly timetable per group."""

    _validate_export_data(instance, chromosome, evaluation)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    color_map: Dict[str, str] = {}

    for session in instance.sessions:
        if session.course_code not in color_map:
            color_map[session.course_code] = COURSE_PALETTE[
                len(color_map) % len(COURSE_PALETTE)
            ]

    sections: List[str] = []

    for group in instance.groups:
        grid: Dict[tuple[str, int], List[str]] = {}

        for idx, (ts_id, room_id) in enumerate(chromosome):
            session = instance.sessions[idx]

            if session.group_id != group.id:
                continue

            ts = instance.timeslot_by_id[ts_id]
            room = instance.room_by_id[room_id]

            instructor = instance.instructor_by_id[
                session.instructor_id
            ]

            bg = color_map.get(
                session.course_code,
                "#F5F5F5",
            )

            card = (
                f"<div style='background:{bg};padding:4px 6px;margin:2px;"
                f"border-radius:4px;border:1px solid #cbd5e1;font-size:12px;'>"
                f"<b>{html.escape(session.course_code)}</b> "
                f"({html.escape(session.session_type)})<br>"
                f"{html.escape(room.name)} | "
                f"{html.escape(instructor.name)}</div>"
            )

            grid.setdefault(
                (ts.day, ts.period),
                [],
            ).append(card)

        rows_html = []

        for period in range(
            1,
            instance.periods_per_day + 1,
        ):
            cells = [f"<td><b>P{period}</b></td>"]

            for day in instance.days:
                entries = grid.get((day, period), [])

                style = (
                    " style='background:#fee2e2;'"
                    if len(entries) > 1
                    else ""
                )

                cells.append(
                    f"<td{style}>"
                    f"{''.join(entries) if entries else '-'}"
                    f"</td>"
                )

            rows_html.append(
                "<tr>" + "".join(cells) + "</tr>"
            )

        headers = "".join(
            f"<th>{html.escape(day)}</th>"
            for day in instance.days
        )

        sections.append(
            f"<h2>{html.escape(group.name)} "
            f"(Size: {group.size})</h2>"
            f"<table><thead><tr>"
            f"<th>Period</th>{headers}"
            f"</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>
{html.escape(instance.name)} - Timetable ({html.escape(algorithm_name)})
</title>
<style>
  body {{
    font-family: Arial, sans-serif;
    margin: 24px;
    color: #1e293b;
  }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{
    margin-bottom: 20px;
    color: #475569;
  }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin-bottom: 28px;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 6px;
    text-align: left;
    vertical-align: top;
    min-width: 120px;
  }}
  th {{
    background: #1e3a8a;
    color: #ffffff;
  }}
</style>
</head>
<body>
  <h1>Faculty Timetable Schedule — {html.escape(instance.name)}</h1>

  <div class="meta">
    Algorithm: <b>{html.escape(algorithm_name)}</b> |
    Hard Violations H(X): <b>{evaluation.hard_violations}</b> |
    Soft Penalty Q(X): <b>{evaluation.soft_penalty:.2f}</b>
    (Gaps: {evaluation.student_gap_penalty:.2f},
     Workload Var: {evaluation.workload_variance_penalty:.2f},
     Prefs: {evaluation.preference_penalty:.2f})
  </div>

  {''.join(sections)}
</body>
</html>"""

    path.write_text(doc, encoding="utf-8")

    return path


def export_comparison_csv(
    results: Sequence[OptimizationResult],
    output_path: str | Path,
) -> Path:
    """
    Export individual optimization runs to CSV.

    Exports 24 columns, including generation progress and detailed
    local-search diagnostics for GA vs. MA experimental comparison.
    """

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.writer(handle)

        writer.writerow(COMPARISON_CSV_HEADERS)

        for res in results:
            ga_count, ls_count = _validate_optimization_result(res)
            ev = res.best_evaluation

            diagnostics = _get_local_search_diagnostics(res)
            generations_completed = _get_generations_completed(res)

            row = [
                res.algorithm,
                res.instance_name,
                res.seed if res.seed is not None else "",
                ev.is_feasible,
                ev.hard_violations,
                ev.soft_penalty,
                ev.student_gap_penalty,
                ev.workload_variance_penalty,
                ev.preference_penalty,
                res.evaluations_used,
                ga_count,
                ls_count,
                generations_completed,
                diagnostics["local_search_calls"],
                diagnostics["local_search_steps"],
                diagnostics["shift_evaluations"],
                diagnostics["swap_evaluations"],
                diagnostics["hard_improving_neighbors"],
                diagnostics["soft_only_improving_neighbors"],
                diagnostics["successful_calls"],
                diagnostics["unsuccessful_calls"],
                res.runtime_seconds,
                round(res.runtime_seconds * 1000.0, 2),
                res.peak_memory_mb,
            ]

            if len(row) != len(COMPARISON_CSV_HEADERS):
                raise ValueError(
                    "CSV export row/header length mismatch: "
                    f"{len(row)} values for "
                    f"{len(COMPARISON_CSV_HEADERS)} columns."
                )

            writer.writerow(row)

    return path


"""
Domain filtering, lexicographic fitness evaluation, and clash interception.

Implements:
- Pre-filtered feasible domains D_s <= T x R (capacity, room type, equipment,
  and instructor availability).
- Two-tuple lexicographic evaluation F(X) = (H(X), Q(X)) where H(X) counts
  pairwise resource overlaps and Q(X) aggregates weighted soft penalties.
- Immediate hard-constraint validation for manual timetable edits.
- Minimal-disruption re-scheduling for affected sessions.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from .models import Chromosome, EvaluationResult, Gene, ProblemInstance


def is_gene_in_domain(
    instance: ProblemInstance, session_idx: int, gene: Gene
) -> Tuple[bool, List[str]]:
    """
    Verify whether a single assignment (timeslot_id, room_id) satisfies
    static session domain constraints D_s.
    """
    if session_idx < 0 or session_idx >= len(instance.sessions):
        return False, [f"Session index {session_idx} out of range."]

    timeslot_id, room_id = gene
    session = instance.sessions[session_idx]
    reasons: List[str] = []

    if timeslot_id not in instance.timeslot_by_id:
        reasons.append(f"Invalid timeslot ID: {timeslot_id}")
        return False, reasons

    if room_id not in instance.room_by_id:
        reasons.append(f"Invalid room ID: {room_id}")
        return False, reasons

    room = instance.room_by_id[room_id]
    instructor = instance.instructor_by_id[session.instructor_id]
    group = instance.group_by_id[session.group_id]

    if room.capacity < group.size:
        reasons.append(
            f"Room {room.name} capacity ({room.capacity}) "
            f"< group {group.name} size ({group.size})."
        )

    if (
        session.required_room_type
        and session.required_room_type != "Any"
        and room.room_type != session.required_room_type
    ):
        reasons.append(
            f"Room {room.name} type '{room.room_type}' "
            f"!= required '{session.required_room_type}'."
        )

    missing_eq = set(session.required_equipment) - set(room.equipment)

    if missing_eq:
        reasons.append(
            f"Room {room.name} missing required equipment: "
            f"{', '.join(sorted(missing_eq))}."
        )

    if timeslot_id in instructor.unavailable_slots:
        ts_label = instance.timeslot_by_id[timeslot_id].label
        reasons.append(
            f"Instructor {instructor.name} is unavailable at {ts_label}."
        )

    return len(reasons) == 0, reasons


def build_domain_map(instance: ProblemInstance) -> List[List[Gene]]:
    """
    Construct the pre-filtered domain D_s subset of T x R for every session.

    Raises:
        ValueError: If the problem instance is invalid or any session
                    has an empty feasible domain.
    """
    errors = instance.validate()

    if errors:
        raise ValueError(
            "Invalid problem instance:\n- " + "\n- ".join(errors)
        )

    domains: List[List[Gene]] = []
    empty_sessions: List[str] = []

    for session in instance.sessions:
        instructor = instance.instructor_by_id[session.instructor_id]
        group = instance.group_by_id[session.group_id]

        unavailable = set(instructor.unavailable_slots)
        req_eq = set(session.required_equipment)

        valid_rooms = [
            room
            for room in instance.rooms
            if room.capacity >= group.size
            and (
                not session.required_room_type
                or session.required_room_type == "Any"
                or room.room_type == session.required_room_type
            )
            and req_eq.issubset(room.equipment)
        ]

        valid_timeslots = [
            ts
            for ts in instance.timeslots
            if ts.id not in unavailable
        ]

        session_domain = [
            (ts.id, room.id)
            for ts in valid_timeslots
            for room in valid_rooms
        ]

        if not session_domain:
            empty_sessions.append(
                f"{session.id} ({session.course_code} "
                f"{session.session_type}, group={group.size}, "
                f"type={session.required_room_type}, eq={list(req_eq)})"
            )

        domains.append(session_domain)

    if empty_sessions:
        raise ValueError(
            "Empty feasible domain D_s for session(s):\n- "
            + "\n- ".join(empty_sessions[:10])
            + ("\n... (more)" if len(empty_sessions) > 10 else "")
        )

    return domains


def dominates(
    eval_a: EvaluationResult,
    eval_b: EvaluationResult
) -> bool:
    """Return True iff X_a strictly dominates X_b under lexicographic order."""
    return eval_a.score < eval_b.score


def find_conflicting_session_indices(
    instance: ProblemInstance,
    chromosome: Chromosome
) -> Set[int]:
    """
    Return the set of session indices currently participating in at least
    one room, instructor, or student-group clash.
    """
    if len(chromosome) != len(instance.sessions):
        raise ValueError(
            f"Chromosome length ({len(chromosome)}) "
            f"!= session count ({len(instance.sessions)})."
        )

    room_buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    inst_buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    group_buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)

    for idx, (ts_id, room_id) in enumerate(chromosome):
        session = instance.sessions[idx]

        room_buckets[(ts_id, room_id)].append(idx)
        inst_buckets[(ts_id, session.instructor_id)].append(idx)
        group_buckets[(ts_id, session.group_id)].append(idx)

    conflicting: Set[int] = set()

    for buckets in (room_buckets, inst_buckets, group_buckets):
        for indices in buckets.values():
            if len(indices) > 1:
                conflicting.update(indices)

    return conflicting


def evaluate_schedule(
    instance: ProblemInstance,
    chromosome: Chromosome,
    domain_sets: Optional[List[Set[Gene]]] = None,
    collect_details: bool = False,
) -> EvaluationResult:
    """
    Evaluate a candidate timetable X using F(X) = (H(X), Q(X)).

    Args:
        instance: The ProblemInstance defining entities and soft weights.
        chromosome: Assignments aligned with instance.sessions.
        domain_sets: Optional precomputed sets for O(1) domain membership.
        collect_details: If True, populates human-readable clash descriptions.

    Returns:
        EvaluationResult with H(X), Q(X), and soft penalty breakdown.
    """
    if len(chromosome) != len(instance.sessions):
        raise ValueError(
            f"Chromosome length ({len(chromosome)}) "
            f"!= session count ({len(instance.sessions)})."
        )

    if domain_sets is not None and len(domain_sets) != len(instance.sessions):
        raise ValueError(
            f"Domain sets length ({len(domain_sets)}) "
            f"!= session count ({len(instance.sessions)})."
        )

    room_buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    inst_buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    group_buckets: Dict[Tuple[int, str], List[int]] = defaultdict(list)

    # Track per-group daily periods for student idle gaps P1.
    group_day_periods: Dict[Tuple[str, str], Set[int]] = defaultdict(set)

    # Track per-instructor daily counts for workload variance P2.
    inst_day_counts: Dict[str, Dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )

    preference_breaches = 0
    domain_violations = 0
    clash_details: List[str] = []

    timeslot_by_id = instance.timeslot_by_id
    instructor_by_id = instance.instructor_by_id
    sessions = instance.sessions

    for idx, gene in enumerate(chromosome):
        ts_id, room_id = gene
        session = sessions[idx]

        # Count one domain violation per invalid session assignment.
        if domain_sets is not None:
            valid_domain = gene in domain_sets[idx]

            if not valid_domain:
                domain_violations += 1

                if collect_details:
                    clash_details.append(
                        f"Domain violation for {session.id}: "
                        f"({ts_id}, {room_id}) not in D_s."
                    )
        else:
            valid_domain, reasons = is_gene_in_domain(
                instance, idx, gene
            )

            if not valid_domain:
                domain_violations += 1

                if collect_details:
                    clash_details.extend(
                        f"[{session.id}] {reason}"
                        for reason in reasons
                    )

        room_buckets[(ts_id, room_id)].append(idx)
        inst_buckets[(ts_id, session.instructor_id)].append(idx)
        group_buckets[(ts_id, session.group_id)].append(idx)

        ts = timeslot_by_id.get(ts_id)

        if ts is not None:
            group_day_periods[(session.group_id, ts.day)].add(ts.period)
            inst_day_counts[session.instructor_id][ts.day] += 1

        instructor = instructor_by_id[session.instructor_id]

        if (
            instructor.preferred_slots
            and ts_id not in instructor.preferred_slots
        ):
            preference_breaches += 1

    # Hard violations include domain violations and pairwise resource clashes.
    hard_violations = domain_violations

    # Room clashes.
    for (ts_id, room_id), indices in room_buckets.items():
        count = len(indices)

        if count > 1:
            hard_violations += count * (count - 1) // 2

            if collect_details:
                ts_label = (
                    timeslot_by_id[ts_id].label
                    if ts_id in timeslot_by_id
                    else str(ts_id)
                )

                room_name = (
                    instance.room_by_id[room_id].name
                    if room_id in instance.room_by_id
                    else room_id
                )

                codes = ", ".join(sessions[i].id for i in indices)

                clash_details.append(
                    f"Room clash in {room_name} at {ts_label}: {codes}"
                )

    # Instructor clashes.
    for (ts_id, inst_id), indices in inst_buckets.items():
        count = len(indices)

        if count > 1:
            hard_violations += count * (count - 1) // 2

            if collect_details:
                ts_label = (
                    timeslot_by_id[ts_id].label
                    if ts_id in timeslot_by_id
                    else str(ts_id)
                )

                inst_name = instructor_by_id[inst_id].name
                codes = ", ".join(sessions[i].id for i in indices)

                clash_details.append(
                    f"Instructor clash for {inst_name} "
                    f"at {ts_label}: {codes}"
                )

    # Student-group clashes.
    for (ts_id, grp_id), indices in group_buckets.items():
        count = len(indices)

        if count > 1:
            hard_violations += count * (count - 1) // 2

            if collect_details:
                ts_label = (
                    timeslot_by_id[ts_id].label
                    if ts_id in timeslot_by_id
                    else str(ts_id)
                )

                grp_name = instance.group_by_id[grp_id].name
                codes = ", ".join(sessions[i].id for i in indices)

                clash_details.append(
                    f"Student group clash for {grp_name} "
                    f"at {ts_label}: {codes}"
                )

    # P1: Student idle gaps between first and last session on each active day.
    student_gaps = 0

    for periods in group_day_periods.values():
        if len(periods) > 1:
            span = max(periods) - min(periods) + 1
            student_gaps += span - len(periods)

    # P2: Faculty daily workload variance summed across all instructors.
    num_days = max(1, len(instance.days))
    workload_variance_total = 0.0

    for instructor in instance.instructors:
        day_map = inst_day_counts.get(instructor.id, {})

        counts = [
            day_map.get(day, 0)
            for day in instance.days
        ]

        mean_load = sum(counts) / num_days

        variance = (
            sum((count - mean_load) ** 2 for count in counts)
            / num_days
        )

        workload_variance_total += variance

    # Weighted soft penalties.
    weights = instance.weights

    p1_weighted = weights.student_gap_weight * student_gaps
    p2_weighted = (
        weights.workload_variance_weight * workload_variance_total
    )
    p3_weighted = (
        weights.preference_penalty_weight * preference_breaches
    )

    soft_penalty = round(
        p1_weighted + p2_weighted + p3_weighted,
        4
    )

    return EvaluationResult(
        hard_violations=hard_violations,
        soft_penalty=soft_penalty,
        student_gap_penalty=round(p1_weighted, 4),
        workload_variance_penalty=round(p2_weighted, 4),
        preference_penalty=round(p3_weighted, 4),
        clash_details=clash_details,
    )


def validate_manual_change(
    instance: ProblemInstance,
    chromosome: Chromosome,
    session_idx: int,
    new_gene: Gene,
) -> Tuple[bool, List[str], Optional[EvaluationResult]]:
    """
    Validate a manual timetable reassignment against all hard constraints.

    Returns:
        (is_valid, reasons, updated_evaluation)
    """
    if len(chromosome) != len(instance.sessions):
        return (
            False,
            [
                f"Chromosome length ({len(chromosome)}) "
                f"!= session count ({len(instance.sessions)})."
            ],
            None,
        )

    if session_idx < 0 or session_idx >= len(instance.sessions):
        return (
            False,
            [f"Session index {session_idx} out of range."],
            None,
        )

    valid_domain, reasons = is_gene_in_domain(
        instance,
        session_idx,
        new_gene,
    )

    # Stop immediately if the proposed assignment is outside D_s.
    # This prevents invalid room/timeslot IDs from causing KeyError.
    if not valid_domain:
        return False, reasons, None

    new_ts_id, new_room_id = new_gene

    target_session = instance.sessions[session_idx]
    ts_label = instance.timeslot_by_id[new_ts_id].label

    for other_idx, (other_ts_id, other_room_id) in enumerate(chromosome):
        if other_idx == session_idx or other_ts_id != new_ts_id:
            continue

        other_session = instance.sessions[other_idx]

        if other_room_id == new_room_id:
            room_name = instance.room_by_id[new_room_id].name

            reasons.append(
                f"Room clash: {room_name} at {ts_label} "
                f"is already booked by {other_session.id} "
                f"({other_session.course_code})."
            )

        if other_session.instructor_id == target_session.instructor_id:
            inst_name = instance.instructor_by_id[
                target_session.instructor_id
            ].name

            reasons.append(
                f"Instructor clash: {inst_name} at {ts_label} "
                f"is already teaching {other_session.id} "
                f"({other_session.course_code})."
            )

        if other_session.group_id == target_session.group_id:
            grp_name = instance.group_by_id[
                target_session.group_id
            ].name

            reasons.append(
                f"Student group clash: {grp_name} at {ts_label} "
                f"already attends {other_session.id} "
                f"({other_session.course_code})."
            )

    if reasons:
        return False, reasons, None

    candidate = list(chromosome)
    candidate[session_idx] = new_gene

    new_eval = evaluate_schedule(
        instance,
        candidate,
        collect_details=True,
    )

    return True, [], new_eval


def reschedule_affected_sessions(
    instance: ProblemInstance,
    chromosome: Chromosome,
    target_indices: Optional[Set[int]] = None,
) -> Tuple[Chromosome, EvaluationResult, List[str], List[str]]:
    """
    Minimal-disruption re-scheduling for sudden administrative changes
    or clashes.

    Identifies sessions that:
    - Violate their current domain D_s.
    - Participate in a resource clash.
    - Are explicitly listed in target_indices.

    Affected sessions are re-allocated to assignments in their valid domains.
    Unaffected sessions remain fixed.

    Returns:
        (
            updated_chromosome,
            updated_evaluation,
            moved_session_ids,
            unresolved_session_ids
        )
    """
    if len(chromosome) != len(instance.sessions):
        raise ValueError(
            f"Chromosome length ({len(chromosome)}) "
            f"!= session count ({len(instance.sessions)})."
        )

    # Validate requested target indices instead of silently ignoring
    # invalid indices.
    if target_indices:
        invalid_targets = {
            idx
            for idx in target_indices
            if idx < 0 or idx >= len(instance.sessions)
        }

        if invalid_targets:
            raise ValueError(
                "Invalid target session indices: "
                + ", ".join(map(str, sorted(invalid_targets)))
            )

    domains = build_domain_map(instance)
    domain_sets = [set(domain) for domain in domains]

    # Find sessions involved in existing resource clashes.
    invalid_or_clashing: Set[int] = find_conflicting_session_indices(
        instance,
        chromosome,
    )

    # Add sessions whose current assignments violate their domains.
    for idx, gene in enumerate(chromosome):
        if gene not in domain_sets[idx]:
            invalid_or_clashing.add(idx)

    # Add explicitly requested sessions.
    if target_indices:
        invalid_or_clashing.update(target_indices)

    # Nothing requires repair.
    if not invalid_or_clashing:
        ev = evaluate_schedule(
            instance,
            chromosome,
            domain_sets=domain_sets,
            collect_details=True,
        )

        return list(chromosome), ev, [], []

    updated = list(chromosome)
    moved_ids: List[str] = []
    unresolved_ids: List[str] = []

    # Minimum Remaining Values heuristic:
    # sessions with smaller domains are processed first.
    ordered_targets = sorted(
        invalid_or_clashing,
        key=lambda idx: len(domains[idx]),
    )

    for idx in ordered_targets:
        original_gene = updated[idx]
        original_is_valid = original_gene in domain_sets[idx]

        if original_is_valid:
            # Keep the current assignment as the initial best candidate.
            best_gene = original_gene

            best_eval = evaluate_schedule(
                instance,
                updated,
                domain_sets=domain_sets,
            )

        else:
            # An invalid original assignment must not be used as the
            # baseline. Start with a valid candidate from D_s.
            best_gene = domains[idx][0]

            baseline_trial = list(updated)
            baseline_trial[idx] = best_gene

            best_eval = evaluate_schedule(
                instance,
                baseline_trial,
                domain_sets=domain_sets,
            )

        # Evaluate all valid assignments and keep the best one.
        for candidate_gene in domains[idx]:

            if candidate_gene == best_gene:
                continue

            trial = list(updated)
            trial[idx] = candidate_gene

            trial_eval = evaluate_schedule(
                instance,
                trial,
                domain_sets=domain_sets,
            )

            if dominates(trial_eval, best_eval):
                best_gene = candidate_gene
                best_eval = trial_eval

        updated[idx] = best_gene

        if best_gene != original_gene:
            moved_ids.append(instance.sessions[idx].id)

    # Evaluate the final repaired timetable.
    final_eval = evaluate_schedule(
        instance,
        updated,
        domain_sets=domain_sets,
        collect_details=True,
    )

    # Identify affected sessions that still have unresolved clashes
    # or invalid domain assignments.
    still_clashing = find_conflicting_session_indices(
        instance,
        updated,
    )

    for idx in ordered_targets:
        if (
            idx in still_clashing
            or updated[idx] not in domain_sets[idx]
        ):
            unresolved_ids.append(instance.sessions[idx].id)

    return (
        updated,
        final_eval,
        moved_ids,
        unresolved_ids,
    )

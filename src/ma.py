"""
Memetic Algorithm (MA) solver for Faculty Course Timetabling.

Implements Algorithm 2 from the Phase 1 design:
- Identical encoding, domain filtering, selection, crossover, mutation,
  and elitism as GA for controlled experimental comparison.
- Integrated Lexicographic First-Improvement Local Search after mutation:
  1. Timeslot-Based Shift Move.
  2. Event-Based Swap Move.
- Strict global evaluation budget accounting:
  E_max = E_GA + E_Local_Search.

Diagnostic instrumentation:
- Counts local-search calls and executed steps.
- Counts Shift and Swap evaluations.
- Counts hard-constraint and soft-penalty improvements.
- Counts successful and unsuccessful local-search calls.

Diagnostic instrumentation does not change the search strategy,
random-number generation, neighborhood selection, or acceptance policy.
"""

from __future__ import annotations

import math
import random
import threading
import time
import tracemalloc

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from .evaluator import (
    build_domain_map,
    dominates,
    evaluate_schedule,
    find_conflicting_session_indices,
)

from .ga import (
    GlobalTracker,
    ProgressCallback,
    mutate_chromosome,
    tournament_select,
    two_point_crossover,
)

from .models import (
    Chromosome,
    EvaluationResult,
    Gene,
    OptimizationResult,
    ProblemInstance,
)


@dataclass
class MAConfig:
    """Configuration parameters for the Memetic Algorithm."""

    population_size: int = 40
    max_evaluations: int = 2000
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_size: int = 3
    local_search_depth: int = 5
    neighborhood_sample_limit: int = 20
    seed: Optional[int] = None

    def validate(self) -> None:
        """Validate parameter ranges and raise ValueError on invalid inputs."""

        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if self.max_evaluations < self.population_size:
            raise ValueError(
                "max_evaluations (E_max) must be >= population_size (N)."
            )

        if not math.isfinite(self.crossover_rate):
            raise ValueError("crossover_rate must be finite.")

        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError(
                "crossover_rate (P_c) must be in [0.0, 1.0]."
            )

        if not math.isfinite(self.mutation_rate):
            raise ValueError("mutation_rate must be finite.")

        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError(
                "mutation_rate (P_m) must be in [0.0, 1.0]."
            )

        if self.tournament_size < 2:
            raise ValueError(
                "tournament_size (k) must be at least 2."
            )

        if self.local_search_depth < 1:
            raise ValueError(
                "local_search_depth (I_max) must be at least 1."
            )

        if self.neighborhood_sample_limit < 1:
            raise ValueError(
                "neighborhood_sample_limit must be at least 1."
            )

        if self.seed is not None and not isinstance(self.seed, int):
            raise ValueError("seed must be an integer or None.")


def create_local_search_diagnostics() -> Dict[str, int]:
    """
    Create counters for local-search diagnostic instrumentation.
    """

    return {
        "local_search_calls": 0,
        "local_search_steps": 0,
        "shift_evaluations": 0,
        "swap_evaluations": 0,
        "hard_improving_neighbors": 0,
        "soft_only_improving_neighbors": 0,
        "successful_calls": 0,
        "unsuccessful_calls": 0,
    }


def lexicographic_local_search(
    instance: ProblemInstance,
    chromosome: Chromosome,
    current_eval: EvaluationResult,
    max_steps: int,
    sample_limit: int,
    domains: List[List[Gene]],
    domain_sets: List[Set[Gene]],
    remaining_budget: int,
    tracker: GlobalTracker,
    rng: random.Random,
    stop_event: Optional[threading.Event] = None,
    on_progress: Optional[ProgressCallback] = None,
    max_evaluations: Optional[int] = None,
    generation: int = 0,
    progress_offset: int = 0,
    diagnostics: Optional[Dict[str, int]] = None,
) -> Tuple[Chromosome, EvaluationResult, int]:
    """
    Execute First-Improvement Lexicographic Local Search.

    When the current schedule is infeasible, conflicting sessions are
    prioritized. Once the schedule becomes feasible, the search focuses
    on improving the soft penalty.

    Every evaluated neighbor consumes one unit from the shared
    evaluation budget.

    Diagnostic counters are optional and do not affect the algorithm's
    random decisions or search behavior.
    """

    current = list(chromosome)
    best_eval = current_eval

    eval_used = 0
    num_sessions = len(current)

    if diagnostics is not None:
        diagnostics["local_search_calls"] += 1

    # Validate local-search inputs.
    if len(domains) != num_sessions:
        raise ValueError(
            "The number of domains must match the chromosome length."
        )

    if len(domain_sets) != num_sessions:
        raise ValueError(
            "The number of domain sets must match the chromosome length."
        )

    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    if sample_limit < 1:
        raise ValueError("sample_limit must be at least 1.")

    if remaining_budget < 0:
        raise ValueError("remaining_budget cannot be negative.")

    if progress_offset < 0:
        raise ValueError("progress_offset cannot be negative.")

    if any(not domain for domain in domains):
        raise ValueError(
            "Local search cannot operate with an empty session domain."
        )

    if not current or remaining_budget == 0:
        if diagnostics is not None:
            diagnostics["unsuccessful_calls"] += 1

        return current, best_eval, 0

    # Verify that the current chromosome contains valid assignments.
    for idx, gene in enumerate(current):

        if gene not in domain_sets[idx]:
            raise ValueError(
                f"Session at index {idx} has an assignment outside its domain."
            )

    successful_call = False

    for _ in range(max_steps):

        if eval_used >= remaining_budget:
            break

        if stop_event is not None and stop_event.is_set():
            break

        if diagnostics is not None:
            diagnostics["local_search_steps"] += 1

        # Prioritize conflicting sessions while the schedule is infeasible.
        if best_eval.hard_violations > 0:
            conflicting = list(
                find_conflicting_session_indices(instance, current)
            )
        else:
            conflicting = []

        all_indices = list(range(num_sessions))

        rng.shuffle(conflicting)
        rng.shuffle(all_indices)

        conflicting_set = set(conflicting)

        candidate_indices = conflicting + [
            idx
            for idx in all_indices
            if idx not in conflicting_set
        ]

        improved = False
        neighbors_checked = 0

        for idx in candidate_indices:

            if neighbors_checked >= sample_limit:
                break

            if eval_used >= remaining_budget:
                break

            if stop_event is not None and stop_event.is_set():
                break

            # Randomize the order of the two neighborhood operators.
            move_types = ["shift", "swap"]
            rng.shuffle(move_types)

            for move_type in move_types:

                if neighbors_checked >= sample_limit:
                    break

                if eval_used >= remaining_budget:
                    break

                if stop_event is not None and stop_event.is_set():
                    break

                neighbor: Optional[Chromosome] = None

                # -------------------------------------------------
                # Move 1: Timeslot-Based / Domain Shift
                # -------------------------------------------------

                if move_type == "shift":

                    domain = domains[idx]
                    current_gene = current[idx]

                    alternatives = [
                        gene
                        for gene in domain
                        if gene != current_gene
                    ]

                    if not alternatives:
                        continue

                    same_room_choices = [
                        gene
                        for gene in alternatives
                        if gene[1] == current_gene[1]
                    ]

                    # Prefer changing the timeslot while keeping the room.
                    if (
                        same_room_choices
                        and rng.random() < 0.6
                    ):
                        new_gene = rng.choice(same_room_choices)
                    else:
                        new_gene = rng.choice(alternatives)

                    neighbor = list(current)
                    neighbor[idx] = new_gene

                # -------------------------------------------------
                # Move 2: Event-Based Swap
                # -------------------------------------------------

                else:

                    if num_sessions < 2:
                        continue

                    partner_candidates = [
                        j
                        for j in range(num_sessions)
                        if j != idx
                    ]

                    rng.shuffle(partner_candidates)

                    swapped_neighbor: Optional[Chromosome] = None

                    for partner_idx in partner_candidates[:10]:

                        gene_a = current[idx]
                        gene_b = current[partner_idx]

                        if gene_a == gene_b:
                            continue

                        # Both exchanged genes must remain valid
                        # for their destination sessions.
                        if (
                            gene_b in domain_sets[idx]
                            and gene_a in domain_sets[partner_idx]
                        ):

                            swapped_neighbor = list(current)

                            swapped_neighbor[idx] = gene_b
                            swapped_neighbor[partner_idx] = gene_a

                            break

                    if swapped_neighbor is None:
                        continue

                    neighbor = swapped_neighbor

                # -------------------------------------------------
                # Evaluate Neighbor
                # -------------------------------------------------

                if neighbor is None:
                    continue

                neighbor_eval = evaluate_schedule(
                    instance,
                    neighbor,
                    domain_sets=domain_sets,
                )

                eval_used += 1
                neighbors_checked += 1

                # Diagnostic: count the actual evaluated operator.
                if diagnostics is not None:

                    if move_type == "shift":
                        diagnostics["shift_evaluations"] += 1
                    else:
                        diagnostics["swap_evaluations"] += 1

                    # Classify improvements against the current local
                    # search solution, not the global tracker.
                    if (
                        neighbor_eval.hard_violations
                        < best_eval.hard_violations
                    ):
                        diagnostics["hard_improving_neighbors"] += 1

                    elif (
                        neighbor_eval.hard_violations
                        == best_eval.hard_violations
                        and neighbor_eval.soft_penalty
                        < best_eval.soft_penalty
                    ):
                        diagnostics["soft_only_improving_neighbors"] += 1

                tracker.update(
                    neighbor,
                    neighbor_eval,
                )

                # Report GLOBAL MA progress during local search.
                if on_progress is not None and max_evaluations is not None:

                    _, global_best_eval = tracker.active_best

                    total_evaluations = progress_offset + eval_used

                    on_progress(
                        total_evaluations,
                        max_evaluations,
                        global_best_eval,
                        generation,
                    )

                # First-Improvement Lexicographic Acceptance.
                if dominates(neighbor_eval, best_eval):

                    current = neighbor
                    best_eval = neighbor_eval

                    improved = True
                    successful_call = True
                    break

            if improved:
                break

            if stop_event is not None and stop_event.is_set():
                break

        # Stop if no improving neighbor was found.
        if not improved:
            break

    if diagnostics is not None:

        if successful_call:
            diagnostics["successful_calls"] += 1
        else:
            diagnostics["unsuccessful_calls"] += 1

    return current, best_eval, eval_used


def run_ma(
    instance: ProblemInstance,
    config: Optional[MAConfig] = None,
    on_progress: Optional[ProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> OptimizationResult:
    """
    Execute the Memetic Algorithm on the given ProblemInstance.

    All initial population, offspring, and local-search neighbor evaluations
    count toward the same global evaluation budget.
    """

    cfg = config or MAConfig()
    cfg.validate()

    rng = random.Random(cfg.seed)

    # Build the pre-filtered assignment domains.
    domains = build_domain_map(instance)

    if not domains:
        raise ValueError(
            "The problem instance contains no schedulable sessions."
        )

    empty_indices = [
        idx for idx, domain in enumerate(domains)
        if not domain
    ]

    if empty_indices:
        raise ValueError(
            "Some sessions have empty assignment domains: "
            f"{empty_indices}"
        )

    domain_sets: List[Set[Gene]] = [
        set(domain)
        for domain in domains
    ]

    # Evaluation counters.
    eval_counter = 0
    ga_evals = 0
    ls_evals = 0

    # Local-search diagnostic counters.
    diagnostics = create_local_search_diagnostics()

    tracker = GlobalTracker()

    history: List[Dict[str, Any]] = []

    population: List[
        Tuple[Chromosome, EvaluationResult]
    ] = []

    # Start an isolated memory-tracing session.
    # An already-active tracer would make peak-memory attribution unreliable.
    if tracemalloc.is_tracing():
        raise RuntimeError(
            "Cannot measure MA memory because tracemalloc is already active. "
            "Stop the existing tracer before running the benchmark."
        )

    tracemalloc.start()

    start_time = time.perf_counter()

    try:

        # =========================================================
        # Step 1-6: Initialize Population
        # =========================================================

        for _ in range(cfg.population_size):

            if stop_event is not None and stop_event.is_set():
                break

            chromosome = [
                rng.choice(domain)
                for domain in domains
            ]

            evaluation = evaluate_schedule(
                instance,
                chromosome,
                domain_sets=domain_sets,
            )

            eval_counter += 1
            ga_evals += 1

            tracker.update(
                chromosome,
                evaluation,
            )

            population.append(
                (chromosome, evaluation)
            )

        if not population:
            raise RuntimeError(
                "Optimization cancelled before the initial population "
                "was evaluated."
            )

        generation = 0

        _, best_eval = tracker.active_best

        history.append(
            {
                "generation": generation,
                "evaluations": eval_counter,
                "hard_violations": best_eval.hard_violations,
                "soft_penalty": best_eval.soft_penalty,
                "feasible": best_eval.is_feasible,
            }
        )

        if on_progress is not None:

            on_progress(
                eval_counter,
                cfg.max_evaluations,
                best_eval,
                generation,
            )

        # =========================================================
        # Step 8-52: Generational Memetic Search
        # =========================================================

        while eval_counter < cfg.max_evaluations:

            if stop_event is not None and stop_event.is_set():
                break

            generation += 1

            # Use the same elitism policy as the updated GA.
            elite_chrom, elite_eval = tracker.active_best

            new_population: List[
                Tuple[Chromosome, EvaluationResult]
            ] = [
                (list(elite_chrom), elite_eval)
            ]

            while (
                len(new_population) < cfg.population_size
                and eval_counter < cfg.max_evaluations
            ):

                if stop_event is not None and stop_event.is_set():
                    break

                # -------------------------------------------------
                # Parent Selection
                # -------------------------------------------------

                parent1 = tournament_select(
                    population,
                    cfg.tournament_size,
                    rng,
                )

                parent2 = tournament_select(
                    population,
                    cfg.tournament_size,
                    rng,
                )

                # -------------------------------------------------
                # Crossover
                # -------------------------------------------------

                if rng.random() < cfg.crossover_rate:

                    offspring1, offspring2 = two_point_crossover(
                        parent1,
                        parent2,
                        rng,
                    )

                else:

                    offspring1 = list(parent1)
                    offspring2 = list(parent2)

                # -------------------------------------------------
                # Mutation
                # -------------------------------------------------

                mutate_chromosome(
                    offspring1,
                    cfg.mutation_rate,
                    domains,
                    rng,
                )

                mutate_chromosome(
                    offspring2,
                    cfg.mutation_rate,
                    domains,
                    rng,
                )

                # =================================================
                # Offspring 1: Evaluation + Local Search
                # =================================================

                eval1 = evaluate_schedule(
                    instance,
                    offspring1,
                    domain_sets=domain_sets,
                )

                eval_counter += 1
                ga_evals += 1

                tracker.update(
                    offspring1,
                    eval1,
                )

                if (
                    eval_counter < cfg.max_evaluations
                    and not (
                        stop_event is not None
                        and stop_event.is_set()
                    )
                ):

                    offspring1, eval1, used1 = lexicographic_local_search(
                        instance=instance,
                        chromosome=offspring1,
                        current_eval=eval1,
                        max_steps=cfg.local_search_depth,
                        sample_limit=cfg.neighborhood_sample_limit,
                        domains=domains,
                        domain_sets=domain_sets,
                        remaining_budget=(
                            cfg.max_evaluations - eval_counter
                        ),
                        tracker=tracker,
                        rng=rng,
                        stop_event=stop_event,
                        on_progress=on_progress,
                        max_evaluations=cfg.max_evaluations,
                        generation=generation,
                        progress_offset=eval_counter,
                        diagnostics=diagnostics,
                    )

                    eval_counter += used1
                    ls_evals += used1

                new_population.append(
                    (offspring1, eval1)
                )

                # =================================================
                # Offspring 2: Evaluation + Local Search
                # =================================================

                if (
                    len(new_population) < cfg.population_size
                    and eval_counter < cfg.max_evaluations
                    and not (
                        stop_event is not None
                        and stop_event.is_set()
                    )
                ):

                    eval2 = evaluate_schedule(
                        instance,
                        offspring2,
                        domain_sets=domain_sets,
                    )

                    eval_counter += 1
                    ga_evals += 1

                    tracker.update(
                        offspring2,
                        eval2,
                    )

                    if (
                        eval_counter < cfg.max_evaluations
                        and not (
                            stop_event is not None
                            and stop_event.is_set()
                        )
                    ):

                        offspring2, eval2, used2 = lexicographic_local_search(
                            instance=instance,
                            chromosome=offspring2,
                            current_eval=eval2,
                            max_steps=cfg.local_search_depth,
                            sample_limit=cfg.neighborhood_sample_limit,
                            domains=domains,
                            domain_sets=domain_sets,
                            remaining_budget=(
                                cfg.max_evaluations - eval_counter
                            ),
                            tracker=tracker,
                            rng=rng,
                            stop_event=stop_event,
                            on_progress=on_progress,
                            max_evaluations=cfg.max_evaluations,
                            generation=generation,
                            progress_offset=eval_counter,
                            diagnostics=diagnostics,
                        )

                        eval_counter += used2
                        ls_evals += used2

                    new_population.append(
                        (offspring2, eval2)
                    )

            # Do not replace the old population with an incomplete one.
            if len(new_population) != cfg.population_size:
                break

            population = new_population

            # -----------------------------------------------------
            # Record Generation Results
            # -----------------------------------------------------

            _, best_eval = tracker.active_best

            history.append(
                {
                    "generation": generation,
                    "evaluations": eval_counter,
                    "hard_violations": best_eval.hard_violations,
                    "soft_penalty": best_eval.soft_penalty,
                    "feasible": best_eval.is_feasible,
                }
            )

            if on_progress is not None:

                on_progress(
                    eval_counter,
                    cfg.max_evaluations,
                    best_eval,
                    generation,
                )

        # =========================================================
        # Finalize Measurements
        # =========================================================

        runtime_seconds = time.perf_counter() - start_time

        _, peak_bytes = tracemalloc.get_traced_memory()

    finally:

        if tracemalloc.is_tracing():
            tracemalloc.stop()

    # =============================================================
    # Final Detailed Evaluation
    # =============================================================

    final_chrom, _ = tracker.active_best

    final_eval = evaluate_schedule(
        instance,
        final_chrom,
        domain_sets=domain_sets,
        collect_details=True,
    )

    # Final consistency check for strict evaluation accounting.
    if eval_counter != ga_evals + ls_evals:
        raise RuntimeError(
            "Evaluation accounting mismatch: "
            f"total={eval_counter}, "
            f"GA={ga_evals}, "
            f"Local Search={ls_evals}."
        )

    if eval_counter > cfg.max_evaluations:
        raise RuntimeError(
            "The MA solver exceeded its maximum evaluation budget."
        )

    if (
        diagnostics["successful_calls"]
        + diagnostics["unsuccessful_calls"]
        != diagnostics["local_search_calls"]
    ):
        raise RuntimeError(
            "Local-search diagnostic call accounting mismatch."
        )

    if (
        diagnostics["shift_evaluations"]
        + diagnostics["swap_evaluations"]
        != ls_evals
    ):
        raise RuntimeError(
            "Local-search operator evaluation accounting mismatch."
        )

    return OptimizationResult(
        algorithm="Memetic Algorithm (MA)",
        instance_name=instance.name,
        best_chromosome=list(final_chrom),
        best_evaluation=final_eval,
        best_feasible_found=(
            tracker.best_feasible is not None
        ),
        evaluations_used=eval_counter,
        runtime_seconds=round(runtime_seconds, 4),
        peak_memory_mb=round(
            peak_bytes / (1024 * 1024),
            4,
        ),
        history=history,
        parameters={
            "population_size": cfg.population_size,
            "max_evaluations": cfg.max_evaluations,
            "crossover_rate": cfg.crossover_rate,
            "mutation_rate": cfg.mutation_rate,
            "tournament_size": cfg.tournament_size,
            "local_search_depth": cfg.local_search_depth,
            "neighborhood_sample_limit": (
                cfg.neighborhood_sample_limit
            ),
            "local_search_diagnostics": diagnostics.copy(),
        },
        seed=cfg.seed,
        ga_evaluations=ga_evals,
        local_search_evaluations=ls_evals,
    )
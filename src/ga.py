"""
Genetic Algorithm (GA) solver for Faculty Course Timetabling.

Implements Algorithm 1 from the Phase 1 design:
- Session-based encoding with pre-filtered feasible domains D_s
- Two-tuple lexicographic fitness evaluation F(X) = (H(X), Q(X))
- Tournament selection (k = 3)
- Two-point crossover (P_c)
- Domain-bounded gene-level mutation (P_m)
- Single-individual elitism and real-time global feasibility tracking
- Strict evaluation budget enforcement (E_max)
"""

from __future__ import annotations

import math
import random
import threading
import time
import tracemalloc

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .evaluator import build_domain_map, dominates, evaluate_schedule
from .models import (
    Chromosome,
    EvaluationResult,
    Gene,
    OptimizationResult,
    ProblemInstance,
)


ProgressCallback = Callable[[int, int, EvaluationResult, int], None]


@dataclass
class GAConfig:
    """Configuration parameters for the Genetic Algorithm."""

    population_size: int = 40
    max_evaluations: int = 2000
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_size: int = 3
    seed: Optional[int] = None

    def validate(self) -> None:
        """Validate configuration parameters."""

        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if self.max_evaluations < self.population_size:
            raise ValueError(
                "max_evaluations (E_max) must be >= population_size (N)."
            )

        if not math.isfinite(self.crossover_rate):
            raise ValueError("crossover_rate must be finite.")

        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate (P_c) must be in [0.0, 1.0].")

        if not math.isfinite(self.mutation_rate):
            raise ValueError("mutation_rate must be finite.")

        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate (P_m) must be in [0.0, 1.0].")

        if self.tournament_size < 2:
            raise ValueError("tournament_size (k) must be at least 2.")

        if self.seed is not None and not isinstance(self.seed, int):
            raise ValueError("seed must be an integer or None.")


def tournament_select(
    population: List[Tuple[Chromosome, EvaluationResult]],
    k: int,
    rng: random.Random,
) -> Chromosome:
    """
    Select one parent using k-way lexicographic tournament selection.
    """

    if not population:
        raise ValueError("Cannot select a parent from an empty population.")

    if k < 1:
        raise ValueError("Tournament size must be at least 1.")

    sample_size = min(k, len(population))
    contenders = rng.sample(population, sample_size)

    winner = min(contenders, key=lambda item: item[1].score)

    return list(winner[0])


def two_point_crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    rng: random.Random,
) -> Tuple[Chromosome, Chromosome]:
    """
    Perform two-point crossover by exchanging a contiguous chromosome slice.
    """

    if len(parent1) != len(parent2):
        raise ValueError(
            "Both parent chromosomes must have the same length."
        )

    length = len(parent1)

    if length < 2:
        return list(parent1), list(parent2)

    pt1, pt2 = sorted(rng.sample(range(length + 1), 2))

    child1 = (
        parent1[:pt1]
        + parent2[pt1:pt2]
        + parent1[pt2:]
    )

    child2 = (
        parent2[:pt1]
        + parent1[pt1:pt2]
        + parent2[pt2:]
    )

    return child1, child2


def mutate_chromosome(
    chromosome: Chromosome,
    mutation_rate: float,
    domains: List[List[Gene]],
    rng: random.Random,
) -> None:
    """
    Apply domain-bounded gene-level mutation in place.

    Each gene is selected for mutation with probability P_m.
    A replacement is selected uniformly from D_s excluding its current value.

    Genes with no alternative assignment are left unchanged.
    """

    if len(chromosome) != len(domains):
        raise ValueError(
            "Chromosome length must match the number of gene domains."
        )

    if not math.isfinite(mutation_rate):
        raise ValueError("mutation_rate must be finite.")

    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be in [0.0, 1.0].")

    for idx, current_gene in enumerate(chromosome):

        domain = domains[idx]

        if not domain:
            raise ValueError(
                f"Domain for session index {idx} is empty."
            )

        if current_gene not in domain:
            raise ValueError(
                f"Gene at index {idx} is outside its allowed domain."
            )

        if len(domain) <= 1:
            continue

        if rng.random() < mutation_rate:

            alternatives = [
                gene for gene in domain
                if gene != current_gene
            ]

            if alternatives:
                chromosome[idx] = rng.choice(alternatives)


class GlobalTracker:
    """
    Track the best overall and best feasible solutions across evaluations.
    """

    def __init__(self) -> None:
        """Initialize empty best-overall and best-feasible trackers."""

        self.best_overall: Optional[
            Tuple[Chromosome, EvaluationResult]
        ] = None

        self.best_feasible: Optional[
            Tuple[Chromosome, EvaluationResult]
        ] = None

    def update(
        self,
        chromosome: Chromosome,
        evaluation: EvaluationResult,
    ) -> None:
        """Update global best trackers using lexicographic dominance."""

        if (
            self.best_overall is None
            or dominates(evaluation, self.best_overall[1])
        ):
            self.best_overall = (
                list(chromosome),
                evaluation,
            )

        if evaluation.is_feasible:

            if (
                self.best_feasible is None
                or dominates(evaluation, self.best_feasible[1])
            ):
                self.best_feasible = (
                    list(chromosome),
                    evaluation,
                )

    @property
    def active_best(
        self,
    ) -> Tuple[Chromosome, EvaluationResult]:
        """
        Return the best feasible solution if one exists.
        Otherwise, return the best overall solution.
        """

        if self.best_feasible is not None:
            return self.best_feasible

        if self.best_overall is None:
            raise RuntimeError(
                "No candidate solutions have been evaluated."
            )

        return self.best_overall


def run_ga(
    instance: ProblemInstance,
    config: Optional[GAConfig] = None,
    on_progress: Optional[ProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> OptimizationResult:
    """
    Execute the Genetic Algorithm on the given ProblemInstance.

    Every population initialization and offspring evaluation counts toward
    E_max. The final detailed evaluation is excluded from the budget.
    """

    cfg = config or GAConfig()
    cfg.validate()

    rng = random.Random(cfg.seed)

    # Build the allowed assignment domains for all sessions.
    domains = build_domain_map(instance)

    if not domains:
        raise ValueError(
            "No gene domains were generated for the problem instance."
        )

    empty_domains = [
        idx for idx, domain in enumerate(domains)
        if not domain
    ]

    if empty_domains:
        raise ValueError(
            "Cannot run GA because one or more sessions have empty domains. "
            f"Session indices: {empty_domains}"
        )

    domain_sets: List[Set[Gene]] = [
        set(domain) for domain in domains
    ]

    # Start an isolated memory-tracing session.
    # An already-active tracer would make peak-memory attribution unreliable.
    if tracemalloc.is_tracing():
        raise RuntimeError(
            "Cannot measure GA memory because tracemalloc is already active. "
            "Stop the existing tracer before running the benchmark."
        )

    tracemalloc.start()

    start_time = time.perf_counter()

    try:

        eval_counter = 0

        tracker = GlobalTracker()

        history: List[Dict[str, Any]] = []

        # ---------------------------------------------------------
        # Step 1: Initialize the population and evaluate individuals.
        # ---------------------------------------------------------

        population: List[
            Tuple[Chromosome, EvaluationResult]
        ] = []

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

            tracker.update(chromosome, evaluation)

            population.append(
                (chromosome, evaluation)
            )

        if not population:
            raise RuntimeError(
                "Optimization cancelled before the initial population "
                "was evaluated."
            )

        # Record the initial population's best solution.
        _, best_evaluation = tracker.active_best

        history.append(
            {
                "generation": 0,
                "evaluations": eval_counter,
                "hard_violations": best_evaluation.hard_violations,
                "soft_penalty": best_evaluation.soft_penalty,
                "feasible": best_evaluation.is_feasible,
            }
        )

        if on_progress is not None:
            on_progress(
                eval_counter,
                cfg.max_evaluations,
                best_evaluation,
                0,
            )

        # ---------------------------------------------------------
        # Step 2: Generational evolution.
        # ---------------------------------------------------------

        generation = 0

        while eval_counter < cfg.max_evaluations:

            if stop_event is not None and stop_event.is_set():
                break

            generation += 1

            # Preserve the best globally discovered individual.
            elite_chromosome, elite_evaluation = tracker.active_best

            new_population: List[
                Tuple[Chromosome, EvaluationResult]
            ] = [
                (
                    list(elite_chromosome),
                    elite_evaluation,
                )
            ]

            while (
                len(new_population) < cfg.population_size
                and eval_counter < cfg.max_evaluations
            ):

                if stop_event is not None and stop_event.is_set():
                    break

                # Tournament parent selection.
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

                # Crossover.
                if rng.random() < cfg.crossover_rate:

                    offspring1, offspring2 = two_point_crossover(
                        parent1,
                        parent2,
                        rng,
                    )

                else:

                    offspring1 = list(parent1)
                    offspring2 = list(parent2)

                # Mutation.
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

                # -------------------------------------------------
                # Evaluate offspring 1.
                # -------------------------------------------------

                evaluation1 = evaluate_schedule(
                    instance,
                    offspring1,
                    domain_sets=domain_sets,
                )

                eval_counter += 1

                tracker.update(
                    offspring1,
                    evaluation1,
                )

                new_population.append(
                    (offspring1, evaluation1)
                )

                # -------------------------------------------------
                # Evaluate offspring 2 if budget and population
                # capacity allow it.
                # -------------------------------------------------

                if (
                    len(new_population) < cfg.population_size
                    and eval_counter < cfg.max_evaluations
                    and not (
                        stop_event is not None
                        and stop_event.is_set()
                    )
                ):

                    evaluation2 = evaluate_schedule(
                        instance,
                        offspring2,
                        domain_sets=domain_sets,
                    )

                    eval_counter += 1

                    tracker.update(
                        offspring2,
                        evaluation2,
                    )

                    new_population.append(
                        (offspring2, evaluation2)
                    )

            # Replace the old population only after a complete generation.
            if len(new_population) == cfg.population_size:

                population = new_population

            else:

                # Keep the previous complete population.
                # Evaluated individuals remain recorded in GlobalTracker.
                break

            # Record generation progress.
            _, best_evaluation = tracker.active_best

            history.append(
                {
                    "generation": generation,
                    "evaluations": eval_counter,
                    "hard_violations": best_evaluation.hard_violations,
                    "soft_penalty": best_evaluation.soft_penalty,
                    "feasible": best_evaluation.is_feasible,
                }
            )

            if on_progress is not None:
                on_progress(
                    eval_counter,
                    cfg.max_evaluations,
                    best_evaluation,
                    generation,
                )

        runtime_seconds = time.perf_counter() - start_time

        _, peak_bytes = tracemalloc.get_traced_memory()

    finally:

        if tracemalloc.is_tracing():
            tracemalloc.stop()

    # -------------------------------------------------------------
    # Final detailed evaluation.
    # This evaluation is intentionally excluded from E_max.
    # -------------------------------------------------------------

    final_chromosome, _ = tracker.active_best

    final_evaluation = evaluate_schedule(
        instance,
        final_chromosome,
        domain_sets=domain_sets,
        collect_details=True,
    )

    return OptimizationResult(
        algorithm="Genetic Algorithm (GA)",
        instance_name=instance.name,
        best_chromosome=list(final_chromosome),
        best_evaluation=final_evaluation,
        best_feasible_found=tracker.best_feasible is not None,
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
        },
        seed=cfg.seed,
        ga_evaluations=eval_counter,
        local_search_evaluations=0,
    )
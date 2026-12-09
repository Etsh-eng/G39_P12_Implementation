
"""
Unit tests for G39 P12 Faculty Timetable Scheduling System.

Covers:
- Domain filtering.
- Lexicographic evaluation and clash counting.
- Manual timetable modification.
- GA and MA evaluation budgets.
- Automatic clash repair.
- ProblemInstance validation and serialization.
- ConstraintWeights validation.
- SQLite persistence.
- MA configuration validation.
- Local Search input validation, cancellation, diagnostics,
  Shift and Swap improvement acceptance.
- Partial MA initialization cancellation.
"""

from __future__ import annotations

import math
import random
import tempfile
import threading
import unittest

from pathlib import Path
from unittest.mock import patch

from src.dataset_generator import generate_bue_faculty, generate_socha_small

from src.evaluator import (
    build_domain_map,
    dominates,
    evaluate_schedule,
    reschedule_affected_sessions,
    validate_manual_change,
)

from src.ga import (
    GAConfig,
    GlobalTracker,
    run_ga,
)

from src.ma import (
    MAConfig,
    create_local_search_diagnostics,
    lexicographic_local_search,
    run_ma,
)

from src.models import (
    ConstraintWeights,
    DatabaseManager,
    EvaluationResult,
    Instructor,
    OptimizationResult,
    ProblemInstance,
    Room,
    Session,
    StudentGroup,
    Timeslot,
)


def _make_mini_instance() -> ProblemInstance:
    """Create a small deterministic 4-session test instance."""

    days = ["Mon", "Tue"]

    slots = [
        Timeslot(0, "Mon", 1, "Mon P1"),
        Timeslot(1, "Mon", 2, "Mon P2"),
        Timeslot(2, "Tue", 1, "Tue P1"),
        Timeslot(3, "Tue", 2, "Tue P2"),
    ]

    rooms = [
        Room("R1", "LH-1", 40, "Lecture Hall", ("Projector",)),
        Room("R2", "Lab-1", 25, "Computer Lab", ("Projector", "LabPCs")),
    ]

    instructors = [
        Instructor(
            "I1",
            "Dr. One",
            unavailable_slots=(3,),
            preferred_slots=(0, 1),
        ),
        Instructor(
            "I2",
            "Dr. Two",
            unavailable_slots=(),
            preferred_slots=(1, 2),
        ),
    ]

    groups = [
        StudentGroup("G1", "Group 1", 30, 1),
        StudentGroup("G2", "Group 2", 20, 2),
    ]

    sessions = [
        Session(
            "S1", "CS101", "Intro AI", "Lecture",
            "I1", "G1", "Lecture Hall", ("Projector",)
        ),
        Session(
            "S2", "CS102", "Logic", "Lecture",
            "I2", "G1", "Lecture Hall", ("Projector",)
        ),
        Session(
            "S3", "CS103", "AI Lab", "Lab",
            "I1", "G2", "Computer Lab", ("LabPCs",)
        ),
        Session(
            "S4", "CS104", "DB Lab", "Lab",
            "I2", "G2", "Computer Lab", ("LabPCs",)
        ),
    ]

    return ProblemInstance(
        name="MiniTest",
        days=days,
        periods_per_day=2,
        timeslots=slots,
        rooms=rooms,
        instructors=instructors,
        groups=groups,
        sessions=sessions,
        weights=ConstraintWeights(1.0, 1.0, 0.5),
    )


class TestTimetablingSystem(unittest.TestCase):
    """Test suite for the faculty timetabling system."""

    # =========================================================
    # Domain Filtering
    # =========================================================

    def test_domain_filtering_enforces_capacity_equipment_and_unavailability(
        self,
    ) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        self.assertEqual(
            set(domains[0]),
            {(0, "R1"), (1, "R1"), (2, "R1")},
        )

        self.assertEqual(
            set(domains[2]),
            {(0, "R2"), (1, "R2"), (2, "R2")},
        )

    # =========================================================
    # Evaluation
    # =========================================================

    def test_lexicographic_dominance_and_clash_counting(self) -> None:

        inst = _make_mini_instance()

        feasible_chrom = [
            (0, "R1"),
            (1, "R1"),
            (2, "R2"),
            (3, "R2"),
        ]

        clashing_chrom = [
            (0, "R1"),
            (0, "R1"),
            (2, "R2"),
            (3, "R2"),
        ]

        ev_ok = evaluate_schedule(inst, feasible_chrom)

        ev_bad = evaluate_schedule(
            inst,
            clashing_chrom,
            collect_details=True,
        )

        self.assertEqual(ev_ok.hard_violations, 0)
        self.assertTrue(ev_ok.is_feasible)

        self.assertEqual(ev_bad.hard_violations, 2)
        self.assertTrue(dominates(ev_ok, ev_bad))

    # =========================================================
    # Manual Timetable Modification
    # =========================================================

    def test_manual_clash_interception_rejects_conflicts_and_accepts_valid(
        self,
    ) -> None:

        inst = _make_mini_instance()

        chrom = [
            (0, "R1"),
            (1, "R1"),
            (2, "R2"),
            (3, "R2"),
        ]

        ok, reasons, _ = validate_manual_change(
            inst,
            chrom,
            1,
            (0, "R1"),
        )

        self.assertFalse(ok)

        self.assertTrue(
            any("Room clash" in reason for reason in reasons)
        )

        self.assertTrue(
            any("Student group clash" in reason for reason in reasons)
        )

        ok2, reasons2, new_ev = validate_manual_change(
            inst,
            chrom,
            1,
            (2, "R1"),
        )

        self.assertTrue(ok2)
        self.assertEqual(reasons2, [])
        self.assertIsNotNone(new_ev)

        self.assertEqual(
            new_ev.hard_violations,  # type: ignore[union-attr]
            0,
        )

    # =========================================================
    # Genetic Algorithm and Memetic Algorithm
    # =========================================================

    def test_ga_and_ma_respect_evaluation_budget(self) -> None:

        inst = generate_socha_small(seed=101)
        budget = 300

        ga_res = run_ga(
            inst,
            GAConfig(
                population_size=20,
                max_evaluations=budget,
                seed=7,
            ),
        )

        ma_res = run_ma(
            inst,
            MAConfig(
                population_size=20,
                max_evaluations=budget,
                local_search_depth=3,
                seed=7,
            ),
        )

        self.assertLessEqual(ga_res.evaluations_used, budget)
        self.assertLessEqual(ma_res.evaluations_used, budget)

        self.assertEqual(
            ga_res.ga_evaluations + ga_res.local_search_evaluations,
            ga_res.evaluations_used,
        )

        self.assertEqual(
            ma_res.ga_evaluations + ma_res.local_search_evaluations,
            ma_res.evaluations_used,
        )

        self.assertEqual(len(ga_res.best_chromosome), len(inst.sessions))
        self.assertEqual(len(ma_res.best_chromosome), len(inst.sessions))

    # =========================================================
    # Automatic Rescheduling
    # =========================================================

    def test_reschedule_repairs_clash_minimally(self) -> None:

        inst = _make_mini_instance()

        clashing = [
            (0, "R1"),
            (0, "R1"),
            (2, "R2"),
            (3, "R2"),
        ]

        updated, ev, moved, unresolved = reschedule_affected_sessions(
            inst,
            clashing,
        )

        self.assertEqual(ev.hard_violations, 0)
        self.assertEqual(unresolved, [])
        self.assertTrue(len(moved) >= 1)

        self.assertEqual(updated[2], (2, "R2"))
        self.assertEqual(updated[3], (3, "R2"))

    # =========================================================
    # ProblemInstance Validation
    # =========================================================

    def test_valid_problem_instance_has_no_validation_errors(self) -> None:

        inst = _make_mini_instance()

        self.assertEqual(inst.validate(), [])

    def test_problem_instance_detects_unknown_references(self) -> None:

        original = _make_mini_instance()

        invalid_session = Session(
            "S5",
            "CS105",
            "Invalid Session",
            "Lecture",
            "UNKNOWN_INSTRUCTOR",
            "UNKNOWN_GROUP",
            "Lecture Hall",
            ("Projector",),
        )

        inst = ProblemInstance(
            name=original.name,
            days=original.days,
            periods_per_day=original.periods_per_day,
            timeslots=original.timeslots,
            rooms=original.rooms,
            instructors=original.instructors,
            groups=original.groups,
            sessions=original.sessions + [invalid_session],
            weights=original.weights,
        )

        errors = inst.validate()

        self.assertTrue(
            any("UNKNOWN_INSTRUCTOR" in error for error in errors)
        )

        self.assertTrue(
            any("UNKNOWN_GROUP" in error for error in errors)
        )

    def test_problem_instance_detects_duplicate_ids(self) -> None:

        original = _make_mini_instance()

        duplicate_room = Room(
            "R1",
            "Duplicate Room",
            50,
            "Lecture Hall",
            ("Projector",),
        )

        inst = ProblemInstance(
            name=original.name,
            days=original.days,
            periods_per_day=original.periods_per_day,
            timeslots=original.timeslots,
            rooms=original.rooms + [duplicate_room],
            instructors=original.instructors,
            groups=original.groups,
            sessions=original.sessions,
            weights=original.weights,
        )

        errors = inst.validate()

        self.assertTrue(
            any("Duplicate room ID" in error for error in errors)
        )

    # =========================================================
    # Constraint Weights
    # =========================================================

    def test_constraint_weights_accept_valid_values(self) -> None:

        weights = ConstraintWeights(
            student_gap_weight=1.5,
            workload_variance_weight=1.0,
            preference_penalty_weight=0.5,
        )

        self.assertEqual(weights.validate(), [])

    def test_constraint_weights_reject_negative_values(self) -> None:

        weights = ConstraintWeights(
            student_gap_weight=-1.0,
            workload_variance_weight=1.0,
            preference_penalty_weight=0.5,
        )

        errors = weights.validate()

        self.assertTrue(
            any("cannot be negative" in error for error in errors)
        )

    def test_constraint_weights_reject_non_finite_values(self) -> None:

        weights = ConstraintWeights(
            student_gap_weight=math.nan,
            workload_variance_weight=math.inf,
            preference_penalty_weight=0.5,
        )

        errors = weights.validate()

        self.assertGreaterEqual(len(errors), 2)

    # =========================================================
    # JSON Serialization
    # =========================================================

    def test_problem_instance_json_roundtrip(self) -> None:

        inst = _make_mini_instance()

        with tempfile.TemporaryDirectory() as tmpdir:

            json_path = Path(tmpdir) / "instance.json"

            inst.save_json(json_path)

            loaded = ProblemInstance.load_json(json_path)

            self.assertEqual(loaded.name, inst.name)
            self.assertEqual(loaded.days, inst.days)

            self.assertEqual(
                loaded.periods_per_day,
                inst.periods_per_day,
            )

            self.assertEqual(len(loaded.timeslots), len(inst.timeslots))
            self.assertEqual(len(loaded.rooms), len(inst.rooms))
            self.assertEqual(len(loaded.instructors), len(inst.instructors))
            self.assertEqual(len(loaded.groups), len(inst.groups))
            self.assertEqual(len(loaded.sessions), len(inst.sessions))

            self.assertEqual(
                loaded.weights.to_dict(),
                inst.weights.to_dict(),
            )

    # =========================================================
    # SQLite Persistence
    # =========================================================

    def test_database_roundtrip(self) -> None:

        inst = generate_bue_faculty(seed=202)

        with tempfile.TemporaryDirectory() as tmpdir:

            db_path = Path(tmpdir) / "test.db"

            db = DatabaseManager(db_path)

            db.save_instance(inst)

            loaded = db.load_instance()

            self.assertEqual(loaded.name, inst.name)
            self.assertEqual(len(loaded.sessions), len(inst.sessions))
            self.assertEqual(len(loaded.rooms), len(inst.rooms))
            self.assertEqual(len(loaded.instructors), len(inst.instructors))

    def test_database_empty_state(self) -> None:

        with tempfile.TemporaryDirectory() as tmpdir:

            db = DatabaseManager(Path(tmpdir) / "empty.db")

            self.assertFalse(db.has_instance())

            with self.assertRaises(ValueError):
                db.load_instance()

    def test_database_weights_persistence(self) -> None:

        inst = _make_mini_instance()

        with tempfile.TemporaryDirectory() as tmpdir:

            db = DatabaseManager(Path(tmpdir) / "weights.db")

            db.save_instance(inst)

            updated_weights = ConstraintWeights(
                student_gap_weight=1.5,
                workload_variance_weight=2.0,
                preference_penalty_weight=0.75,
            )

            db.update_weights(updated_weights)

            loaded = db.load_instance()

            self.assertEqual(
                loaded.weights.to_dict(),
                updated_weights.to_dict(),
            )

    def test_database_run_history(self) -> None:

        with tempfile.TemporaryDirectory() as tmpdir:

            db = DatabaseManager(Path(tmpdir) / "history.db")

            result = OptimizationResult(
                algorithm="GA",
                instance_name="MiniTest",
                best_chromosome=[
                    (0, "R1"),
                    (1, "R1"),
                    (2, "R2"),
                    (3, "R2"),
                ],
                best_evaluation=EvaluationResult(
                    hard_violations=0,
                    soft_penalty=12.5,
                ),
                best_feasible_found=True,
                evaluations_used=300,
                runtime_seconds=1.25,
                peak_memory_mb=2.5,
                history=[],
                parameters={"population_size": 20},
                seed=7,
                ga_evaluations=300,
                local_search_evaluations=0,
            )

            db.record_run_result(result)

            records = db.list_run_results()

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["algorithm"], "GA")
            self.assertEqual(records[0]["instance_name"], "MiniTest")
            self.assertEqual(records[0]["hard_violations"], 0)

            self.assertAlmostEqual(
                records[0]["soft_penalty"],
                12.5,
            )

            self.assertEqual(
                records[0]["parameters"]["population_size"],
                20,
            )

    # =========================================================
    # MA Configuration
    # =========================================================

    def test_ma_config_accepts_valid_parameters(self) -> None:

        config = MAConfig(
            population_size=20,
            max_evaluations=500,
            crossover_rate=0.8,
            mutation_rate=0.05,
            tournament_size=3,
            local_search_depth=5,
            neighborhood_sample_limit=10,
            seed=42,
        )

        config.validate()

    def test_ma_config_rejects_invalid_population_size(self) -> None:

        with self.assertRaises(ValueError):
            MAConfig(population_size=1).validate()

    def test_ma_config_rejects_insufficient_evaluation_budget(self) -> None:

        with self.assertRaises(ValueError):

            MAConfig(
                population_size=20,
                max_evaluations=19,
            ).validate()

    def test_ma_config_rejects_invalid_rates(self) -> None:

        invalid_configs = [
            MAConfig(crossover_rate=-0.1),
            MAConfig(crossover_rate=1.1),
            MAConfig(crossover_rate=math.nan),
            MAConfig(mutation_rate=-0.1),
            MAConfig(mutation_rate=1.1),
            MAConfig(mutation_rate=math.inf),
        ]

        for config in invalid_configs:

            with self.subTest(config=config):

                with self.assertRaises(ValueError):
                    config.validate()

    def test_ma_config_rejects_invalid_search_parameters(self) -> None:

        invalid_configs = [
            MAConfig(tournament_size=1),
            MAConfig(local_search_depth=0),
            MAConfig(neighborhood_sample_limit=0),
        ]

        for config in invalid_configs:

            with self.subTest(config=config):

                with self.assertRaises(ValueError):
                    config.validate()

    def test_ma_config_rejects_non_integer_seed(self) -> None:

        config = MAConfig(seed=3.14)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            config.validate()

    # =========================================================
    # Local Search Diagnostics
    # =========================================================

    def test_local_search_diagnostics_initial_state(self) -> None:

        diagnostics = create_local_search_diagnostics()

        expected_keys = {
            "local_search_calls",
            "local_search_steps",
            "shift_evaluations",
            "swap_evaluations",
            "hard_improving_neighbors",
            "soft_only_improving_neighbors",
            "successful_calls",
            "unsuccessful_calls",
        }

        self.assertEqual(set(diagnostics), expected_keys)

        self.assertTrue(
            all(value == 0 for value in diagnostics.values())
        )

    # =========================================================
    # Local Search Input Validation
    # =========================================================

    def test_local_search_rejects_mismatched_domains(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]

        with self.assertRaises(ValueError):

            lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=evaluate_schedule(inst, chromosome),
                max_steps=2,
                sample_limit=5,
                domains=domains[:-1],
                domain_sets=[set(domain) for domain in domains],
                remaining_budget=20,
                tracker=GlobalTracker(),
                rng=random.Random(42),
            )

    def test_local_search_rejects_empty_session_domain(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]

        invalid_domains = [list(domain) for domain in domains]
        invalid_domains[0] = []

        with self.assertRaises(ValueError):

            lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=evaluate_schedule(inst, chromosome),
                max_steps=2,
                sample_limit=5,
                domains=invalid_domains,
                domain_sets=[set(domain) for domain in domains],
                remaining_budget=20,
                tracker=GlobalTracker(),
                rng=random.Random(42),
            )

    def test_local_search_rejects_assignment_outside_domain(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]
        chromosome[0] = (999, "INVALID_ROOM")

        with self.assertRaises(ValueError):

            lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=EvaluationResult(0, 0.0),
                max_steps=2,
                sample_limit=5,
                domains=domains,
                domain_sets=[set(domain) for domain in domains],
                remaining_budget=20,
                tracker=GlobalTracker(),
                rng=random.Random(42),
            )

    def test_local_search_rejects_invalid_limits(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]

        common_args = {
            "instance": inst,
            "chromosome": chromosome,
            "current_eval": evaluate_schedule(inst, chromosome),
            "domains": domains,
            "domain_sets": [set(domain) for domain in domains],
            "remaining_budget": 20,
            "tracker": GlobalTracker(),
            "rng": random.Random(42),
        }

        invalid_parameters = [
            {"max_steps": 0, "sample_limit": 5},
            {"max_steps": 2, "sample_limit": 0},
            {"max_steps": 2, "sample_limit": 5, "remaining_budget": -1},
        ]

        for parameters in invalid_parameters:

            args = {
                **common_args,
                "max_steps": parameters.get("max_steps", 2),
                "sample_limit": parameters.get("sample_limit", 5),
                "remaining_budget": parameters.get(
                    "remaining_budget", 20
                ),
            }

            with self.subTest(parameters=parameters):

                with self.assertRaises(ValueError):
                    lexicographic_local_search(**args)

    def test_local_search_rejects_negative_progress_offset(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]

        with self.assertRaises(ValueError):

            lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=evaluate_schedule(inst, chromosome),
                max_steps=2,
                sample_limit=5,
                domains=domains,
                domain_sets=[set(domain) for domain in domains],
                remaining_budget=20,
                tracker=GlobalTracker(),
                rng=random.Random(42),
                progress_offset=-1,
            )

    # =========================================================
    # Local Search Budget and Cancellation
    # =========================================================

    def test_local_search_returns_without_evaluation_when_budget_is_zero(
        self,
    ) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]
        current_eval = evaluate_schedule(inst, chromosome)

        diagnostics = create_local_search_diagnostics()

        updated, updated_eval, used = lexicographic_local_search(
            instance=inst,
            chromosome=chromosome,
            current_eval=current_eval,
            max_steps=3,
            sample_limit=5,
            domains=domains,
            domain_sets=[set(domain) for domain in domains],
            remaining_budget=0,
            tracker=GlobalTracker(),
            rng=random.Random(42),
            diagnostics=diagnostics,
        )

        self.assertEqual(updated, chromosome)
        self.assertEqual(updated_eval, current_eval)
        self.assertEqual(used, 0)

        self.assertEqual(diagnostics["local_search_calls"], 1)
        self.assertEqual(diagnostics["unsuccessful_calls"], 1)
        self.assertEqual(diagnostics["successful_calls"], 0)

    def test_local_search_stops_when_cancellation_is_requested(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]
        current_eval = evaluate_schedule(inst, chromosome)

        stop_event = threading.Event()
        stop_event.set()

        diagnostics = create_local_search_diagnostics()

        _, _, used = lexicographic_local_search(
            instance=inst,
            chromosome=chromosome,
            current_eval=current_eval,
            max_steps=3,
            sample_limit=5,
            domains=domains,
            domain_sets=[set(domain) for domain in domains],
            remaining_budget=20,
            tracker=GlobalTracker(),
            rng=random.Random(42),
            stop_event=stop_event,
            diagnostics=diagnostics,
        )

        self.assertEqual(used, 0)
        self.assertEqual(diagnostics["local_search_steps"], 0)
        self.assertEqual(diagnostics["unsuccessful_calls"], 1)

    # =========================================================
    # Local Search Shift Improvement
    # =========================================================

    def test_local_search_accepts_first_improving_shift(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [domain[0] for domain in domains]

        current_eval = EvaluationResult(
            hard_violations=0,
            soft_penalty=10.0,
        )

        improved_eval = EvaluationResult(
            hard_violations=0,
            soft_penalty=5.0,
        )

        diagnostics = create_local_search_diagnostics()

        class DeterministicRandom:

            def shuffle(self, values):
                pass

            def random(self):
                return 0.0

            def choice(self, values):
                return values[0]

        tracker = GlobalTracker()

        with patch(
            "src.ma.evaluate_schedule",
            return_value=improved_eval,
        ) as mocked_evaluate:

            updated, updated_eval, used = lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=current_eval,
                max_steps=1,
                sample_limit=5,
                domains=domains,
                domain_sets=[set(domain) for domain in domains],
                remaining_budget=10,
                tracker=tracker,
                rng=DeterministicRandom(),  # type: ignore[arg-type]
                diagnostics=diagnostics,
            )

        self.assertEqual(mocked_evaluate.call_count, 1)
        self.assertEqual(used, 1)
        self.assertNotEqual(updated, chromosome)
        self.assertEqual(updated_eval.soft_penalty, 5.0)

        self.assertEqual(diagnostics["local_search_calls"], 1)
        self.assertEqual(diagnostics["local_search_steps"], 1)
        self.assertEqual(diagnostics["shift_evaluations"], 1)
        self.assertEqual(diagnostics["successful_calls"], 1)
        self.assertEqual(diagnostics["unsuccessful_calls"], 0)

    # =========================================================
    # Local Search Swap Improvement
    # =========================================================

    def test_local_search_accepts_first_improving_swap(self) -> None:

        inst = _make_mini_instance()
        domains = build_domain_map(inst)

        chromosome = [
            domains[0][0],
            domains[1][1],
            domains[2][0],
            domains[3][0],
        ]

        current_eval = EvaluationResult(
            hard_violations=0,
            soft_penalty=10.0,
        )

        improved_eval = EvaluationResult(
            hard_violations=0,
            soft_penalty=5.0,
        )

        diagnostics = create_local_search_diagnostics()

        class SwapFirstRandom:

            def shuffle(self, values):
                # Force Swap to be attempted before Shift.
                if values == ["shift", "swap"]:
                    values.reverse()

            def random(self):
                return 0.0

            def choice(self, values):
                return values[0]

        tracker = GlobalTracker()

        with patch(
            "src.ma.evaluate_schedule",
            return_value=improved_eval,
        ) as mocked_evaluate:

            updated, updated_eval, used = lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=current_eval,
                max_steps=1,
                sample_limit=5,
                domains=domains,
                domain_sets=[set(domain) for domain in domains],
                remaining_budget=10,
                tracker=tracker,
                rng=SwapFirstRandom(),  # type: ignore[arg-type]
                diagnostics=diagnostics,
            )

        self.assertEqual(mocked_evaluate.call_count, 1)
        self.assertEqual(used, 1)

        # The first two sessions must exchange their assignments.
        self.assertEqual(updated[0], chromosome[1])
        self.assertEqual(updated[1], chromosome[0])

        self.assertEqual(updated_eval.soft_penalty, 5.0)

        self.assertEqual(diagnostics["local_search_calls"], 1)
        self.assertEqual(diagnostics["local_search_steps"], 1)
        self.assertEqual(diagnostics["swap_evaluations"], 1)
        self.assertEqual(diagnostics["shift_evaluations"], 0)
        self.assertEqual(diagnostics["successful_calls"], 1)
        self.assertEqual(diagnostics["unsuccessful_calls"], 0)

    # =========================================================
    # Local Search: No Valid Swap Partner
    # =========================================================

    def test_local_search_skips_swap_without_valid_partner(self) -> None:

        inst = _make_mini_instance()

        original_domains = build_domain_map(inst)

        # Give every session exactly one valid assignment.
        # All assignments are different, so no pair can exchange
        # genes while remaining inside both destination domains.
        domains = [
            [original_domains[0][0]],
            [original_domains[1][1]],
            [original_domains[2][0]],
            [original_domains[3][1]],
        ]

        domain_sets = [
            set(domain)
            for domain in domains
        ]

        chromosome = [
            domain[0]
            for domain in domains
        ]

        current_eval = EvaluationResult(
            hard_violations=0,
            soft_penalty=10.0,
        )

        diagnostics = create_local_search_diagnostics()

        class SwapFirstRandom:

            def shuffle(self, values):
                if values == ["shift", "swap"]:
                    values.reverse()

        with patch(
            "src.ma.evaluate_schedule",
        ) as mocked_evaluate:

            updated, updated_eval, used = lexicographic_local_search(
                instance=inst,
                chromosome=chromosome,
                current_eval=current_eval,
                max_steps=1,
                sample_limit=5,
                domains=domains,
                domain_sets=domain_sets,
                remaining_budget=10,
                tracker=GlobalTracker(),
                rng=SwapFirstRandom(),  # type: ignore[arg-type]
                diagnostics=diagnostics,
            )

        # No valid Shift or Swap neighbor exists.
        mocked_evaluate.assert_not_called()

        self.assertEqual(updated, chromosome)
        self.assertEqual(updated_eval, current_eval)
        self.assertEqual(used, 0)

        self.assertEqual(diagnostics["swap_evaluations"], 0)
        self.assertEqual(diagnostics["shift_evaluations"], 0)
        self.assertEqual(diagnostics["successful_calls"], 0)
        self.assertEqual(diagnostics["unsuccessful_calls"], 1)

    # =========================================================
    # MA Cancellation
    # =========================================================

    def test_ma_raises_error_when_cancelled_before_initial_population(
        self,
    ) -> None:

        inst = _make_mini_instance()

        stop_event = threading.Event()
        stop_event.set()

        with self.assertRaises(RuntimeError):

            run_ma(
                inst,
                MAConfig(
                    population_size=4,
                    max_evaluations=20,
                    seed=42,
                ),
                stop_event=stop_event,
            )

    def test_ma_returns_partial_initial_population_when_cancelled(
        self,
    ) -> None:

        inst = _make_mini_instance()

        class CancelAfterFirstEvaluation:

            def __init__(self):
                self.calls = 0

            def is_set(self):
                self.calls += 1

                # First initialization iteration proceeds.
                # The second iteration requests cancellation.
                return self.calls >= 2

        stop_event = CancelAfterFirstEvaluation()

        result = run_ma(
            inst,
            MAConfig(
                population_size=4,
                max_evaluations=20,
                seed=42,
            ),
            stop_event=stop_event,  # type: ignore[arg-type]
        )

        self.assertEqual(result.evaluations_used, 1)
        self.assertEqual(result.ga_evaluations, 1)
        self.assertEqual(result.local_search_evaluations, 0)

        self.assertEqual(len(result.best_chromosome), len(inst.sessions))
        self.assertEqual(len(result.history), 1)

        self.assertEqual(
            result.evaluations_used,
            result.ga_evaluations + result.local_search_evaluations,
        )


if __name__ == "__main__":
    unittest.main()

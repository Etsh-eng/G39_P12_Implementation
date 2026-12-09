"""
Data models and SQLite persistence for the Faculty Timetable Scheduling System.

Defines the domain entities (Timeslot, Room, Instructor, StudentGroup, Session),
constraint weights, problem instance container, optimization results, and the
SQLite DatabaseManager used by the GUI and experiment runner.
"""

from __future__ import annotations

import json
import math
import sqlite3

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


# =============================================================
# Type Definitions
# =============================================================

# A chromosome gene: (timeslot_id, room_id)
Gene = Tuple[int, str]

# A chromosome represents one complete timetable.
Chromosome = List[Gene]


# =============================================================
# Domain Models
# =============================================================

@dataclass(frozen=True)
class Timeslot:
    """Represents a single weekly scheduling period."""

    id: int
    day: str
    period: int
    label: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize timeslot fields into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "day": self.day,
            "period": self.period,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Timeslot":
        """Construct a Timeslot instance from a dictionary."""
        return cls(
            id=int(data["id"]),
            day=str(data["day"]),
            period=int(data["period"]),
            label=str(data["label"]),
        )


@dataclass(frozen=True)
class Room:
    """Represents a classroom or laboratory."""

    id: str
    name: str
    capacity: int
    room_type: str
    equipment: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize room fields into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "capacity": self.capacity,
            "room_type": self.room_type,
            "equipment": list(self.equipment),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Room":
        """Construct a Room instance from a dictionary."""
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            capacity=int(data["capacity"]),
            room_type=str(data["room_type"]),
            equipment=tuple(
                str(item)
                for item in data.get("equipment", [])
            ),
        )


@dataclass(frozen=True)
class Instructor:
    """Represents a faculty member with availability and preferences."""

    id: str
    name: str
    unavailable_slots: Tuple[int, ...] = field(default_factory=tuple)
    preferred_slots: Tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize instructor fields into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "unavailable_slots": list(self.unavailable_slots),
            "preferred_slots": list(self.preferred_slots),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Instructor":
        """Construct an Instructor instance from a dictionary."""
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            unavailable_slots=tuple(
                int(t)
                for t in data.get("unavailable_slots", [])
            ),
            preferred_slots=tuple(
                int(t)
                for t in data.get("preferred_slots", [])
            ),
        )


@dataclass(frozen=True)
class StudentGroup:
    """Represents a student cohort or academic level."""

    id: str
    name: str
    size: int
    level: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """Serialize student group fields into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "size": self.size,
            "level": self.level,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StudentGroup":
        """Construct a StudentGroup instance from a dictionary."""
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            size=int(data["size"]),
            level=int(data.get("level", 1)),
        )


@dataclass(frozen=True)
class Session:
    """Represents a schedulable academic event."""

    id: str
    course_code: str
    course_name: str
    session_type: str
    instructor_id: str
    group_id: str
    required_room_type: str
    required_equipment: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize session fields into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "course_code": self.course_code,
            "course_name": self.course_name,
            "session_type": self.session_type,
            "instructor_id": self.instructor_id,
            "group_id": self.group_id,
            "required_room_type": self.required_room_type,
            "required_equipment": list(self.required_equipment),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Session":
        """Construct a Session instance from a dictionary."""
        return cls(
            id=str(data["id"]),
            course_code=str(data["course_code"]),
            course_name=str(data["course_name"]),
            session_type=str(data["session_type"]),
            instructor_id=str(data["instructor_id"]),
            group_id=str(data["group_id"]),
            required_room_type=str(data["required_room_type"]),
            required_equipment=tuple(
                str(item)
                for item in data.get("required_equipment", [])
            ),
        )


# =============================================================
# Constraint Weights
# =============================================================

@dataclass
class ConstraintWeights:
    """Configurable weights for the soft constraint penalty Q(X)."""

    student_gap_weight: float = 1.0
    workload_variance_weight: float = 1.0
    preference_penalty_weight: float = 0.5

    def validate(self) -> List[str]:
        """Check that all weights are finite and non-negative."""

        errors: List[str] = []

        weights = {
            "student_gap_weight": self.student_gap_weight,
            "workload_variance_weight": self.workload_variance_weight,
            "preference_penalty_weight": self.preference_penalty_weight,
        }

        for name, value in weights.items():

            if not math.isfinite(value):
                errors.append(
                    f"{name} must be a finite number."
                )

            elif value < 0:
                errors.append(
                    f"{name} cannot be negative."
                )

        return errors

    def to_dict(self) -> Dict[str, float]:
        """Serialize soft constraint weights into a dictionary."""
        return {
            "student_gap_weight": float(self.student_gap_weight),
            "workload_variance_weight": float(
                self.workload_variance_weight
            ),
            "preference_penalty_weight": float(
                self.preference_penalty_weight
            ),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintWeights":
        """Construct ConstraintWeights from a dictionary with defaults."""
        return cls(
            student_gap_weight=float(
                data.get("student_gap_weight", 1.0)
            ),
            workload_variance_weight=float(
                data.get("workload_variance_weight", 1.0)
            ),
            preference_penalty_weight=float(
                data.get("preference_penalty_weight", 0.5)
            ),
        )


# =============================================================
# Evaluation and Optimization Results
# =============================================================

@dataclass
class EvaluationResult:
    """Stores lexicographic fitness F(X) = (H(X), Q(X))."""

    hard_violations: int
    soft_penalty: float
    student_gap_penalty: float = 0.0
    workload_variance_penalty: float = 0.0
    preference_penalty: float = 0.0
    clash_details: List[str] = field(default_factory=list)

    @property
    def score(self) -> Tuple[int, float]:
        """Return the lexicographic fitness tuple."""

        return (
            self.hard_violations,
            self.soft_penalty,
        )

    @property
    def is_feasible(self) -> bool:
        """Return True when no hard-constraint violations exist."""

        return self.hard_violations == 0


@dataclass
class OptimizationResult:
    """Captures outputs and telemetry for one solver run."""

    algorithm: str
    instance_name: str
    best_chromosome: Chromosome
    best_evaluation: EvaluationResult
    best_feasible_found: bool
    evaluations_used: int
    runtime_seconds: float
    peak_memory_mb: float
    history: List[Dict[str, Any]]
    parameters: Dict[str, Any]

    seed: Optional[int] = None
    ga_evaluations: int = 0
    local_search_evaluations: int = 0


# =============================================================
# Problem Instance
# =============================================================

class ProblemInstance:
    """
    Complete faculty timetabling problem instance.

    Encapsulates:
    - Timeslots T
    - Rooms R
    - Instructors
    - Student groups
    - Sessions S
    - Soft constraint weights
    """

    def __init__(
        self,
        name: str,
        days: List[str],
        periods_per_day: int,
        timeslots: List[Timeslot],
        rooms: List[Room],
        instructors: List[Instructor],
        groups: List[StudentGroup],
        sessions: List[Session],
        weights: Optional[ConstraintWeights] = None,
    ) -> None:
        """Initialize a ProblemInstance with entities and soft constraint weights."""

        self.name = name
        self.days = list(days)
        self.periods_per_day = int(periods_per_day)

        self.timeslots = list(timeslots)
        self.rooms = list(rooms)
        self.instructors = list(instructors)
        self.groups = list(groups)
        self.sessions = list(sessions)

        self.weights = (
            weights
            if weights is not None
            else ConstraintWeights()
        )

        self.rebuild_indices()

    def rebuild_indices(self) -> None:
        """Rebuild fast dictionary lookups."""

        self.timeslot_by_id = {
            t.id: t
            for t in self.timeslots
        }

        self.room_by_id = {
            r.id: r
            for r in self.rooms
        }

        self.instructor_by_id = {
            i.id: i
            for i in self.instructors
        }

        self.group_by_id = {
            g.id: g
            for g in self.groups
        }

        self.session_index_by_id = {
            s.id: idx
            for idx, s in enumerate(self.sessions)
        }

    def validate(self) -> List[str]:
        """
        Validate structural integrity and entity relationships.

        Returns a list of validation errors.
        """

        errors: List[str] = []

        # -----------------------------------------------------
        # Basic Instance Configuration
        # -----------------------------------------------------

        if not self.name.strip():
            errors.append("Instance name cannot be empty.")

        if not self.days:
            errors.append("Instance has no days defined.")

        if len(set(self.days)) != len(self.days):
            errors.append("Duplicate day names detected.")

        if self.periods_per_day < 1:
            errors.append(
                "periods_per_day must be at least 1."
            )

        if not self.timeslots:
            errors.append("Instance has no timeslots defined.")

        if not self.rooms:
            errors.append("Instance has no rooms defined.")

        if not self.instructors:
            errors.append("Instance has no instructors defined.")

        if not self.groups:
            errors.append("Instance has no student groups defined.")

        if not self.sessions:
            errors.append("Instance has no sessions defined.")

        # -----------------------------------------------------
        # Duplicate ID Detection
        # -----------------------------------------------------

        def check_unique_ids(
            entities: List[Any],
            entity_name: str,
        ) -> None:
            """Check that all entity IDs in a collection are unique."""

            seen = set()

            for entity in entities:

                if entity.id in seen:
                    errors.append(
                        f"Duplicate {entity_name} ID: {entity.id}"
                    )

                seen.add(entity.id)

        check_unique_ids(self.timeslots, "timeslot")
        check_unique_ids(self.rooms, "room")
        check_unique_ids(self.instructors, "instructor")
        check_unique_ids(self.groups, "student group")
        check_unique_ids(self.sessions, "session")

        # -----------------------------------------------------
        # Timeslot Validation
        # -----------------------------------------------------

        valid_timeslot_ids = {
            timeslot.id
            for timeslot in self.timeslots
        }

        occupied_day_periods = set()

        for timeslot in self.timeslots:

            if timeslot.day not in self.days:
                errors.append(
                    f"Timeslot {timeslot.id} references "
                    f"unknown day '{timeslot.day}'."
                )

            if not (
                1 <= timeslot.period <= self.periods_per_day
            ):
                errors.append(
                    f"Timeslot {timeslot.id} has an invalid period."
                )

            key = (
                timeslot.day,
                timeslot.period,
            )

            if key in occupied_day_periods:
                errors.append(
                    f"Duplicate timeslot for "
                    f"{timeslot.day}, period {timeslot.period}."
                )

            occupied_day_periods.add(key)

        # -----------------------------------------------------
        # Room Validation
        # -----------------------------------------------------

        for room in self.rooms:

            if room.capacity <= 0:
                errors.append(
                    f"Room {room.id} must have positive capacity."
                )

            if not room.room_type.strip():
                errors.append(
                    f"Room {room.id} has an empty room type."
                )

        # -----------------------------------------------------
        # Student Group Validation
        # -----------------------------------------------------

        for group in self.groups:

            if group.size <= 0:
                errors.append(
                    f"Student group {group.id} must have positive size."
                )

            if group.level < 1:
                errors.append(
                    f"Student group {group.id} has an invalid level."
                )

        # -----------------------------------------------------
        # Instructor Validation
        # -----------------------------------------------------

        for instructor in self.instructors:

            for slot_id in (
                instructor.unavailable_slots
                + instructor.preferred_slots
            ):

                if slot_id not in valid_timeslot_ids:
                    errors.append(
                        f"Instructor {instructor.id} references "
                        f"unknown timeslot {slot_id}."
                    )

        # -----------------------------------------------------
        # Session Referential Integrity
        # -----------------------------------------------------

        for session in self.sessions:

            if session.instructor_id not in self.instructor_by_id:
                errors.append(
                    f"Session {session.id} references unknown "
                    f"instructor '{session.instructor_id}'."
                )

            if session.group_id not in self.group_by_id:
                errors.append(
                    f"Session {session.id} references unknown "
                    f"group '{session.group_id}'."
                )

            if not session.course_code.strip():
                errors.append(
                    f"Session {session.id} has an empty course code."
                )

            if not session.course_name.strip():
                errors.append(
                    f"Session {session.id} has an empty course name."
                )

        # -----------------------------------------------------
        # Constraint Weight Validation
        # -----------------------------------------------------

        errors.extend(
            self.weights.validate()
        )

        return errors

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the full problem instance."""

        return {
            "name": self.name,
            "days": self.days,
            "periods_per_day": self.periods_per_day,
            "timeslots": [
                t.to_dict()
                for t in self.timeslots
            ],
            "rooms": [
                r.to_dict()
                for r in self.rooms
            ],
            "instructors": [
                i.to_dict()
                for i in self.instructors
            ],
            "groups": [
                g.to_dict()
                for g in self.groups
            ],
            "sessions": [
                s.to_dict()
                for s in self.sessions
            ],
            "weights": self.weights.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
    ) -> "ProblemInstance":
        """Construct a ProblemInstance from a serialized dictionary."""

        return cls(
            name=str(data["name"]),
            days=[
                str(d)
                for d in data["days"]
            ],
            periods_per_day=int(
                data["periods_per_day"]
            ),
            timeslots=[
                Timeslot.from_dict(t)
                for t in data["timeslots"]
            ],
            rooms=[
                Room.from_dict(r)
                for r in data["rooms"]
            ],
            instructors=[
                Instructor.from_dict(i)
                for i in data["instructors"]
            ],
            groups=[
                StudentGroup.from_dict(g)
                for g in data["groups"]
            ],
            sessions=[
                Session.from_dict(s)
                for s in data["sessions"]
            ],
            weights=ConstraintWeights.from_dict(
                data.get("weights", {})
            ),
        )

    def save_json(self, path: str | Path) -> None:
        """Save the instance as formatted JSON."""

        errors = self.validate()

        if errors:
            raise ValueError(
                "Cannot save invalid problem instance:\n"
                + "\n".join(errors)
            )

        file_path = Path(path)
        file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with file_path.open(
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                self.to_dict(),
                handle,
                indent=2,
            )

    @classmethod
    def load_json(
        cls,
        path: str | Path,
    ) -> "ProblemInstance":
        """Load and validate a ProblemInstance from a JSON file."""

        file_path = Path(path)

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as handle:

            data = json.load(handle)

        instance = cls.from_dict(data)

        errors = instance.validate()

        if errors:
            raise ValueError(
                "Loaded problem instance is invalid:\n"
                + "\n".join(errors)
            )

        return instance


# =============================================================
# SQLite Database Manager
# =============================================================

class DatabaseManager:
    """
    SQLite persistence layer for academic data, constraint weights,
    and optimization run logs.
    """

    def __init__(
        self,
        db_path: str | Path,
    ) -> None:
        """Initialize SQLite connection target and ensure schema tables exist."""

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """
        Create and safely manage a SQLite connection.

        Guarantees:
        - Foreign-key enforcement.
        - Automatic commit on successful operations.
        - Automatic rollback when an exception occurs.
        - Guaranteed connection closure.
        """

        conn = sqlite3.connect(self.db_path)

        try:
            conn.execute(
                "PRAGMA foreign_keys = ON;"
            )

            with conn:
                yield conn

        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create database tables if they do not exist."""

        with self._connect() as conn:

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS timeslots (
                    id INTEGER PRIMARY KEY,
                    day TEXT NOT NULL,
                    period INTEGER NOT NULL,
                    label TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rooms (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    capacity INTEGER NOT NULL CHECK(capacity > 0),
                    room_type TEXT NOT NULL,
                    equipment TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS instructors (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    unavailable_slots TEXT NOT NULL,
                    preferred_slots TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS student_groups (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    size INTEGER NOT NULL CHECK(size > 0),
                    level INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    course_code TEXT NOT NULL,
                    course_name TEXT NOT NULL,
                    session_type TEXT NOT NULL,
                    instructor_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    required_room_type TEXT NOT NULL,
                    required_equipment TEXT NOT NULL,

                    FOREIGN KEY (instructor_id)
                        REFERENCES instructors(id)
                        ON DELETE CASCADE,

                    FOREIGN KEY (group_id)
                        REFERENCES student_groups(id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS constraint_weights (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    student_gap_weight REAL NOT NULL,
                    workload_variance_weight REAL NOT NULL,
                    preference_penalty_weight REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    instance_name TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    hard_violations INTEGER NOT NULL,
                    soft_penalty REAL NOT NULL,
                    evaluations_used INTEGER NOT NULL,
                    runtime_seconds REAL NOT NULL,
                    peak_memory_mb REAL NOT NULL,
                    parameters_json TEXT NOT NULL
                );
                """
            )

    # =========================================================
    # Instance Persistence
    # =========================================================

    def save_instance(
        self,
        instance: ProblemInstance,
    ) -> None:
        """
        Replace stored academic records with a validated instance.

        Existing run history is intentionally preserved.
        """

        errors = instance.validate()

        if errors:
            raise ValueError(
                "Cannot save invalid problem instance:\n"
                + "\n".join(errors)
            )

        with self._connect() as conn:

            # Delete dependent records before their referenced records.
            conn.execute("DELETE FROM sessions;")
            conn.execute("DELETE FROM instructors;")
            conn.execute("DELETE FROM student_groups;")
            conn.execute("DELETE FROM rooms;")
            conn.execute("DELETE FROM timeslots;")
            conn.execute("DELETE FROM metadata;")
            conn.execute("DELETE FROM constraint_weights;")

            conn.execute(
                """
                INSERT INTO metadata (key, value)
                VALUES (?, ?);
                """,
                (
                    "instance_name",
                    instance.name,
                ),
            )

            conn.execute(
                """
                INSERT INTO metadata (key, value)
                VALUES (?, ?);
                """,
                (
                    "days",
                    json.dumps(instance.days),
                ),
            )

            conn.execute(
                """
                INSERT INTO metadata (key, value)
                VALUES (?, ?);
                """,
                (
                    "periods_per_day",
                    str(instance.periods_per_day),
                ),
            )

            conn.executemany(
                """
                INSERT INTO timeslots (id, day, period, label)
                VALUES (?, ?, ?, ?);
                """,
                [
                    (
                        t.id,
                        t.day,
                        t.period,
                        t.label,
                    )
                    for t in instance.timeslots
                ],
            )

            conn.executemany(
                """
                INSERT INTO rooms (
                    id, name, capacity, room_type, equipment
                )
                VALUES (?, ?, ?, ?, ?);
                """,
                [
                    (
                        r.id,
                        r.name,
                        r.capacity,
                        r.room_type,
                        json.dumps(list(r.equipment)),
                    )
                    for r in instance.rooms
                ],
            )

            conn.executemany(
                """
                INSERT INTO instructors (
                    id, name, unavailable_slots, preferred_slots
                )
                VALUES (?, ?, ?, ?);
                """,
                [
                    (
                        i.id,
                        i.name,
                        json.dumps(list(i.unavailable_slots)),
                        json.dumps(list(i.preferred_slots)),
                    )
                    for i in instance.instructors
                ],
            )

            conn.executemany(
                """
                INSERT INTO student_groups (
                    id, name, size, level
                )
                VALUES (?, ?, ?, ?);
                """,
                [
                    (
                        g.id,
                        g.name,
                        g.size,
                        g.level,
                    )
                    for g in instance.groups
                ],
            )

            conn.executemany(
                """
                INSERT INTO sessions (
                    id,
                    course_code,
                    course_name,
                    session_type,
                    instructor_id,
                    group_id,
                    required_room_type,
                    required_equipment
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        s.id,
                        s.course_code,
                        s.course_name,
                        s.session_type,
                        s.instructor_id,
                        s.group_id,
                        s.required_room_type,
                        json.dumps(list(s.required_equipment)),
                    )
                    for s in instance.sessions
                ],
            )

            conn.execute(
                """
                INSERT INTO constraint_weights (
                    id,
                    student_gap_weight,
                    workload_variance_weight,
                    preference_penalty_weight
                )
                VALUES (1, ?, ?, ?);
                """,
                (
                    instance.weights.student_gap_weight,
                    instance.weights.workload_variance_weight,
                    instance.weights.preference_penalty_weight,
                ),
            )

    def has_instance(self) -> bool:
        """Return True if academic sessions are stored."""

        with self._connect() as conn:

            row = conn.execute(
                "SELECT COUNT(*) FROM sessions;"
            ).fetchone()

            return bool(
                row and row[0] > 0
            )

    def load_instance(self) -> ProblemInstance:
        """Load the stored ProblemInstance from SQLite."""

        with self._connect() as conn:

            meta_rows = dict(
                conn.execute(
                    "SELECT key, value FROM metadata;"
                ).fetchall()
            )

            if not meta_rows:
                raise ValueError(
                    "Database does not contain an initialized problem instance."
                )

            name = meta_rows.get(
                "instance_name",
                "Custom Instance",
            )

            days = json.loads(
                meta_rows.get(
                    "days",
                    '["Sun","Mon","Tue","Wed","Thu"]',
                )
            )

            periods_per_day = int(
                meta_rows.get(
                    "periods_per_day",
                    "6",
                )
            )

            timeslots = [
                Timeslot(
                    id=r[0],
                    day=r[1],
                    period=r[2],
                    label=r[3],
                )
                for r in conn.execute(
                    """
                    SELECT id, day, period, label
                    FROM timeslots
                    ORDER BY id;
                    """
                ).fetchall()
            ]

            rooms = [
                Room(
                    id=r[0],
                    name=r[1],
                    capacity=r[2],
                    room_type=r[3],
                    equipment=tuple(
                        json.loads(r[4])
                    ),
                )
                for r in conn.execute(
                    """
                    SELECT id, name, capacity, room_type, equipment
                    FROM rooms
                    ORDER BY id;
                    """
                ).fetchall()
            ]

            instructors = [
                Instructor(
                    id=r[0],
                    name=r[1],
                    unavailable_slots=tuple(
                        json.loads(r[2])
                    ),
                    preferred_slots=tuple(
                        json.loads(r[3])
                    ),
                )
                for r in conn.execute(
                    """
                    SELECT id, name, unavailable_slots, preferred_slots
                    FROM instructors
                    ORDER BY id;
                    """
                ).fetchall()
            ]

            groups = [
                StudentGroup(
                    id=r[0],
                    name=r[1],
                    size=r[2],
                    level=r[3],
                )
                for r in conn.execute(
                    """
                    SELECT id, name, size, level
                    FROM student_groups
                    ORDER BY id;
                    """
                ).fetchall()
            ]

            sessions = [
                Session(
                    id=r[0],
                    course_code=r[1],
                    course_name=r[2],
                    session_type=r[3],
                    instructor_id=r[4],
                    group_id=r[5],
                    required_room_type=r[6],
                    required_equipment=tuple(
                        json.loads(r[7])
                    ),
                )
                for r in conn.execute(
                    """
                    SELECT
                        id,
                        course_code,
                        course_name,
                        session_type,
                        instructor_id,
                        group_id,
                        required_room_type,
                        required_equipment
                    FROM sessions
                    ORDER BY id;
                    """
                ).fetchall()
            ]

            weights_row = conn.execute(
                """
                SELECT
                    student_gap_weight,
                    workload_variance_weight,
                    preference_penalty_weight
                FROM constraint_weights
                WHERE id = 1;
                """
            ).fetchone()

            weights = (
                ConstraintWeights(
                    student_gap_weight=weights_row[0],
                    workload_variance_weight=weights_row[1],
                    preference_penalty_weight=weights_row[2],
                )
                if weights_row
                else ConstraintWeights()
            )

        instance = ProblemInstance(
            name=name,
            days=days,
            periods_per_day=periods_per_day,
            timeslots=timeslots,
            rooms=rooms,
            instructors=instructors,
            groups=groups,
            sessions=sessions,
            weights=weights,
        )

        errors = instance.validate()

        if errors:
            raise ValueError(
                "Stored database instance is invalid:\n"
                + "\n".join(errors)
            )

        return instance

    # =========================================================
    # Instructor Operations
    # =========================================================

    def upsert_instructor(
        self,
        instructor: Instructor,
    ) -> None:
        """Insert or update an instructor."""

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO instructors (
                    id, name, unavailable_slots, preferred_slots
                )
                VALUES (?, ?, ?, ?)

                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    unavailable_slots = excluded.unavailable_slots,
                    preferred_slots = excluded.preferred_slots;
                """,
                (
                    instructor.id,
                    instructor.name,
                    json.dumps(
                        list(instructor.unavailable_slots)
                    ),
                    json.dumps(
                        list(instructor.preferred_slots)
                    ),
                ),
            )

    def delete_instructor(
        self,
        instructor_id: str,
    ) -> None:
        """Delete an instructor and cascade to dependent sessions."""

        with self._connect() as conn:

            conn.execute(
                "DELETE FROM instructors WHERE id = ?;",
                (instructor_id,),
            )

    # =========================================================
    # Room Operations
    # =========================================================

    def upsert_room(
        self,
        room: Room,
    ) -> None:
        """Insert or update a room, including its equipment."""

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO rooms (
                    id, name, capacity, room_type, equipment
                )
                VALUES (?, ?, ?, ?, ?)

                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    capacity = excluded.capacity,
                    room_type = excluded.room_type,
                    equipment = excluded.equipment;
                """,
                (
                    room.id,
                    room.name,
                    room.capacity,
                    room.room_type,
                    json.dumps(
                        list(room.equipment)
                    ),
                ),
            )

    def delete_room(
        self,
        room_id: str,
    ) -> None:
        """Delete a room."""

        with self._connect() as conn:

            conn.execute(
                "DELETE FROM rooms WHERE id = ?;",
                (room_id,),
            )

    # =========================================================
    # Student Group Operations
    # =========================================================

    def upsert_group(
        self,
        group: StudentGroup,
    ) -> None:
        """Insert or update a student group."""

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO student_groups (
                    id, name, size, level
                )
                VALUES (?, ?, ?, ?)

                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    size = excluded.size,
                    level = excluded.level;
                """,
                (
                    group.id,
                    group.name,
                    group.size,
                    group.level,
                ),
            )

    def delete_group(
        self,
        group_id: str,
    ) -> None:
        """Delete a group and cascade to dependent sessions."""

        with self._connect() as conn:

            conn.execute(
                "DELETE FROM student_groups WHERE id = ?;",
                (group_id,),
            )

    # =========================================================
    # Session Operations
    # =========================================================

    def upsert_session(
        self,
        session: Session,
    ) -> None:
        """Insert or update a session."""

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO sessions (
                    id,
                    course_code,
                    course_name,
                    session_type,
                    instructor_id,
                    group_id,
                    required_room_type,
                    required_equipment
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(id) DO UPDATE SET
                    course_code = excluded.course_code,
                    course_name = excluded.course_name,
                    session_type = excluded.session_type,
                    instructor_id = excluded.instructor_id,
                    group_id = excluded.group_id,
                    required_room_type = excluded.required_room_type,
                    required_equipment = excluded.required_equipment;
                """,
                (
                    session.id,
                    session.course_code,
                    session.course_name,
                    session.session_type,
                    session.instructor_id,
                    session.group_id,
                    session.required_room_type,
                    json.dumps(
                        list(session.required_equipment)
                    ),
                ),
            )

    def delete_session(
        self,
        session_id: str,
    ) -> None:
        """Delete a session."""

        with self._connect() as conn:

            conn.execute(
                "DELETE FROM sessions WHERE id = ?;",
                (session_id,),
            )

    # =========================================================
    # Constraint Weight Operations
    # =========================================================

    def update_weights(
        self,
        weights: ConstraintWeights,
    ) -> None:
        """Persist updated soft constraint weights."""

        errors = weights.validate()

        if errors:
            raise ValueError(
                "Invalid constraint weights:\n"
                + "\n".join(errors)
            )

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO constraint_weights (
                    id,
                    student_gap_weight,
                    workload_variance_weight,
                    preference_penalty_weight
                )
                VALUES (1, ?, ?, ?)

                ON CONFLICT(id) DO UPDATE SET
                    student_gap_weight = excluded.student_gap_weight,
                    workload_variance_weight = excluded.workload_variance_weight,
                    preference_penalty_weight = excluded.preference_penalty_weight;
                """,
                (
                    weights.student_gap_weight,
                    weights.workload_variance_weight,
                    weights.preference_penalty_weight,
                ),
            )

    # =========================================================
    # Optimization Run History
    # =========================================================

    def record_run_result(
        self,
        result: OptimizationResult,
    ) -> None:
        """Log an optimization run summary."""

        with self._connect() as conn:

            conn.execute(
                """
                INSERT INTO run_results (
                    instance_name,
                    algorithm,
                    hard_violations,
                    soft_penalty,
                    evaluations_used,
                    runtime_seconds,
                    peak_memory_mb,
                    parameters_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    result.instance_name,
                    result.algorithm,
                    result.best_evaluation.hard_violations,
                    result.best_evaluation.soft_penalty,
                    result.evaluations_used,
                    result.runtime_seconds,
                    result.peak_memory_mb,
                    json.dumps(result.parameters),
                ),
            )

    def list_run_results(
        self,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Retrieve recent optimization run records."""

        if limit < 1:
            raise ValueError(
                "limit must be at least 1."
            )

        with self._connect() as conn:

            rows = conn.execute(
                """
                SELECT
                    id,
                    created_at,
                    instance_name,
                    algorithm,
                    hard_violations,
                    soft_penalty,
                    evaluations_used,
                    runtime_seconds,
                    peak_memory_mb,
                    parameters_json
                FROM run_results
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()

        return [
            {
                "id": row[0],
                "created_at": row[1],
                "instance_name": row[2],
                "algorithm": row[3],
                "hard_violations": row[4],
                "soft_penalty": row[5],
                "evaluations_used": row[6],
                "runtime_seconds": row[7],
                "peak_memory_mb": row[8],
                "parameters": json.loads(row[9]),
            }
            for row in rows
        ]
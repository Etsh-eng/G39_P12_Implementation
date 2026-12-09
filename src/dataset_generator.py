
"""
Benchmark and faculty-scale dataset generators for Faculty Course Timetabling.

Generates reproducible synthetic instances aligned with Phase 1 Section 5.1:

1. Socha-inspired Small Scale (100 sessions, 5 rooms, 45 timeslots, 5 features)
2. BUE Faculty-Simulated Dataset (50 courses, 120 sessions, 15 rooms, 5 levels)
3. Socha-inspired Medium Scale (400 sessions, 10 rooms, 45 timeslots, 5 features)
4. Socha-inspired Large Scale (400 sessions, 10 rooms, 45 timeslots, 10 features)

Instances are constructed from conflict-free resource allocations.
The generated sessions retain their instructor, group, room-type, and equipment
requirements, while the latent assignments are discarded so that the solvers
must reconstruct a feasible timetable.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

from .models import (
    ConstraintWeights,
    Instructor,
    ProblemInstance,
    Room,
    Session,
    StudentGroup,
    Timeslot,
)


ALL_FEATURES = [
    "Projector",
    "SmartBoard",
    "LabPCs",
    "AudioSystem",
    "Whiteboard",
    "LinuxWorkstations",
    "NetworkingRack",
    "ElectronicsBench",
    "RoboticsKit",
    "VideoConferencing",
]


def build_weekly_timeslots(
    days: List[str],
    periods_per_day: int,
) -> List[Timeslot]:
    """Create sequential weekly timeslots for the given days and periods."""

    if not days:
        raise ValueError("At least one day must be provided.")

    if len(set(days)) != len(days):
        raise ValueError("Days must be unique.")

    if any(not isinstance(day, str) or not day.strip() for day in days):
        raise ValueError("Every day must be a non-empty string.")

    if not isinstance(periods_per_day, int) or periods_per_day <= 0:
        raise ValueError("periods_per_day must be a positive integer.")

    slots: List[Timeslot] = []
    slot_id = 0

    for day in days:
        for period in range(1, periods_per_day + 1):
            slots.append(
                Timeslot(
                    id=slot_id,
                    day=day,
                    period=period,
                    label=f"{day} P{period}",
                )
            )
            slot_id += 1

    return slots


def _validate_generation_parameters(
    *,
    days: List[str],
    periods_per_day: int,
    num_rooms: int,
    num_groups: int,
    num_instructors: int,
    num_sessions: int,
    num_features: int,
    group_size_range: Tuple[int, int],
    room_capacity_range: Tuple[int, int],
    unavailability_ratio: float,
) -> None:
    """Validate parameters used by the synthetic instance generator."""

    if not days:
        raise ValueError("At least one day is required.")

    if not isinstance(periods_per_day, int) or periods_per_day <= 0:
        raise ValueError("periods_per_day must be a positive integer.")

    if not isinstance(num_rooms, int) or num_rooms < 3:
        raise ValueError("num_rooms must be at least 3 to support all room types.")

    if not isinstance(num_groups, int) or num_groups <= 0:
        raise ValueError("num_groups must be a positive integer.")

    if not isinstance(num_instructors, int) or num_instructors <= 0:
        raise ValueError("num_instructors must be a positive integer.")

    if not isinstance(num_sessions, int) or num_sessions <= 0:
        raise ValueError("num_sessions must be a positive integer.")

    if not isinstance(num_features, int) or not 1 <= num_features <= len(ALL_FEATURES):
        raise ValueError(
            f"num_features must be between 1 and {len(ALL_FEATURES)}."
        )

    if (
        len(group_size_range) != 2
        or group_size_range[0] <= 0
        or group_size_range[1] < group_size_range[0]
    ):
        raise ValueError("Invalid group_size_range.")

    if (
        len(room_capacity_range) != 2
        or room_capacity_range[0] <= 0
        or room_capacity_range[1] < room_capacity_range[0]
    ):
        raise ValueError("Invalid room_capacity_range.")

    if not 0.0 <= unavailability_ratio <= 1.0:
        raise ValueError("unavailability_ratio must be between 0 and 1.")

    total_timeslots = len(days) * periods_per_day

    if num_sessions > total_timeslots * num_rooms:
        raise ValueError(
            "num_sessions exceeds the total number of available room-timeslot "
            "combinations."
        )


def _generate_feasible_instance(
    name: str,
    days: List[str],
    periods_per_day: int,
    num_rooms: int,
    num_groups: int,
    num_instructors: int,
    num_sessions: int,
    num_features: int,
    group_size_range: Tuple[int, int],
    room_capacity_range: Tuple[int, int],
    unavailability_ratio: float,
    seed: int,
    courses_prefix: str = "CSCI",
) -> ProblemInstance:
    """
    Generate a problem instance with at least one feasible latent timetable.

    Sessions are assigned conflict-free combinations of:
        - Timeslots
        - Rooms
        - Instructors
        - Student groups

    The assignments are used to establish feasibility but are not stored in
    the final Session objects. The optimization algorithms must reconstruct
    a feasible schedule using the generated constraints.
    """

    _validate_generation_parameters(
        days=days,
        periods_per_day=periods_per_day,
        num_rooms=num_rooms,
        num_groups=num_groups,
        num_instructors=num_instructors,
        num_sessions=num_sessions,
        num_features=num_features,
        group_size_range=group_size_range,
        room_capacity_range=room_capacity_range,
        unavailability_ratio=unavailability_ratio,
    )

    rng = random.Random(seed)

    timeslots = build_weekly_timeslots(days, periods_per_day)
    num_slots = len(timeslots)

    features_pool = ALL_FEATURES[:num_features]

    # ---------------------------------------------------------
    # 1. Student groups
    # ---------------------------------------------------------

    groups: List[StudentGroup] = []

    for g_idx in range(num_groups):
        level = (g_idx % 5) + 1
        size = rng.randint(*group_size_range)

        groups.append(
            StudentGroup(
                id=f"G{g_idx + 1}",
                name=f"Level {level} - Group {g_idx + 1}",
                size=size,
                level=level,
            )
        )

    max_group_size = max(group.size for group in groups)

    # ---------------------------------------------------------
    # 2. Rooms
    # ---------------------------------------------------------

    room_types = [
        "Lecture Hall",
        "Tutorial Room",
        "Computer Lab",
    ]

    rooms: List[Room] = []

    for r_idx in range(num_rooms):
        rtype = room_types[r_idx % len(room_types)]

        # Ensure at least one sufficiently large room for each room type.
        if r_idx < 3:
            capacity = max(
                max_group_size + 5,
                rng.randint(*room_capacity_range),
            )
        else:
            capacity = rng.randint(*room_capacity_range)

        # Every room receives at least one available equipment feature.
        eq_count = min(
            len(features_pool),
            rng.randint(
                1,
                max(1, len(features_pool) // 2 + 1),
            ),
        )

        equipment = tuple(
            sorted(rng.sample(features_pool, eq_count))
        )

        rooms.append(
            Room(
                id=f"R{r_idx + 1}",
                name=f"{rtype[:3].upper()}-{101 + r_idx}",
                capacity=capacity,
                room_type=rtype,
                equipment=equipment,
            )
        )

    # ---------------------------------------------------------
    # 3. Instructors
    # ---------------------------------------------------------

    instructors: List[Instructor] = []

    for i_idx in range(num_instructors):
        num_unavail = int(num_slots * unavailability_ratio)

        unavailable = tuple(
            sorted(
                rng.sample(
                    range(num_slots),
                    num_unavail,
                )
            )
        )

        unavailable_set = set(unavailable)

        available = [
            t
            for t in range(num_slots)
            if t not in unavailable_set
        ]

        preferred_count = min(
            len(available),
            max(3, len(available) // 2),
        )

        preferred = (
            tuple(sorted(rng.sample(available, preferred_count)))
            if available
            else ()
        )

        instructors.append(
            Instructor(
                id=f"I{i_idx + 1}",
                name=f"Dr. Faculty {i_idx + 1}",
                unavailable_slots=unavailable,
                preferred_slots=preferred,
            )
        )

    # ---------------------------------------------------------
    # 4. Conflict-free latent session allocation
    # ---------------------------------------------------------

    used_room_slot = set()
    used_inst_slot = set()
    used_group_slot = set()

    all_room_slots = [
        (timeslot.id, room)
        for timeslot in timeslots
        for room in rooms
    ]

    sessions: List[Session] = []

    type_to_room = {
        "Lecture": "Lecture Hall",
        "Tutorial": "Tutorial Room",
        "Lab": "Computer Lab",
    }

    attempts = 0
    max_attempts = num_sessions * 40

    while len(sessions) < num_sessions and attempts < max_attempts:
        attempts += 1

        t_id, room = rng.choice(all_room_slots)

        if (t_id, room.id) in used_room_slot:
            continue

        eligible_groups = [
            group
            for group in groups
            if (
                group.size <= room.capacity
                and (t_id, group.id) not in used_group_slot
            )
        ]

        if not eligible_groups:
            continue

        eligible_instructors = [
            instructor
            for instructor in instructors
            if (
                t_id not in instructor.unavailable_slots
                and (t_id, instructor.id) not in used_inst_slot
            )
        ]

        if not eligible_instructors:
            continue

        group = rng.choice(eligible_groups)
        instructor = rng.choice(eligible_instructors)

        matching_session_type = next(
            (
                session_type
                for session_type, room_type in type_to_room.items()
                if room_type == room.room_type
            ),
            None,
        )

        if matching_session_type is None:
            raise RuntimeError(
                f"Unsupported room type encountered: {room.room_type}"
            )

        required_equipment = (
            (rng.choice(room.equipment),)
            if room.equipment
            else ()
        )

        course_num = 100 + (len(sessions) // 2) + 1
        session_index = len(sessions) + 1

        sessions.append(
            Session(
                id=f"S{session_index:03d}",
                course_code=f"{courses_prefix}{course_num}",
                course_name=f"Course {course_num} ({matching_session_type})",
                session_type=matching_session_type,
                instructor_id=instructor.id,
                group_id=group.id,
                required_room_type=room.room_type,
                required_equipment=required_equipment,
            )
        )

        used_room_slot.add((t_id, room.id))
        used_inst_slot.add((t_id, instructor.id))
        used_group_slot.add((t_id, group.id))

    if len(sessions) < num_sessions:
        raise RuntimeError(
            f"Could only construct {len(sessions)}/{num_sessions} "
            f"conflict-free sessions for {name} after {attempts} attempts."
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
        weights=ConstraintWeights(1.0, 1.0, 0.5),
    )

    return instance


# =============================================================
# SOCHA-INSPIRED SMALL SCALE
# =============================================================

def generate_socha_small(seed: int = 101) -> ProblemInstance:
    """
    Socha-inspired Small Scale instance:
    100 sessions, 5 rooms, 45 timeslots, 5 features.
    """

    return _generate_feasible_instance(
        name="Socha_Small_100",
        days=["Mon", "Tue", "Wed", "Thu", "Fri"],
        periods_per_day=9,
        num_rooms=5,
        num_groups=8,
        num_instructors=12,
        num_sessions=100,
        num_features=5,
        group_size_range=(15, 35),
        room_capacity_range=(30, 60),
        unavailability_ratio=0.10,
        seed=seed,
        courses_prefix="SOCHA",
    )


# =============================================================
# BUE FACULTY-SIMULATED DATASET
# =============================================================

def generate_bue_faculty(seed: int = 202) -> ProblemInstance:
    """
    BUE Faculty-Simulated Dataset:

    - 50 courses
    - 120 sessions
    - 15 rooms
    - 5 academic levels
    - 10 student groups
    - 30 weekly timeslots
    """

    rng = random.Random(seed)

    days = ["Sun", "Mon", "Tue", "Wed", "Thu"]
    periods_per_day = 6

    timeslots = build_weekly_timeslots(
        days,
        periods_per_day,
    )

    # ---------------------------------------------------------
    # 1. Student groups
    # ---------------------------------------------------------

    groups: List[StudentGroup] = []

    for level in range(1, 6):
        for section in ("A", "B"):
            groups.append(
                StudentGroup(
                    id=f"L{level}{section}",
                    name=f"Level {level} Sec {section}",
                    size=35 if level <= 2 else 28,
                    level=level,
                )
            )

    # ---------------------------------------------------------
    # 2. Rooms
    # ---------------------------------------------------------

    rooms: List[Room] = []

    for i in range(1, 6):
        rooms.append(
            Room(
                id=f"LH{i}",
                name=f"Bldg-A LH-{i}",
                capacity=60 if i <= 3 else 45,
                room_type="Lecture Hall",
                equipment=(
                    "Projector",
                    "AudioSystem",
                    "Whiteboard",
                ),
            )
        )

    for i in range(1, 6):
        rooms.append(
            Room(
                id=f"TR{i}",
                name=f"Bldg-B Tut-{i}",
                capacity=40,
                room_type="Tutorial Room",
                equipment=(
                    "Projector",
                    "Whiteboard",
                    "SmartBoard",
                ),
            )
        )

    for i in range(1, 6):
        rooms.append(
            Room(
                id=f"LAB{i}",
                name=f"ICS Lab-{i}",
                capacity=38,
                room_type="Computer Lab",
                equipment=(
                    "Projector",
                    "LabPCs",
                    "LinuxWorkstations",
                    "Whiteboard",
                ),
            )
        )

    # ---------------------------------------------------------
    # 3. Instructors
    # ---------------------------------------------------------

    instructors: List[Instructor] = []

    all_slot_ids = [
        timeslot.id
        for timeslot in timeslots
    ]

    for i in range(1, 21):
        unavailable = tuple(
            sorted(
                rng.sample(all_slot_ids, 4)
            )
        )

        unavailable_set = set(unavailable)

        available = [
            slot_id
            for slot_id in all_slot_ids
            if slot_id not in unavailable_set
        ]

        preferred = tuple(
            sorted(
                rng.sample(available, 12)
            )
        )

        instructors.append(
            Instructor(
                id=f"DR{i:02d}",
                name=f"Dr. BUE Staff {i:02d}",
                unavailable_slots=unavailable,
                preferred_slots=preferred,
            )
        )

    # ---------------------------------------------------------
    # 4. Course definitions
    # ---------------------------------------------------------

    course_titles = [
        "Logic & AI",
        "Data Structures",
        "Algorithms",
        "Operating Systems",
        "Database Systems",
        "Computer Networks",
        "Software Engineering",
        "Compiler Design",
        "Discrete Math",
        "Linear Algebra",
        "Machine Learning",
        "Computer Vision",
        "Cyber Security",
        "Web Development",
        "Cloud Computing",
        "Distributed Systems",
        "Human-Computer Interaction",
        "Numerical Methods",
        "Theory of Computation",
        "Embedded Systems",
        "Mobile Apps",
        "Data Mining",
        "Natural Language Processing",
        "Parallel Computing",
        "Computer Architecture",
        "Digital Logic",
        "Probability & Stats",
        "Information Retrieval",
        "Robotics",
        "Ethics in Computing",
        "Big Data Analytics",
        "IoT Systems",
        "Software Testing",
        "Formal Methods",
        "Game Programming",
        "Bioinformatics",
        "Quantum Computing Intro",
        "Blockchain Fundamentals",
        "DevOps Engineering",
        "Knowledge Representation",
        "Pattern Recognition",
        "Deep Learning",
        "Wireless Networks",
        "Cryptography",
        "Multimedia Systems",
        "Enterprise Architecture",
        "IT Project Management",
        "Virtual Reality",
        "Graph Theory",
        "Optimization Techniques",
    ]

    if len(course_titles) != 50:
        raise RuntimeError(
            "The BUE dataset must define exactly 50 courses."
        )

    # ---------------------------------------------------------
    # 5. Generate exactly 120 session specifications
    # ---------------------------------------------------------

    session_specs: List[
        Tuple[str, str, str, str, Tuple[str, ...]]
    ] = []

    for c_idx, title in enumerate(course_titles):
        code = f"26CSCI{100 + c_idx:03d}"

        # Every course receives a lecture.
        session_specs.append(
            (
                code,
                title,
                "Lecture",
                "Lecture Hall",
                ("Projector",),
            )
        )

        # Every course receives a tutorial.
        session_specs.append(
            (
                code,
                title,
                "Tutorial",
                "Tutorial Room",
                ("Whiteboard",),
            )
        )

        # The first 20 courses additionally receive a lab.
        if c_idx < 20:
            session_specs.append(
                (
                    code,
                    title,
                    "Lab",
                    "Computer Lab",
                    ("LabPCs",),
                )
            )

    if len(session_specs) != 120:
        raise RuntimeError(
            f"Expected 120 session specifications, got {len(session_specs)}."
        )

    # ---------------------------------------------------------
    # 6. Allocate conflict-free latent placements
    # ---------------------------------------------------------

    used_room_slot = set()
    used_inst_slot = set()
    used_group_slot = set()

    sessions: List[Session] = []

    room_slot_pool = [
        (timeslot.id, room)
        for timeslot in timeslots
        for room in rooms
    ]

    for session_number, (
        course_code,
        course_title,
        session_type,
        required_room_type,
        required_equipment,
    ) in enumerate(session_specs, start=1):

        assigned = False

        # Shuffle candidate placements to avoid deterministic allocation bias.
        rng.shuffle(room_slot_pool)

        for t_id, room in room_slot_pool:

            if room.room_type != required_room_type:
                continue

            if (t_id, room.id) in used_room_slot:
                continue

            if not set(required_equipment).issubset(room.equipment):
                continue

            candidate_groups = [
                group
                for group in groups
                if (
                    group.size <= room.capacity
                    and (t_id, group.id) not in used_group_slot
                )
            ]

            candidate_instructors = [
                instructor
                for instructor in instructors
                if (
                    t_id not in instructor.unavailable_slots
                    and (t_id, instructor.id) not in used_inst_slot
                )
            ]

            if not candidate_groups or not candidate_instructors:
                continue

            group = rng.choice(candidate_groups)
            instructor = rng.choice(candidate_instructors)

            sessions.append(
                Session(
                    id=f"BUE{session_number:03d}",
                    course_code=course_code,
                    course_name=course_title,
                    session_type=session_type,
                    instructor_id=instructor.id,
                    group_id=group.id,
                    required_room_type=required_room_type,
                    required_equipment=required_equipment,
                )
            )

            used_room_slot.add((t_id, room.id))
            used_inst_slot.add((t_id, instructor.id))
            used_group_slot.add((t_id, group.id))

            assigned = True
            break

        if not assigned:
            raise RuntimeError(
                f"Failed to construct BUE session {session_number} "
                f"({course_code} - {session_type})."
            )

    # ---------------------------------------------------------
    # 7. Construct the final instance
    # ---------------------------------------------------------

    instance = ProblemInstance(
        name="BUE_Faculty_120",
        days=days,
        periods_per_day=periods_per_day,
        timeslots=timeslots,
        rooms=rooms,
        instructors=instructors,
        groups=groups,
        sessions=sessions,
        weights=ConstraintWeights(1.0, 1.0, 0.5),
    )

    return instance


# =============================================================
# SOCHA-INSPIRED MEDIUM SCALE
# =============================================================

def generate_socha_medium(seed: int = 303) -> ProblemInstance:
    """
    Socha-inspired Medium Scale instance:
    400 sessions, 10 rooms, 45 timeslots, 5 features.
    """

    return _generate_feasible_instance(
        name="Socha_Medium_400",
        days=["Mon", "Tue", "Wed", "Thu", "Fri"],
        periods_per_day=9,
        num_rooms=10,
        num_groups=16,
        num_instructors=25,
        num_sessions=400,
        num_features=5,
        group_size_range=(15, 35),
        room_capacity_range=(30, 65),
        unavailability_ratio=0.08,
        seed=seed,
        courses_prefix="MED",
    )


# =============================================================
# SOCHA-INSPIRED LARGE SCALE
# =============================================================

def generate_socha_large(seed: int = 404) -> ProblemInstance:
    """
    Socha-inspired Large Scale stress instance:

    - 400 sessions
    - 10 rooms
    - 45 timeslots
    - 10 equipment features
    - Higher instructor unavailability
    """

    return _generate_feasible_instance(
        name="Socha_Large_400",
        days=["Mon", "Tue", "Wed", "Thu", "Fri"],
        periods_per_day=9,
        num_rooms=10,
        num_groups=20,
        num_instructors=25,
        num_sessions=400,
        num_features=10,
        group_size_range=(18, 40),
        room_capacity_range=(32, 70),
        unavailability_ratio=0.15,
        seed=seed,
        courses_prefix="LRG",
    )


# =============================================================
# PRESET REGISTRY
# =============================================================

PRESET_BUILDERS = {
    "socha_small": generate_socha_small,
    "bue_faculty": generate_bue_faculty,
    "socha_medium": generate_socha_medium,
    "socha_large": generate_socha_large,
}


def generate_all_presets(data_dir: str | Path) -> Dict[str, Path]:
    """
    Generate and save all preset JSON datasets into data_dir.

    Returns:
        Dictionary mapping preset names to their generated JSON paths.
    """

    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: Dict[str, Path] = {}

    for key, builder in PRESET_BUILDERS.items():
        instance = builder()

        path = out_dir / f"{key}.json"

        instance.save_json(path)

        saved[key] = path

    return saved

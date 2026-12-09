
"""
Tkinter Graphical User Interface for the Faculty Timetable Scheduling System.

Provides five integrated workspaces:
1. Data & Constraints
2. Optimization Studio
3. Timetable & Clash Check
4. Side-by-Side Comparison
5. Export & Run History
"""

from __future__ import annotations

import copy
import math
import queue
import statistics
import threading
import tkinter as tk

from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Dict, List, Optional, Tuple

from .dataset_generator import PRESET_BUILDERS, generate_bue_faculty
from .evaluator import (
    build_domain_map,
    evaluate_schedule,
    reschedule_affected_sessions,
    validate_manual_change,
)
from .exporter import (
    COURSE_PALETTE,
    export_comparison_csv,
    export_timetable_csv,
    export_timetable_html,
    export_timetable_json,
)
from .ga import GAConfig, run_ga
from .ma import MAConfig, run_ma
from .models import (
    Chromosome,
    ConstraintWeights,
    DatabaseManager,
    EvaluationResult,
    Instructor,
    OptimizationResult,
    ProblemInstance,
    Room,
    Session,
    StudentGroup,
)


class TimetableApp:
    """Main Tkinter desktop application for Group 39 Faculty Timetabling."""

    def __init__(self, root: tk.Tk, project_root: Path) -> None:
        """Initialize the main Tkinter application window, DB, and UI tabs."""
        self.root = root
        self.project_root = project_root
        self.data_dir = project_root / "data"
        self.results_dir = project_root / "results"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.db = DatabaseManager(self.data_dir / "timetabling.db")

        self.root.title(
            "G39 P12 — Automated Faculty Timetable Scheduling System (GA vs MA)"
        )
        self.root.geometry("1280x820")
        self.root.minsize(1080, 700)

        self.instance: ProblemInstance = self._load_initial_instance()

        self.results_by_algo: Dict[str, OptimizationResult] = {}
        self.active_algo_key: Optional[str] = None
        self.active_chromosome: Optional[Chromosome] = None
        self.active_evaluation: Optional[EvaluationResult] = None
        self.benchmark_runs: List[OptimizationResult] = []

        self._latest_summary_rows: List[Dict[str, Any]] = []

        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._msg_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

        self._configure_styles()
        self._build_layout()
        self._refresh_all_data_views()
        self._refresh_run_history()
        self._poll_worker_queue()

    # ------------------------------------------------------------------
    # Initial Dataset Loading
    # ------------------------------------------------------------------

    def _load_initial_instance(self) -> ProblemInstance:
        """
        Load the saved problem instance from SQLite.

        Generate the default BUE dataset only if no saved instance exists.
        If an existing instance cannot be loaded, raise an error instead
        of silently overwriting the existing database.
        """
        if self.db.has_instance():
            try:
                instance = self.db.load_instance()

                errors = instance.validate()
                if errors:
                    raise ValueError(
                        "The saved problem instance is invalid:\n- "
                        + "\n- ".join(errors)
                    )

                return instance

            except Exception as exc:
                raise RuntimeError(
                    "A saved problem instance was found, but it could not "
                    "be loaded successfully.\n"
                    "The existing database was NOT overwritten.\n\n"
                    f"Original error: {exc}"
                ) from exc

        instance = generate_bue_faculty()
        self.db.save_instance(instance)

        return instance

    # ------------------------------------------------------------------
    # Result Management
    # ------------------------------------------------------------------

    def _invalidate_results(self) -> None:
        """
        Clear optimization results after the problem instance changes.

        Old chromosomes must not be used with a modified dataset because
        their session indices and assignments may no longer be valid.
        """
        self.results_by_algo.clear()
        self.benchmark_runs.clear()

        self.active_algo_key = None
        self.active_chromosome = None
        self.active_evaluation = None

        self._latest_summary_rows = []

        if hasattr(self, "viewer_algo_combo"):
            self.viewer_algo_combo["values"] = []
            self.viewer_algo_var.set("")

        if hasattr(self, "compare_tree"):
            for item in self.compare_tree.get_children():
                self.compare_tree.delete(item)

        if hasattr(self, "schedule_summary_var"):
            self.schedule_summary_var.set("No active timetable.")

        if hasattr(self, "convergence_canvas"):
            self._draw_convergence_chart()

        if hasattr(self, "timetable_canvas"):
            self._draw_timetable_grid()

        if hasattr(self, "compare_canvas"):
            self._draw_comparison_chart()

    def _sync_active_result(self) -> None:
        """
        Synchronize a manually modified timetable with its stored result.

        Manual modifications are not new GA/MA optimization runs, so the
        original evaluation count and runtime remain unchanged.
        """
        if self.active_algo_key is None:
            return

        if self.active_algo_key not in self.results_by_algo:
            return

        original = self.results_by_algo[self.active_algo_key]

        if self.active_chromosome is None or self.active_evaluation is None:
            return

        updated = copy.copy(original)
        updated.chromosome = list(self.active_chromosome)
        updated.evaluation = self.active_evaluation
        updated.feasible = self.active_evaluation.is_feasible

        self.results_by_algo[self.active_algo_key] = updated

        self._update_comparison_table(
            list(self.results_by_algo.values())
        )

    def _configure_styles(self) -> None:
        """Configure ttk theme and clean typography."""
        style = ttk.Style()
        available = style.theme_names()

        if "clam" in available:
            style.theme_use("clam")

        style.configure("Header.TLabel", font=("Arial", 13, "bold"))
        style.configure("Subheader.TLabel", font=("Arial", 10, "bold"))
        style.configure("Status.TLabel", font=("Arial", 10))
        style.configure("Primary.TButton", font=("Arial", 10, "bold"))

    # ------------------------------------------------------------------
    # Main Layout
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        """Build top banner, tabbed notebook, and bottom status bar."""
        header = ttk.Frame(self.root, padding=(12, 8))
        header.pack(fill=tk.X)

        ttk.Label(
            header,
            text=(
                "Automated Faculty Timetable Scheduling System "
                "— GA vs. Memetic Algorithm"
            ),
            style="Header.TLabel",
        ).pack(side=tk.LEFT)

        self.instance_badge_var = tk.StringVar()

        ttk.Label(
            header,
            textvariable=self.instance_badge_var,
            style="Subheader.TLabel",
        ).pack(side=tk.RIGHT)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(
            fill=tk.BOTH,
            expand=True,
            padx=10,
            pady=(0, 6),
        )

        self.tab_data = ttk.Frame(self.notebook, padding=10)
        self.tab_run = ttk.Frame(self.notebook, padding=10)
        self.tab_viewer = ttk.Frame(self.notebook, padding=10)
        self.tab_compare = ttk.Frame(self.notebook, padding=10)
        self.tab_export = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_data, text="1. Data & Constraints")
        self.notebook.add(self.tab_run, text="2. Optimization Studio")
        self.notebook.add(self.tab_viewer, text="3. Timetable & Clash Check")
        self.notebook.add(self.tab_compare, text="4. Side-by-Side Comparison")
        self.notebook.add(self.tab_export, text="5. Export & Run History")

        self._build_data_tab()
        self._build_run_tab()
        self._build_viewer_tab()
        self._build_compare_tab()
        self._build_export_tab()

        self.status_var = tk.StringVar(value="Ready.")

        status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 4),
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    # ------------------------------------------------------------------
    # Tab 1: Data & Constraints
    # ------------------------------------------------------------------

    def _build_data_tab(self) -> None:
        """Build preset loaders, entity CRUD tables, and weight controls."""
        top_bar = ttk.LabelFrame(
            self.tab_data,
            text="Dataset & SQLite Persistence",
            padding=8,
        )
        top_bar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(top_bar, text="Preset:").pack(
            side=tk.LEFT,
            padx=(0, 6),
        )

        self.preset_var = tk.StringVar(value="bue_faculty")

        preset_combo = ttk.Combobox(
            top_bar,
            textvariable=self.preset_var,
            values=list(PRESET_BUILDERS.keys()),
            state="readonly",
            width=18,
        )
        preset_combo.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            top_bar,
            text="Load Preset -> DB",
            command=self._load_preset_clicked,
        ).pack(side=tk.LEFT, padx=4)

        ttk.Button(
            top_bar,
            text="Import JSON...",
            command=self._import_json_clicked,
        ).pack(side=tk.LEFT, padx=4)

        ttk.Button(
            top_bar,
            text="Export Instance JSON...",
            command=self._export_instance_json,
        ).pack(side=tk.LEFT, padx=4)

        ttk.Button(
            top_bar,
            text="Validate Domains D_s",
            command=self._validate_domains_clicked,
        ).pack(side=tk.RIGHT, padx=4)

        weights_frame = ttk.LabelFrame(
            self.tab_data,
            text=(
                "Soft Constraint Weights "
                "Q(X) = w1*Gaps + w2*WorkloadVar + w3*Prefs"
            ),
            padding=8,
        )
        weights_frame.pack(fill=tk.X, pady=(0, 8))

        self.w_gap_var = tk.StringVar()
        self.w_var_var = tk.StringVar()
        self.w_pref_var = tk.StringVar()

        ttk.Label(weights_frame, text="w1 (Student Gaps):").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )
        ttk.Entry(
            weights_frame,
            textvariable=self.w_gap_var,
            width=8,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(weights_frame, text="w2 (Workload Variance):").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )
        ttk.Entry(
            weights_frame,
            textvariable=self.w_var_var,
            width=8,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(weights_frame, text="w3 (Preference Penalty):").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )
        ttk.Entry(
            weights_frame,
            textvariable=self.w_pref_var,
            width=8,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Button(
            weights_frame,
            text="Save Weights to DB",
            command=self._save_weights_clicked,
        ).pack(side=tk.LEFT)

        entity_nb = ttk.Notebook(self.tab_data)
        entity_nb.pack(fill=tk.BOTH, expand=True)

        self.sessions_tree = self._create_entity_tab(
            entity_nb,
            "Sessions",
            columns=(
                "id",
                "course",
                "type",
                "instructor",
                "group",
                "room_type",
                "equipment",
            ),
            headings=(
                "ID",
                "Course",
                "Type",
                "Instructor",
                "Group",
                "Req. Room Type",
                "Req. Equipment",
            ),
            on_add=self._add_session_dialog,
            on_delete=self._delete_selected_session,
        )

        self.instructors_tree = self._create_entity_tab(
            entity_nb,
            "Instructors",
            columns=("id", "name", "unavailable", "preferred"),
            headings=(
                "ID",
                "Name",
                "Unavailable Slots",
                "Preferred Slots",
            ),
            on_add=self._add_instructor_dialog,
            on_delete=self._delete_selected_instructor,
        )

        self.rooms_tree = self._create_entity_tab(
            entity_nb,
            "Rooms",
            columns=("id", "name", "capacity", "type", "equipment"),
            headings=(
                "ID",
                "Room Name",
                "Capacity",
                "Room Type",
                "Equipment",
            ),
            on_add=self._add_room_dialog,
            on_delete=self._delete_selected_room,
        )

        self.groups_tree = self._create_entity_tab(
            entity_nb,
            "Student Groups",
            columns=("id", "name", "size", "level"),
            headings=("ID", "Group Name", "Size", "Level"),
            on_add=self._add_group_dialog,
            on_delete=self._delete_selected_group,
        )

    def _create_entity_tab(
        self,
        parent_nb: ttk.Notebook,
        title: str,
        columns: Tuple[str, ...],
        headings: Tuple[str, ...],
        on_add: Any,
        on_delete: Any,
    ) -> ttk.Treeview:
        """Create a standardized Treeview and its toolbar."""
        frame = ttk.Frame(parent_nb, padding=6)
        parent_nb.add(frame, text=title)

        btn_bar = ttk.Frame(frame)
        btn_bar.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(
            btn_bar,
            text=f"Add / Update {title[:-1]}",
            command=on_add,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            btn_bar,
            text=f"Delete Selected {title[:-1]}",
            command=on_delete,
        ).pack(side=tk.LEFT)

        tree_wrap = ttk.Frame(frame)
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        tree = ttk.Treeview(
            tree_wrap,
            columns=columns,
            show="headings",
            selectmode="browse",
        )

        for col, heading in zip(columns, headings):
            tree.heading(col, text=heading)
            tree.column(col, width=130, anchor=tk.W)

        y_scroll = ttk.Scrollbar(
            tree_wrap,
            orient=tk.VERTICAL,
            command=tree.yview,
        )

        tree.configure(yscrollcommand=y_scroll.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        return tree

    # ------------------------------------------------------------------
    # Tab 2: Optimization Studio
    # ------------------------------------------------------------------

    def _build_run_tab(self) -> None:
        """Build solver parameter controls and convergence canvas."""
        left_panel = ttk.LabelFrame(
            self.tab_run,
            text="Algorithm & Parameter Setup",
            padding=10,
        )
        left_panel.pack(
            side=tk.LEFT,
            fill=tk.Y,
            padx=(0, 10),
        )

        self.algo_choice_var = tk.StringVar(value="Both")

        ttk.Label(
            left_panel,
            text="Execution Mode:",
            style="Subheader.TLabel",
        ).grid(
            row=0,
            column=0,
            columnspan=2,
            sticky=tk.W,
            pady=(0, 4),
        )

        for idx, mode in enumerate(("GA", "MA", "Both"), start=1):
            label = {
                "GA": "Genetic Algorithm (GA) only",
                "MA": "Memetic Algorithm (MA) only",
                "Both": "Run Both Sequentially (GA then MA)",
            }[mode]

            ttk.Radiobutton(
                left_panel,
                text=label,
                variable=self.algo_choice_var,
                value=mode,
            ).grid(
                row=idx,
                column=0,
                columnspan=2,
                sticky=tk.W,
                pady=2,
            )

        params = [
            ("Population Size (N):", "param_n_var", "30"),
            ("Max Evaluations (E_max):", "param_emax_var", "1500"),
            ("Crossover Rate (P_c):", "param_pc_var", "0.80"),
            ("Mutation Rate (P_m):", "param_pm_var", "0.05"),
            ("MA Local Search Depth (I_max):", "param_imax_var", "5"),
            ("MA Neighbor Sample Limit:", "param_sample_var", "20"),
            ("Random Seed (blank=random):", "param_seed_var", "42"),
        ]

        row_idx = 5

        ttk.Separator(
            left_panel,
            orient=tk.HORIZONTAL,
        ).grid(
            row=4,
            column=0,
            columnspan=2,
            sticky=tk.EW,
            pady=8,
        )

        for label_text, attr_name, default_val in params:
            var = tk.StringVar(value=default_val)
            setattr(self, attr_name, var)

            ttk.Label(
                left_panel,
                text=label_text,
            ).grid(
                row=row_idx,
                column=0,
                sticky=tk.W,
                pady=4,
                padx=(0, 8),
            )

            ttk.Entry(
                left_panel,
                textvariable=var,
                width=12,
            ).grid(
                row=row_idx,
                column=1,
                sticky=tk.E,
                pady=4,
            )

            row_idx += 1

        self.run_btn = ttk.Button(
            left_panel,
            text="Start Optimization",
            style="Primary.TButton",
            command=self._start_optimization_clicked,
        )
        self.run_btn.grid(
            row=row_idx,
            column=0,
            columnspan=2,
            sticky=tk.EW,
            pady=(14, 4),
        )

        self.stop_btn = ttk.Button(
            left_panel,
            text="Stop Run",
            command=self._stop_optimization_clicked,
            state=tk.DISABLED,
        )
        self.stop_btn.grid(
            row=row_idx + 1,
            column=0,
            columnspan=2,
            sticky=tk.EW,
            pady=4,
        )

        right_panel = ttk.Frame(self.tab_run)
        right_panel.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True,
        )

        telemetry_box = ttk.LabelFrame(
            right_panel,
            text="Live Solving Progress",
            padding=10,
        )
        telemetry_box.pack(fill=tk.X, pady=(0, 8))

        self.progress_var = tk.DoubleVar(value=0.0)

        self.progress_bar = ttk.Progressbar(
            telemetry_box,
            variable=self.progress_var,
            maximum=100.0,
        )
        self.progress_bar.pack(fill=tk.X, pady=(0, 6))

        self.live_info_var = tk.StringVar(
            value=(
                "No run executed yet. Configure parameters "
                "and click 'Start Optimization'."
            )
        )

        ttk.Label(
            telemetry_box,
            textvariable=self.live_info_var,
            style="Status.TLabel",
        ).pack(anchor=tk.W)

        plot_box = ttk.LabelFrame(
            right_panel,
            text=(
                "Convergence Progress "
                "(Hard Violations H & Soft Penalty Q vs. Evaluations)"
            ),
            padding=8,
        )
        plot_box.pack(fill=tk.BOTH, expand=True)

        self.convergence_canvas = tk.Canvas(
            plot_box,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.convergence_canvas.pack(fill=tk.BOTH, expand=True)

        self.convergence_canvas.bind(
            "<Configure>",
            lambda _e: self._draw_convergence_chart(),
        )

    # ------------------------------------------------------------------
    # Tab 3: Timetable Viewer
    # ------------------------------------------------------------------

    def _build_viewer_tab(self) -> None:
        """Build filterable timetable grid and manual editor."""
        controls = ttk.Frame(self.tab_viewer)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(controls, text="Solution:").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )

        self.viewer_algo_var = tk.StringVar()

        self.viewer_algo_combo = ttk.Combobox(
            controls,
            textvariable=self.viewer_algo_var,
            state="readonly",
            width=26,
        )
        self.viewer_algo_combo.pack(
            side=tk.LEFT,
            padx=(0, 12),
        )

        self.viewer_algo_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._on_solution_selected(),
        )

        ttk.Label(controls, text="Filter By:").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )

        self.filter_mode_var = tk.StringVar(value="Student Group")

        filter_mode_combo = ttk.Combobox(
            controls,
            textvariable=self.filter_mode_var,
            values=("Student Group", "Instructor", "Room"),
            state="readonly",
            width=15,
        )
        filter_mode_combo.pack(
            side=tk.LEFT,
            padx=(0, 8),
        )

        filter_mode_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._populate_filter_entities(),
        )

        ttk.Label(controls, text="Entity:").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )

        self.filter_entity_var = tk.StringVar()

        self.filter_entity_combo = ttk.Combobox(
            controls,
            textvariable=self.filter_entity_var,
            state="readonly",
            width=28,
        )
        self.filter_entity_combo.pack(
            side=tk.LEFT,
            padx=(0, 12),
        )

        self.filter_entity_combo.bind(
            "<<ComboboxSelected>>",
            lambda _e: self._draw_timetable_grid(),
        )

        self.schedule_summary_var = tk.StringVar(
            value="Generate a timetable first."
        )

        ttk.Label(
            controls,
            textvariable=self.schedule_summary_var,
            style="Subheader.TLabel",
        ).pack(side=tk.RIGHT)

        edit_box = ttk.LabelFrame(
            self.tab_viewer,
            text=(
                "Manual Timetable Modification & "
                "Automatic Hard-Constraint Clash Interception"
            ),
            padding=8,
        )
        edit_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(edit_box, text="Session:").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )

        self.edit_session_var = tk.StringVar()

        self.edit_session_combo = ttk.Combobox(
            edit_box,
            textvariable=self.edit_session_var,
            state="readonly",
            width=32,
        )
        self.edit_session_combo.pack(
            side=tk.LEFT,
            padx=(0, 8),
        )

        ttk.Label(edit_box, text="New Timeslot:").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )

        self.edit_timeslot_var = tk.StringVar()

        self.edit_timeslot_combo = ttk.Combobox(
            edit_box,
            textvariable=self.edit_timeslot_var,
            state="readonly",
            width=16,
        )
        self.edit_timeslot_combo.pack(
            side=tk.LEFT,
            padx=(0, 8),
        )

        ttk.Label(edit_box, text="New Room:").pack(
            side=tk.LEFT,
            padx=(0, 4),
        )

        self.edit_room_var = tk.StringVar()

        self.edit_room_combo = ttk.Combobox(
            edit_box,
            textvariable=self.edit_room_var,
            state="readonly",
            width=22,
        )
        self.edit_room_combo.pack(
            side=tk.LEFT,
            padx=(0, 8),
        )

        ttk.Button(
            edit_box,
            text="Apply & Validate Change",
            style="Primary.TButton",
            command=self._apply_manual_change_clicked,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            edit_box,
            text="Re-schedule / Auto-Repair",
            command=self._reschedule_clicked,
        ).pack(side=tk.LEFT)

        grid_frame = ttk.Frame(self.tab_viewer)
        grid_frame.pack(fill=tk.BOTH, expand=True)

        self.timetable_canvas = tk.Canvas(
            grid_frame,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )

        y_scroll = ttk.Scrollbar(
            grid_frame,
            orient=tk.VERTICAL,
            command=self.timetable_canvas.yview,
        )

        x_scroll = ttk.Scrollbar(
            grid_frame,
            orient=tk.HORIZONTAL,
            command=self.timetable_canvas.xview,
        )

        self.timetable_canvas.configure(
            yscrollcommand=y_scroll.set,
            xscrollcommand=x_scroll.set,
        )

        self.timetable_canvas.grid(
            row=0,
            column=0,
            sticky=tk.NSEW,
        )
        y_scroll.grid(row=0, column=1, sticky=tk.NS)
        x_scroll.grid(row=1, column=0, sticky=tk.EW)

        grid_frame.rowconfigure(0, weight=1)
        grid_frame.columnconfigure(0, weight=1)

        self.timetable_canvas.bind(
            "<Configure>",
            lambda _e: self._draw_timetable_grid(),
        )

    # ------------------------------------------------------------------
    # Tab 4: Comparison
    # ------------------------------------------------------------------

    def _build_compare_tab(self) -> None:
        """Build GA vs MA comparison table and benchmark controls."""
        toolbar = ttk.Frame(self.tab_compare)
        toolbar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(
            toolbar,
            text="Repeated Benchmark Runs:",
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.bench_runs_var = tk.StringVar(value="10")

        ttk.Entry(
            toolbar,
            textvariable=self.bench_runs_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.bench_btn = ttk.Button(
            toolbar,
            text="Run Multi-Seed Benchmark (GA vs MA)",
            style="Primary.TButton",
            command=self._run_benchmark_clicked,
        )
        self.bench_btn.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            toolbar,
            text="Export Comparison CSV...",
            command=self._export_comparison_clicked,
        ).pack(side=tk.LEFT)

        cols = (
            "algorithm",
            "runs",
            "feasible_rate",
            "mean_h",
            "mean_q",
            "median_q",
            "std_q",
            "best_q",
            "worst_q",
            "mean_ms",
            "mean_mem_mb",
        )

        headings = (
            "Algorithm",
            "Runs",
            "Success Rate (%)",
            "Mean H(X)",
            "Mean Q(X)",
            "Median Q(X)",
            "Std Dev Q(X)",
            "Best Q(X)",
            "Worst Q(X)",
            "Mean Time (ms)",
            "Peak Mem (MB)",
        )

        self.compare_tree = ttk.Treeview(
            self.tab_compare,
            columns=cols,
            show="headings",
            height=6,
        )

        for col, heading in zip(cols, headings):
            self.compare_tree.heading(col, text=heading)
            self.compare_tree.column(
                col,
                width=100,
                anchor=tk.CENTER,
            )

        self.compare_tree.column(
            "algorithm",
            width=180,
            anchor=tk.W,
        )

        self.compare_tree.pack(fill=tk.X, pady=(0, 10))

        chart_box = ttk.LabelFrame(
            self.tab_compare,
            text="Side-by-Side Visual Comparison (GA vs. MA)",
            padding=8,
        )
        chart_box.pack(fill=tk.BOTH, expand=True)

        self.compare_canvas = tk.Canvas(
            chart_box,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.compare_canvas.pack(fill=tk.BOTH, expand=True)

        self.compare_canvas.bind(
            "<Configure>",
            lambda _e: self._draw_comparison_chart(),
        )

    # ------------------------------------------------------------------
    # Tab 5: Export & History
    # ------------------------------------------------------------------

    def _build_export_tab(self) -> None:
        """Build export buttons and SQLite run history table."""
        export_box = ttk.LabelFrame(
            self.tab_export,
            text="Export Active Timetable",
            padding=10,
        )
        export_box.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(
            export_box,
            text="Export Timetable to CSV...",
            command=self._export_csv_clicked,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Button(
            export_box,
            text="Export Timetable to JSON...",
            command=self._export_json_clicked,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Button(
            export_box,
            text="Export Color-Coded HTML...",
            command=self._export_html_clicked,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Button(
            export_box,
            text="Export Comparison CSV...",
            command=self._export_comparison_clicked,
        ).pack(side=tk.LEFT, padx=6)

        hist_box = ttk.LabelFrame(
            self.tab_export,
            text="SQLite Optimization Run History",
            padding=8,
        )
        hist_box.pack(fill=tk.BOTH, expand=True)

        cols = (
            "id",
            "created_at",
            "instance",
            "algorithm",
            "h",
            "q",
            "evals",
            "runtime",
            "mem",
        )

        headings = (
            "Run #",
            "Timestamp",
            "Instance",
            "Algorithm",
            "H(X)",
            "Q(X)",
            "Evaluations",
            "Time (s)",
            "Peak Mem (MB)",
        )

        self.history_tree = ttk.Treeview(
            hist_box,
            columns=cols,
            show="headings",
        )

        for col, heading in zip(cols, headings):
            self.history_tree.heading(col, text=heading)
            self.history_tree.column(
                col,
                width=110,
                anchor=tk.CENTER,
            )

        self.history_tree.column(
            "algorithm",
            width=180,
            anchor=tk.W,
        )

        self.history_tree.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # Data Refresh
    # ------------------------------------------------------------------

    def _refresh_all_data_views(self) -> None:
        """Reload Treeviews, dropdowns, and weight fields."""
        inst = self.instance

        self.instance_badge_var.set(
            f"Instance: {inst.name} | "
            f"Sessions: {len(inst.sessions)} | "
            f"Rooms: {len(inst.rooms)} | "
            f"Instructors: {len(inst.instructors)} | "
            f"Groups: {len(inst.groups)}"
        )

        self.w_gap_var.set(str(inst.weights.student_gap_weight))
        self.w_var_var.set(str(inst.weights.workload_variance_weight))
        self.w_pref_var.set(str(inst.weights.preference_penalty_weight))

        for tree in (
            self.sessions_tree,
            self.instructors_tree,
            self.rooms_tree,
            self.groups_tree,
        ):
            for item in tree.get_children():
                tree.delete(item)

        for session in inst.sessions:
            self.sessions_tree.insert(
                "",
                tk.END,
                values=(
                    session.id,
                    f"{session.course_code} - {session.course_name}",
                    session.session_type,
                    session.instructor_id,
                    session.group_id,
                    session.required_room_type,
                    ", ".join(session.required_equipment),
                ),
            )

        for instructor in inst.instructors:
            self.instructors_tree.insert(
                "",
                tk.END,
                values=(
                    instructor.id,
                    instructor.name,
                    ",".join(
                        str(x) for x in instructor.unavailable_slots
                    ),
                    ",".join(
                        str(x) for x in instructor.preferred_slots
                    ),
                ),
            )

        for room in inst.rooms:
            self.rooms_tree.insert(
                "",
                tk.END,
                values=(
                    room.id,
                    room.name,
                    room.capacity,
                    room.room_type,
                    ", ".join(room.equipment),
                ),
            )

        for group in inst.groups:
            self.groups_tree.insert(
                "",
                tk.END,
                values=(
                    group.id,
                    group.name,
                    group.size,
                    group.level,
                ),
            )

        self._populate_filter_entities()

        self.edit_session_combo["values"] = [
            f"{s.id} | {s.course_code} ({s.session_type})"
            for s in inst.sessions
        ]

        self.edit_timeslot_combo["values"] = [
            f"{t.id}: {t.label}"
            for t in inst.timeslots
        ]

        self.edit_room_combo["values"] = [
            f"{r.id}: {r.name} ({r.room_type}, cap={r.capacity})"
            for r in inst.rooms
        ]

        if inst.sessions:
            self.edit_session_combo.current(0)
        else:
            self.edit_session_var.set("")

        if inst.timeslots:
            self.edit_timeslot_combo.current(0)
        else:
            self.edit_timeslot_var.set("")

        if inst.rooms:
            self.edit_room_combo.current(0)
        else:
            self.edit_room_var.set("")

    # ------------------------------------------------------------------
    # Presets and JSON
    # ------------------------------------------------------------------

    def _load_preset_clicked(self) -> None:
        """Load a built-in preset and persist it to SQLite."""
        key = self.preset_var.get()

        if key not in PRESET_BUILDERS:
            messagebox.showerror(
                "Error",
                f"Unknown preset '{key}'.",
            )
            return

        if self._worker_thread is not None and self._worker_thread.is_alive():
            messagebox.showwarning(
                "Optimization Running",
                "Stop the current optimization before changing the dataset.",
            )
            return

        try:
            new_instance = PRESET_BUILDERS[key]()
            errors = new_instance.validate()

            if errors:
                raise ValueError("\n".join(errors))

            self.db.save_instance(new_instance)
            self.instance = new_instance

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Loaded preset '{self.instance.name}' and saved to SQLite."
            )

        except Exception as exc:
            messagebox.showerror(
                "Preset Loading Failed",
                str(exc),
            )

    def _import_json_clicked(self) -> None:
        """Import a ProblemInstance from a JSON file."""
        path_str = filedialog.askopenfilename(
            title="Import Instance JSON",
            initialdir=str(self.data_dir),
            filetypes=[("JSON files", "*.json")],
        )

        if not path_str:
            return

        if self._worker_thread is not None and self._worker_thread.is_alive():
            messagebox.showwarning(
                "Optimization Running",
                "Stop the current optimization before importing a dataset.",
            )
            return

        try:
            loaded = ProblemInstance.load_json(path_str)
            errors = loaded.validate()

            if errors:
                messagebox.showerror(
                    "Invalid Instance",
                    "\n".join(errors),
                )
                return

            self.db.save_instance(loaded)
            self.instance = loaded

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Imported '{loaded.name}' from {Path(path_str).name}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Import Failed",
                str(exc),
            )

    def _export_instance_json(self) -> None:
        """Save the current ProblemInstance to JSON."""
        path_str = filedialog.asksaveasfilename(
            title="Save Instance JSON",
            defaultextension=".json",
            initialfile=f"{self.instance.name}.json",
            filetypes=[("JSON files", "*.json")],
        )

        if not path_str:
            return

        try:
            self.instance.save_json(path_str)
            self.status_var.set(
                f"Saved instance JSON to {path_str}."
            )
        except Exception as exc:
            messagebox.showerror(
                "Export Failed",
                str(exc),
            )

    def _validate_domains_clicked(self) -> None:
        """Validate pre-filtered domains D_s."""
        try:
            domains = build_domain_map(self.instance)
            sizes = [len(domain) for domain in domains]

            if not sizes:
                raise ValueError("The instance contains no sessions.")

            messagebox.showinfo(
                "Domain Validation Passed",
                f"All {len(domains)} sessions have non-empty feasible domains D_s.\n"
                f"Min |D_s| = {min(sizes)}, "
                f"Avg |D_s| = {sum(sizes) / len(sizes):.1f}, "
                f"Max |D_s| = {max(sizes)}.",
            )

        except Exception as exc:
            messagebox.showerror(
                "Domain Validation Error",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Constraint Weights
    # ------------------------------------------------------------------

    def _save_weights_clicked(self) -> None:
        """Validate and persist updated soft constraint weights."""
        try:
            w1 = float(self.w_gap_var.get())
            w2 = float(self.w_var_var.get())
            w3 = float(self.w_pref_var.get())

            weights = (w1, w2, w3)

            if not all(math.isfinite(value) for value in weights):
                raise ValueError(
                    "Weights must be finite numeric values."
                )

            if any(value < 0 for value in weights):
                raise ValueError(
                    "Weights must be non-negative."
                )

            new_weights = ConstraintWeights(w1, w2, w3)

            self.db.update_weights(new_weights)
            self.instance.weights = new_weights

            if self.active_chromosome is not None:
                self.active_evaluation = evaluate_schedule(
                    self.instance,
                    self.active_chromosome,
                    collect_details=True,
                )

                self._sync_active_result()
                self._draw_timetable_grid()

            self.status_var.set(
                "Constraint weights updated in SQLite."
            )

        except (ValueError, TypeError) as exc:
            messagebox.showerror(
                "Invalid Weights",
                str(exc),
            )

        except Exception as exc:
            messagebox.showerror(
                "Database Error",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Instructor CRUD
    # ------------------------------------------------------------------

    def _add_instructor_dialog(self) -> None:
        """Add or update an instructor record."""
        inst_id = simpledialog.askstring(
            "Instructor ID",
            "Enter Instructor ID (e.g., DR21):",
            parent=self.root,
        )

        if not inst_id:
            return

        name = simpledialog.askstring(
            "Instructor Name",
            "Enter full name:",
            parent=self.root,
        )

        if not name:
            return

        unavail_str = simpledialog.askstring(
            "Unavailable Slots",
            "Comma-separated timeslot IDs (optional):",
            initialvalue="",
            parent=self.root,
        )

        pref_str = simpledialog.askstring(
            "Preferred Slots",
            "Comma-separated timeslot IDs (optional):",
            initialvalue="",
            parent=self.root,
        )

        try:
            unavail = tuple(
                int(x.strip())
                for x in (unavail_str or "").split(",")
                if x.strip()
            )

            pref = tuple(
                int(x.strip())
                for x in (pref_str or "").split(",")
                if x.strip()
            )

            valid_ids = {
                t.id for t in self.instance.timeslots
            }

            if any(t not in valid_ids for t in unavail + pref):
                raise ValueError(
                    "One or more timeslot IDs do not exist."
                )

            new_inst = Instructor(
                inst_id.strip(),
                name.strip(),
                unavail,
                pref,
            )

            self.db.upsert_instructor(new_inst)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Saved instructor {new_inst.id} to SQLite."
            )

        except Exception as exc:
            messagebox.showerror(
                "Invalid Instructor Input",
                str(exc),
            )

    def _delete_selected_instructor(self) -> None:
        """Delete selected instructor and dependent sessions."""
        sel = self.instructors_tree.selection()

        if not sel:
            messagebox.showwarning(
                "Selection Required",
                "Select an instructor row first.",
            )
            return

        inst_id = str(
            self.instructors_tree.item(
                sel[0],
                "values",
            )[0]
        )

        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete instructor '{inst_id}' and dependent sessions?",
        ):
            return

        try:
            self.db.delete_instructor(inst_id)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Deleted instructor {inst_id}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Delete Failed",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Room CRUD
    # ------------------------------------------------------------------

    def _add_room_dialog(self) -> None:
        """Add or update a room record."""
        room_id = simpledialog.askstring(
            "Room ID",
            "Enter Room ID (e.g., LH6):",
            parent=self.root,
        )

        if not room_id:
            return

        name = simpledialog.askstring(
            "Room Name",
            "Enter Room Name:",
            parent=self.root,
        )

        if not name:
            return

        cap = simpledialog.askinteger(
            "Capacity",
            "Enter room capacity:",
            minvalue=1,
            maxvalue=1000,
            parent=self.root,
        )

        if cap is None:
            return

        rtype = simpledialog.askstring(
            "Room Type",
            "Enter room type (Lecture Hall, Tutorial Room, Computer Lab):",
            initialvalue="Lecture Hall",
            parent=self.root,
        )

        if not rtype:
            return

        eq_str = simpledialog.askstring(
            "Equipment",
            "Comma-separated equipment (e.g., Projector,Whiteboard):",
            initialvalue="Projector",
            parent=self.root,
        )

        eq = tuple(
            x.strip()
            for x in (eq_str or "").split(",")
            if x.strip()
        )

        try:
            room = Room(
                room_id.strip(),
                name.strip(),
                cap,
                rtype.strip(),
                eq,
            )

            self.db.upsert_room(room)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Saved room {room.id} to SQLite."
            )

        except Exception as exc:
            messagebox.showerror(
                "Room Error",
                str(exc),
            )

    def _delete_selected_room(self) -> None:
        """Delete selected room."""
        sel = self.rooms_tree.selection()

        if not sel:
            messagebox.showwarning(
                "Selection Required",
                "Select a room row first.",
            )
            return

        room_id = str(
            self.rooms_tree.item(
                sel[0],
                "values",
            )[0]
        )

        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete room '{room_id}'?",
        ):
            return

        try:
            self.db.delete_room(room_id)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Deleted room {room_id}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Delete Failed",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Student Group CRUD
    # ------------------------------------------------------------------

    def _add_group_dialog(self) -> None:
        """Add or update a student group."""
        grp_id = simpledialog.askstring(
            "Group ID",
            "Enter Group ID (e.g., L1C):",
            parent=self.root,
        )

        if not grp_id:
            return

        name = simpledialog.askstring(
            "Group Name",
            "Enter Group Name:",
            parent=self.root,
        )

        if not name:
            return

        size = simpledialog.askinteger(
            "Group Size",
            "Enter student count:",
            minvalue=1,
            maxvalue=500,
            parent=self.root,
        )

        if size is None:
            return

        level = simpledialog.askinteger(
            "Level",
            "Enter academic level (1-5):",
            minvalue=1,
            maxvalue=10,
            initialvalue=1,
            parent=self.root,
        )

        if level is None:
            return

        try:
            grp = StudentGroup(
                grp_id.strip(),
                name.strip(),
                size,
                level,
            )

            self.db.upsert_group(grp)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Saved student group {grp.id} to SQLite."
            )

        except Exception as exc:
            messagebox.showerror(
                "Group Error",
                str(exc),
            )

    def _delete_selected_group(self) -> None:
        """Delete selected group and dependent sessions."""
        sel = self.groups_tree.selection()

        if not sel:
            messagebox.showwarning(
                "Selection Required",
                "Select a student group row first.",
            )
            return

        grp_id = str(
            self.groups_tree.item(
                sel[0],
                "values",
            )[0]
        )

        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete group '{grp_id}' and dependent sessions?",
        ):
            return

        try:
            self.db.delete_group(grp_id)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Deleted group {grp_id}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Delete Failed",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Session CRUD
    # ------------------------------------------------------------------

    def _add_session_dialog(self) -> None:
        """Add or update an academic session."""
        s_id = simpledialog.askstring(
            "Session ID",
            "Enter Session ID (e.g., BUE121):",
            parent=self.root,
        )

        if not s_id:
            return

        code = simpledialog.askstring(
            "Course Code",
            "Enter Course Code (e.g., 26CSCI201):",
            parent=self.root,
        )

        if not code:
            return

        cname = simpledialog.askstring(
            "Course Name",
            "Enter Course Name:",
            parent=self.root,
        )

        if not cname:
            return

        stype = simpledialog.askstring(
            "Session Type",
            "Enter Session Type (Lecture, Tutorial, Lab):",
            initialvalue="Lecture",
            parent=self.root,
        )

        if not stype:
            return

        inst_id = simpledialog.askstring(
            "Instructor ID",
            f"Available: {', '.join(i.id for i in self.instance.instructors[:8])}",
            parent=self.root,
        )

        if not inst_id:
            return

        grp_id = simpledialog.askstring(
            "Group ID",
            f"Available: {', '.join(g.id for g in self.instance.groups[:8])}",
            parent=self.root,
        )

        if not grp_id:
            return

        rtype = simpledialog.askstring(
            "Required Room Type",
            "Lecture Hall, Tutorial Room, or Computer Lab:",
            initialvalue="Lecture Hall",
            parent=self.root,
        )

        if not rtype:
            return

        eq_str = simpledialog.askstring(
            "Required Equipment",
            "Comma-separated (optional):",
            initialvalue="Projector",
            parent=self.root,
        )

        if inst_id.strip() not in self.instance.instructor_by_id:
            messagebox.showerror(
                "Invalid Instructor",
                f"Unknown instructor ID '{inst_id}'.",
            )
            return

        if grp_id.strip() not in self.instance.group_by_id:
            messagebox.showerror(
                "Invalid Group",
                f"Unknown group ID '{grp_id}'.",
            )
            return

        eq = tuple(
            x.strip()
            for x in (eq_str or "").split(",")
            if x.strip()
        )

        try:
            sess = Session(
                id=s_id.strip(),
                course_code=code.strip(),
                course_name=cname.strip(),
                session_type=stype.strip(),
                instructor_id=inst_id.strip(),
                group_id=grp_id.strip(),
                required_room_type=rtype.strip(),
                required_equipment=eq,
            )

            self.db.upsert_session(sess)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Saved session {sess.id} to SQLite."
            )

        except Exception as exc:
            messagebox.showerror(
                "Session Error",
                str(exc),
            )

    def _delete_selected_session(self) -> None:
        """Delete selected session."""
        sel = self.sessions_tree.selection()

        if not sel:
            messagebox.showwarning(
                "Selection Required",
                "Select a session row first.",
            )
            return

        s_id = str(
            self.sessions_tree.item(
                sel[0],
                "values",
            )[0]
        )

        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete session '{s_id}'?",
        ):
            return

        try:
            self.db.delete_session(s_id)
            self.instance = self.db.load_instance()

            self._invalidate_results()
            self._refresh_all_data_views()

            self.status_var.set(
                f"Deleted session {s_id}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Delete Failed",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Solver Configuration
    # ------------------------------------------------------------------

    def _parse_solver_configs(self) -> Tuple[GAConfig, MAConfig]:
        """Parse and validate GA/MA parameters."""
        pop_size = int(self.param_n_var.get().strip())
        max_evals = int(self.param_emax_var.get().strip())

        pc = float(self.param_pc_var.get().strip())
        pm = float(self.param_pm_var.get().strip())

        imax = int(self.param_imax_var.get().strip())
        sample_limit = int(self.param_sample_var.get().strip())

        seed_raw = self.param_seed_var.get().strip()
        seed = int(seed_raw) if seed_raw else None

        ga_cfg = GAConfig(
            population_size=pop_size,
            max_evaluations=max_evals,
            crossover_rate=pc,
            mutation_rate=pm,
            seed=seed,
        )

        ma_cfg = MAConfig(
            population_size=pop_size,
            max_evaluations=max_evals,
            crossover_rate=pc,
            mutation_rate=pm,
            local_search_depth=imax,
            neighborhood_sample_limit=sample_limit,
            seed=seed,
        )

        ga_cfg.validate()
        ma_cfg.validate()

        return ga_cfg, ma_cfg

    # ------------------------------------------------------------------
    # Start Optimization
    # ------------------------------------------------------------------

    def _start_optimization_clicked(self) -> None:
        """Run GA/MA in a background thread using a fixed dataset snapshot."""
        if (
            self._worker_thread is not None
            and self._worker_thread.is_alive()
        ):
            messagebox.showinfo(
                "Busy",
                "An optimization task is already running.",
            )
            return

        try:
            ga_cfg, ma_cfg = self._parse_solver_configs()
            build_domain_map(self.instance)

        except Exception as exc:
            messagebox.showerror(
                "Invalid Configuration",
                str(exc),
            )
            return

        mode = self.algo_choice_var.get()

        # Freeze the problem instance for the complete optimization run.
        instance_snapshot = copy.deepcopy(self.instance)

        self._stop_event.clear()
        self.results_by_algo.clear()
        self.benchmark_runs.clear()

        self._latest_summary_rows = []
        self.progress_var.set(0.0)

        self.run_btn.configure(state=tk.DISABLED)
        self.bench_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        self.status_var.set(
            f"Running {mode} optimization on {instance_snapshot.name}..."
        )

        self._draw_convergence_chart()

        def worker() -> None:
            """Execute selected optimization algorithms on background thread."""
            try:
                algos = (
                    ["GA", "MA"]
                    if mode == "Both"
                    else [mode]
                )

                for algo in algos:
                    if self._stop_event.is_set():
                        break

                    def on_prog(
                        evals: int,
                        emax: int,
                        best_ev: EvaluationResult,
                        gen: int,
                        a: str = algo,
                    ) -> None:
                        """Enqueue periodic optimization progress updates for GUI."""
                        self._msg_queue.put(
                            (
                                "progress",
                                (a, evals, emax, best_ev, gen),
                            )
                        )

                    if algo == "GA":
                        result = run_ga(
                            instance_snapshot,
                            ga_cfg,
                            on_progress=on_prog,
                            stop_event=self._stop_event,
                        )

                    else:
                        result = run_ma(
                            instance_snapshot,
                            ma_cfg,
                            on_progress=on_prog,
                            stop_event=self._stop_event,
                        )

                    self._msg_queue.put(
                        ("algo_done", (algo, result))
                    )

                self._msg_queue.put(
                    ("all_done", None)
                )

            except Exception as exc:
                self._msg_queue.put(
                    ("error", str(exc))
                )

        self._worker_thread = threading.Thread(
            target=worker,
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_optimization_clicked(self) -> None:
        """Signal the background solver to stop gracefully."""
        self._stop_event.set()
        self.status_var.set("Stopping optimization...")

    # ------------------------------------------------------------------
    # Multi-Seed Benchmark
    # ------------------------------------------------------------------

    def _run_benchmark_clicked(self) -> None:
        """Execute repeated GA and MA runs using matching random seeds."""
        if (
            self._worker_thread is not None
            and self._worker_thread.is_alive()
        ):
            messagebox.showinfo(
                "Busy",
                "An optimization task is already running.",
            )
            return

        try:
            num_runs = int(self.bench_runs_var.get().strip())

            if num_runs < 1 or num_runs > 50:
                raise ValueError(
                    "Number of repeated runs must be between 1 and 50."
                )

            ga_cfg, ma_cfg = self._parse_solver_configs()
            build_domain_map(self.instance)

        except Exception as exc:
            messagebox.showerror(
                "Invalid Benchmark Settings",
                str(exc),
            )
            return

        instance_snapshot = copy.deepcopy(self.instance)

        self._stop_event.clear()
        self.benchmark_runs.clear()

        self.run_btn.configure(state=tk.DISABLED)
        self.bench_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        base_seed = (
            ga_cfg.seed
            if ga_cfg.seed is not None
            else 1000
        )

        self.progress_var.set(0.0)

        self.status_var.set(
            f"Running {num_runs}-seed benchmark (GA & MA)..."
        )

        def worker() -> None:
            """Run multi-seed GA vs. MA benchmark in background worker thread."""
            try:
                runs_out: List[OptimizationResult] = []

                total_jobs = num_runs * 2
                done = 0

                for idx in range(num_runs):
                    if self._stop_event.is_set():
                        break

                    seed = base_seed + idx

                    g_res = run_ga(
                        instance_snapshot,
                        GAConfig(
                            population_size=ga_cfg.population_size,
                            max_evaluations=ga_cfg.max_evaluations,
                            crossover_rate=ga_cfg.crossover_rate,
                            mutation_rate=ga_cfg.mutation_rate,
                            seed=seed,
                        ),
                        stop_event=self._stop_event,
                    )

                    runs_out.append(g_res)
                    done += 1

                    self._msg_queue.put(
                        ("bench_step", (done, total_jobs, g_res))
                    )

                    if self._stop_event.is_set():
                        break

                    m_res = run_ma(
                        instance_snapshot,
                        MAConfig(
                            population_size=ma_cfg.population_size,
                            max_evaluations=ma_cfg.max_evaluations,
                            crossover_rate=ma_cfg.crossover_rate,
                            mutation_rate=ma_cfg.mutation_rate,
                            local_search_depth=ma_cfg.local_search_depth,
                            neighborhood_sample_limit=ma_cfg.neighborhood_sample_limit,
                            seed=seed,
                        ),
                        stop_event=self._stop_event,
                    )

                    runs_out.append(m_res)
                    done += 1

                    self._msg_queue.put(
                        ("bench_step", (done, total_jobs, m_res))
                    )

                self._msg_queue.put(
                    (
                        "bench_done",
                        (runs_out, self._stop_event.is_set()),
                    )
                )

            except Exception as exc:
                self._msg_queue.put(
                    ("error", str(exc))
                )

        self._worker_thread = threading.Thread(
            target=worker,
            daemon=True,
        )
        self._worker_thread.start()

    # ------------------------------------------------------------------
    # Worker Queue
    # ------------------------------------------------------------------

    def _poll_worker_queue(self) -> None:
        """Process background worker messages on the Tkinter main thread."""
        try:
            while True:
                kind, payload = self._msg_queue.get_nowait()

                if kind == "progress":
                    algo, evals, emax, best_ev, gen = payload

                    pct = min(
                        100.0,
                        (evals / max(1, emax)) * 100.0,
                    )

                    self.progress_var.set(pct)

                    self.live_info_var.set(
                        f"[{algo}] Gen {gen} | "
                        f"Evals: {evals}/{emax} | "
                        f"Best H(X) = {best_ev.hard_violations} | "
                        f"Best Q(X) = {best_ev.soft_penalty:.2f} | "
                        f"Feasible: {'YES' if best_ev.is_feasible else 'NO'}"
                    )

                elif kind == "algo_done":
                    algo, result = payload

                    self.results_by_algo[algo] = result

                    self.db.record_run_result(result)

                    self.active_algo_key = algo
                    self.active_chromosome = list(
                        result.best_chromosome
                    )
                    self.active_evaluation = result.best_evaluation

                    self.viewer_algo_combo["values"] = list(
                        self.results_by_algo.keys()
                    )

                    self.viewer_algo_var.set(algo)

                    self._draw_convergence_chart()
                    self._draw_timetable_grid()

                    self._update_comparison_table(
                        list(self.results_by_algo.values())
                    )

                    self._refresh_run_history()

                elif kind == "all_done":
                    self.run_btn.configure(state=tk.NORMAL)
                    self.bench_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)

                    stopped = self._stop_event.is_set()

                    if self.results_by_algo:
                        summary = " | ".join(
                            f"{key}: "
                            f"H={value.best_evaluation.hard_violations}, "
                            f"Q={value.best_evaluation.soft_penalty:.2f}, "
                            f"E={value.evaluations_used}, "
                            f"{value.runtime_seconds:.2f}s"
                            for key, value in self.results_by_algo.items()
                        )

                        self.live_info_var.set(
                            f"{'Stopped' if stopped else 'Completed'} — {summary}"
                        )

                        self.status_var.set(
                            f"{'Optimization stopped' if stopped else 'Finished optimization'}. "
                            f"{summary}"
                        )

                    else:
                        self.status_var.set(
                            "Optimization stopped before producing results."
                            if stopped
                            else "Optimization finished without results."
                        )

                elif kind == "bench_step":
                    done, total, result = payload

                    self.progress_var.set(
                        (done / max(1, total)) * 100.0
                    )

                    self.status_var.set(
                        f"Benchmark {done}/{total}: "
                        f"{result.algorithm} seed={result.seed} -> "
                        f"H={result.best_evaluation.hard_violations}, "
                        f"Q={result.best_evaluation.soft_penalty:.2f}"
                    )

                elif kind == "bench_done":
                    runs_out, stopped = payload

                    self.benchmark_runs = runs_out

                    self.run_btn.configure(state=tk.NORMAL)
                    self.bench_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)

                    self._update_comparison_table(
                        self.benchmark_runs
                    )

                    self.status_var.set(
                        f"Benchmark {'stopped' if stopped else 'finished'} "
                        f"({len(self.benchmark_runs)} algorithm runs)."
                    )

                elif kind == "error":
                    self.run_btn.configure(state=tk.NORMAL)
                    self.bench_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)

                    messagebox.showerror(
                        "Solver Error",
                        str(payload),
                    )

                    self.status_var.set(
                        "Error during optimization."
                    )

        except queue.Empty:
            pass

        except Exception as exc:
            # Keep the polling loop alive if a UI/database update fails.
            self.run_btn.configure(state=tk.NORMAL)
            self.bench_btn.configure(state=tk.NORMAL)
            self.stop_btn.configure(state=tk.DISABLED)

            messagebox.showerror(
                "Application Error",
                str(exc),
            )

        finally:
            self.root.after(
                100,
                self._poll_worker_queue,
            )

    # ------------------------------------------------------------------
    # Timetable Selection
    # ------------------------------------------------------------------

    def _on_solution_selected(self) -> None:
        """Switch the active timetable between GA and MA results."""
        key = self.viewer_algo_var.get()

        if key not in self.results_by_algo:
            return

        result = self.results_by_algo[key]

        self.active_algo_key = key
        self.active_chromosome = list(result.best_chromosome)
        self.active_evaluation = result.best_evaluation

        self._draw_timetable_grid()

    def _populate_filter_entities(self) -> None:
        """Update entity dropdown according to selected filter mode."""
        mode = self.filter_mode_var.get()

        if mode == "Student Group":
            values = [
                f"{g.id}: {g.name}"
                for g in self.instance.groups
            ]

        elif mode == "Instructor":
            values = [
                f"{i.id}: {i.name}"
                for i in self.instance.instructors
            ]

        else:
            values = [
                f"{r.id}: {r.name}"
                for r in self.instance.rooms
            ]

        self.filter_entity_combo["values"] = values

        if values:
            self.filter_entity_combo.current(0)
        else:
            self.filter_entity_var.set("")

        self._draw_timetable_grid()

    # ------------------------------------------------------------------
    # Manual Timetable Change
    # ------------------------------------------------------------------

    def _apply_manual_change_clicked(self) -> None:
        """Validate and apply a manual session move."""
        if self.active_chromosome is None:
            messagebox.showwarning(
                "No Schedule",
                "Run GA or MA first to generate a timetable.",
            )
            return

        try:
            sess_str = self.edit_session_var.get()
            ts_str = self.edit_timeslot_var.get()
            room_str = self.edit_room_var.get()

            if not (sess_str and ts_str and room_str):
                raise ValueError(
                    "Select a session, timeslot, and room."
                )

            sess_id = sess_str.split("|", 1)[0].strip()

            session_idx = self.instance.session_index_by_id[sess_id]

            new_ts_id = int(
                ts_str.split(":", 1)[0].strip()
            )

            new_room_id = room_str.split(":", 1)[0].strip()

            valid, reasons, new_eval = validate_manual_change(
                self.instance,
                self.active_chromosome,
                session_idx,
                (new_ts_id, new_room_id),
            )

            if not valid:
                messagebox.showerror(
                    "Clash / Constraint Violation Rejected",
                    "Manual reassignment was REJECTED due to hard-constraint "
                    "violation(s):\n\n- "
                    + "\n- ".join(reasons),
                )

                self.status_var.set(
                    "Manual edit rejected due to hard-constraint clash."
                )
                return

            self.active_chromosome[session_idx] = (
                new_ts_id,
                new_room_id,
            )

            self.active_evaluation = new_eval

            self._sync_active_result()

            self._draw_timetable_grid()

            messagebox.showinfo(
                "Change Accepted",
                f"Session {sess_id} moved to {ts_str} "
                f"in {new_room_id}.\n"
                f"Updated H(X) = {new_eval.hard_violations}, "
                f"Q(X) = {new_eval.soft_penalty:.2f}.",
            )

            self.status_var.set(
                f"Manual change accepted for {sess_id}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Manual Edit Error",
                str(exc),
            )

    def _reschedule_clicked(self) -> None:
        """Auto-repair clashes or invalid assignments."""
        if self.active_chromosome is None:
            messagebox.showwarning(
                "No Schedule",
                "Run GA or MA first to generate a timetable.",
            )
            return

        try:
            updated, new_eval, moved, unresolved = (
                reschedule_affected_sessions(
                    self.instance,
                    self.active_chromosome,
                )
            )

            self.active_chromosome = updated
            self.active_evaluation = new_eval

            self._sync_active_result()
            self._draw_timetable_grid()

            if not moved and not unresolved:
                messagebox.showinfo(
                    "No Re-Scheduling Needed",
                    "All sessions already satisfy their domains D_s "
                    "with zero clashes (H(X) = 0).",
                )

            else:
                messagebox.showinfo(
                    "Re-Scheduling Complete",
                    f"Re-allocated {len(moved)} affected session(s): "
                    f"{', '.join(moved[:10]) or 'None'}.\n"
                    f"Updated H(X) = {new_eval.hard_violations}, "
                    f"Q(X) = {new_eval.soft_penalty:.2f}.\n"
                    + (
                        f"Unresolved clashes remain on: "
                        f"{', '.join(unresolved)}"
                        if unresolved
                        else "All clashes resolved!"
                    ),
                )

            self.status_var.set(
                f"Re-scheduling moved {len(moved)} session(s); "
                f"H={new_eval.hard_violations}, "
                f"Q={new_eval.soft_penalty:.2f}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Re-Scheduling Error",
                str(exc),
            )

    # ------------------------------------------------------------------
    # Timetable Drawing
    # ------------------------------------------------------------------

    def _draw_timetable_grid(self) -> None:
        """Render the color-coded weekly schedule grid."""
        canvas = self.timetable_canvas
        canvas.delete("all")

        if (
            self.active_chromosome is None
            or self.active_evaluation is None
        ):
            canvas.create_text(
                300,
                140,
                text=(
                    "Run GA or MA in Tab 2 "
                    "to visualize the weekly timetable."
                ),
                font=("Arial", 12),
                fill="#64748b",
            )

            self.schedule_summary_var.set(
                "No active timetable."
            )
            return

        if len(self.active_chromosome) != len(self.instance.sessions):
            self.schedule_summary_var.set(
                "The active schedule does not match the current dataset."
            )
            return

        ev = self.active_evaluation

        self.schedule_summary_var.set(
            f"Active ({self.active_algo_key}): "
            f"H(X) = {ev.hard_violations} | "
            f"Q(X) = {ev.soft_penalty:.2f} | "
            f"Feasible: {'YES' if ev.is_feasible else 'NO'}"
        )

        entity_raw = self.filter_entity_var.get()

        if not entity_raw:
            return

        entity_id = entity_raw.split(":", 1)[0].strip()
        mode = self.filter_mode_var.get()

        course_colors: Dict[str, str] = {}

        for session in self.instance.sessions:
            if session.course_code not in course_colors:
                course_colors[session.course_code] = COURSE_PALETTE[
                    len(course_colors) % len(COURSE_PALETTE)
                ]

        cell_map: Dict[
            Tuple[str, int],
            List[Tuple[int, Session, str]],
        ] = {}

        for idx, (ts_id, room_id) in enumerate(
            self.active_chromosome
        ):
            session = self.instance.sessions[idx]

            match = (
                (
                    mode == "Student Group"
                    and session.group_id == entity_id
                )
                or (
                    mode == "Instructor"
                    and session.instructor_id == entity_id
                )
                or (
                    mode == "Room"
                    and room_id == entity_id
                )
            )

            if not match:
                continue

            ts = self.instance.timeslot_by_id.get(ts_id)

            if ts is None:
                continue

            cell_map.setdefault(
                (ts.day, ts.period),
                [],
            ).append(
                (idx, session, room_id)
            )

        days = self.instance.days
        periods = self.instance.periods_per_day

        left_w = 80

        col_w = max(
            170,
            (canvas.winfo_width() - left_w - 20) // max(1, len(days)),
        )

        row_h = 82
        header_h = 36

        canvas.create_rectangle(
            0,
            0,
            left_w,
            header_h,
            fill="#1e3a8a",
            outline="#cbd5e1",
        )

        canvas.create_text(
            left_w // 2,
            header_h // 2,
            text="Period",
            fill="#ffffff",
            font=("Arial", 10, "bold"),
        )

        for d_idx, day in enumerate(days):
            x0 = left_w + d_idx * col_w

            canvas.create_rectangle(
                x0,
                0,
                x0 + col_w,
                header_h,
                fill="#1e3a8a",
                outline="#cbd5e1",
            )

            canvas.create_text(
                x0 + col_w // 2,
                header_h // 2,
                text=day,
                fill="#ffffff",
                font=("Arial", 10, "bold"),
            )

        for period in range(1, periods + 1):
            y0 = header_h + (period - 1) * row_h

            canvas.create_rectangle(
                0,
                y0,
                left_w,
                y0 + row_h,
                fill="#f1f5f9",
                outline="#cbd5e1",
            )

            canvas.create_text(
                left_w // 2,
                y0 + row_h // 2,
                text=f"P{period}",
                font=("Arial", 10, "bold"),
                fill="#1e293b",
            )

            for d_idx, day in enumerate(days):
                x0 = left_w + d_idx * col_w

                entries = cell_map.get(
                    (day, period),
                    [],
                )

                cell_bg = (
                    "#fee2e2"
                    if len(entries) > 1
                    else "#ffffff"
                )

                canvas.create_rectangle(
                    x0,
                    y0,
                    x0 + col_w,
                    y0 + row_h,
                    fill=cell_bg,
                    outline="#cbd5e1",
                )

                if not entries:
                    continue

                sub_h = (row_h - 6) // len(entries)

                for e_idx, (_, session, room_id) in enumerate(entries):
                    card_y0 = y0 + 3 + e_idx * sub_h
                    card_y1 = card_y0 + sub_h - 2

                    fill_c = (
                        "#fecaca"
                        if len(entries) > 1
                        else course_colors.get(
                            session.course_code,
                            "#e2e8f0",
                        )
                    )

                    canvas.create_rectangle(
                        x0 + 4,
                        card_y0,
                        x0 + col_w - 4,
                        card_y1,
                        fill=fill_c,
                        outline="#64748b",
                    )

                    room = self.instance.room_by_id.get(room_id)
                    instructor = self.instance.instructor_by_id.get(
                        session.instructor_id
                    )
                    group = self.instance.group_by_id.get(
                        session.group_id
                    )

                    room_name = room.name if room else room_id
                    instructor_name = (
                        instructor.name
                        if instructor
                        else session.instructor_id
                    )
                    group_name = (
                        group.id
                        if group
                        else session.group_id
                    )

                    text = (
                        f"{session.course_code} "
                        f"({session.session_type[:3]})\n"
                        f"{room_name} | {group_name} | {instructor_name}"
                    )

                    canvas.create_text(
                        x0 + col_w // 2,
                        (card_y0 + card_y1) // 2,
                        text=text,
                        font=("Arial", 8),
                        fill="#0f172a",
                        width=col_w - 14,
                        justify=tk.CENTER,
                    )

        canvas.configure(
            scrollregion=(
                0,
                0,
                left_w + len(days) * col_w,
                header_h + periods * row_h,
            )
        )

    # ------------------------------------------------------------------
    # Convergence Chart
    # ------------------------------------------------------------------

    def _draw_convergence_chart(self) -> None:
        """Plot convergence trajectories of GA and MA."""
        canvas = self.convergence_canvas
        canvas.delete("all")

        w = max(400, canvas.winfo_width())
        h = max(240, canvas.winfo_height())

        if not self.results_by_algo:
            canvas.create_text(
                w // 2,
                h // 2,
                text="Convergence plot appears after running GA and/or MA.",
                font=("Arial", 11),
                fill="#64748b",
            )
            return

        pad_l = 65
        pad_r = 30
        pad_t = 35
        pad_b = 45

        plot_w = max(
            100,
            w - pad_l - pad_r,
        )

        plot_h = max(
            100,
            h - pad_t - pad_b,
        )

        all_evals = [
            point["evaluations"]
            for result in self.results_by_algo.values()
            for point in result.history
        ]

        max_x = max(all_evals) if all_evals else 1

        half_h = (plot_h - 30) // 2

        colors = {
            "GA": "#2563eb",
            "MA": "#dc2626",
        }

        metrics = [
            ("hard_violations", "Hard Violations H(X)"),
            ("soft_penalty", "Soft Penalty Q(X)"),
        ]

        for sub_idx, (metric_key, title) in enumerate(metrics):
            y_top = pad_t + sub_idx * (half_h + 30)
            y_bot = y_top + half_h

            canvas.create_line(
                pad_l,
                y_top,
                pad_l,
                y_bot,
                fill="#334155",
                width=1.5,
            )

            canvas.create_line(
                pad_l,
                y_bot,
                pad_l + plot_w,
                y_bot,
                fill="#334155",
                width=1.5,
            )

            canvas.create_text(
                pad_l + 6,
                y_top - 12,
                text=title,
                anchor=tk.W,
                font=("Arial", 9, "bold"),
            )

            vals = [
                point[metric_key]
                for result in self.results_by_algo.values()
                for point in result.history
            ]

            max_y = (
                max(vals)
                if vals and max(vals) > 0
                else 1.0
            )

            canvas.create_text(
                pad_l - 6,
                y_top + 4,
                text=f"{max_y:.1f}",
                anchor=tk.E,
                font=("Arial", 8),
            )

            canvas.create_text(
                pad_l - 6,
                y_bot,
                text="0",
                anchor=tk.E,
                font=("Arial", 8),
            )

            for algo_key, result in self.results_by_algo.items():
                if len(result.history) < 2:
                    continue

                coords: List[float] = []

                for point in result.history:
                    px = (
                        pad_l
                        + (point["evaluations"] / max(1, max_x))
                        * plot_w
                    )

                    py = (
                        y_bot
                        - (point[metric_key] / max_y)
                        * half_h
                    )

                    coords.extend((px, py))

                canvas.create_line(
                    *coords,
                    fill=colors.get(algo_key, "#059669"),
                    width=2,
                )

        lx = pad_l + plot_w - 150

        for idx, (algo_key, _) in enumerate(
            self.results_by_algo.items()
        ):
            color = colors.get(
                algo_key,
                "#059669",
            )

            canvas.create_rectangle(
                lx,
                10 + idx * 16,
                lx + 12,
                20 + idx * 16,
                fill=color,
                outline=color,
            )

            canvas.create_text(
                lx + 18,
                15 + idx * 16,
                text=algo_key,
                anchor=tk.W,
                font=("Arial", 9, "bold"),
            )

        canvas.create_text(
            pad_l + plot_w // 2,
            h - 14,
            text=f"Objective Evaluations (max={max_x})",
            font=("Arial", 9),
        )

    # ------------------------------------------------------------------
    # Comparison Statistics
    # ------------------------------------------------------------------

    def _update_comparison_table(
        self,
        results: List[OptimizationResult],
    ) -> None:
        """Compute comparison statistics and update the comparison UI."""
        for item in self.compare_tree.get_children():
            self.compare_tree.delete(item)

        grouped: Dict[
            str,
            List[OptimizationResult],
        ] = {}

        for result in results:
            grouped.setdefault(
                result.algorithm,
                [],
            ).append(result)

        summary_rows: List[Dict[str, Any]] = []

        for algo_name, runs in grouped.items():
            if not runs:
                continue

            h_vals = [
                r.best_evaluation.hard_violations
                for r in runs
            ]

            q_vals = [
                r.best_evaluation.soft_penalty
                for r in runs
            ]

            t_ms = [
                r.runtime_seconds * 1000.0
                for r in runs
            ]

            mem_vals = [
                r.peak_memory_mb
                for r in runs
            ]

            succ_rate = (
                100.0
                * sum(
                    1
                    for r in runs
                    if r.best_evaluation.is_feasible
                )
                / len(runs)
            )

            row_dict = {
                "algorithm": algo_name,
                "runs": len(runs),
                "feasible_rate": round(succ_rate, 1),
                "mean_h": round(statistics.mean(h_vals), 2),
                "mean_q": round(statistics.mean(q_vals), 2),
                "median_q": round(statistics.median(q_vals), 2),
                "std_q": round(
                    statistics.stdev(q_vals)
                    if len(q_vals) > 1
                    else 0.0,
                    2,
                ),
                "best_q": round(min(q_vals), 2),
                "worst_q": round(max(q_vals), 2),
                "mean_ms": round(statistics.mean(t_ms), 2),
                "mean_mem_mb": round(
                    statistics.mean(mem_vals),
                    3,
                ),
            }

            summary_rows.append(row_dict)

            self.compare_tree.insert(
                "",
                tk.END,
                values=(
                    row_dict["algorithm"],
                    row_dict["runs"],
                    f"{row_dict['feasible_rate']:.1f}%",
                    row_dict["mean_h"],
                    row_dict["mean_q"],
                    row_dict["median_q"],
                    row_dict["std_q"],
                    row_dict["best_q"],
                    row_dict["worst_q"],
                    row_dict["mean_ms"],
                    row_dict["mean_mem_mb"],
                ),
            )

        self._latest_summary_rows = summary_rows
        self._draw_comparison_chart()

    def _draw_comparison_chart(self) -> None:
        """Render comparison bar charts for time, memory, and quality."""
        canvas = self.compare_canvas
        canvas.delete("all")

        rows = getattr(
            self,
            "_latest_summary_rows",
            [],
        )

        w = max(500, canvas.winfo_width())
        h = max(240, canvas.winfo_height())

        if not rows:
            canvas.create_text(
                w // 2,
                h // 2,
                text=(
                    "Run GA & MA (Tab 2) or Multi-Seed "
                    "Benchmark (above) to compare side by side."
                ),
                font=("Arial", 11),
                fill="#64748b",
            )
            return

        metrics = [
            ("mean_ms", "Mean Time (ms)"),
            ("mean_q", "Mean Soft Penalty Q(X)"),
            ("mean_mem_mb", "Peak Memory (MB)"),
        ]

        panel_w = w // 3

        colors = [
            "#2563eb",
            "#dc2626",
            "#059669",
        ]

        for m_idx, (key, title) in enumerate(metrics):
            x_offset = m_idx * panel_w

            pad_l = 50
            pad_r = 20
            pad_t = 40
            pad_b = 50

            plot_w = max(
                80,
                panel_w - pad_l - pad_r,
            )

            plot_h = max(
                80,
                h - pad_t - pad_b,
            )

            canvas.create_text(
                x_offset + panel_w // 2,
                18,
                text=title,
                font=("Arial", 10, "bold"),
                fill="#1e293b",
            )

            canvas.create_line(
                x_offset + pad_l,
                pad_t,
                x_offset + pad_l,
                pad_t + plot_h,
                fill="#334155",
            )

            canvas.create_line(
                x_offset + pad_l,
                pad_t + plot_h,
                x_offset + pad_l + plot_w,
                pad_t + plot_h,
                fill="#334155",
            )

            max_val = max(
                row[key]
                for row in rows
            )

            max_val = max_val if max_val > 0 else 1.0

            bar_slot = plot_w // max(1, len(rows))
            bar_w = max(
                22,
                int(bar_slot * 0.55),
            )

            for r_idx, row in enumerate(rows):
                bx0 = (
                    x_offset
                    + pad_l
                    + r_idx * bar_slot
                    + (bar_slot - bar_w) // 2
                )

                bh = (
                    row[key] / max_val
                ) * (plot_h - 15)

                by0 = pad_t + plot_h - bh
                by1 = pad_t + plot_h

                color = colors[r_idx % len(colors)]

                canvas.create_rectangle(
                    bx0,
                    by0,
                    bx0 + bar_w,
                    by1,
                    fill=color,
                    outline=color,
                )

                canvas.create_text(
                    bx0 + bar_w // 2,
                    by0 - 10,
                    text=f"{row[key]}",
                    font=("Arial", 8, "bold"),
                )

                short_name = (
                    "GA"
                    if "Genetic" in row["algorithm"]
                    else (
                        "MA"
                        if "Memetic" in row["algorithm"]
                        else row["algorithm"][:6]
                    )
                )

                canvas.create_text(
                    bx0 + bar_w // 2,
                    by1 + 14,
                    text=short_name,
                    font=("Arial", 9),
                )

    # ------------------------------------------------------------------
    # Export Helpers
    # ------------------------------------------------------------------

    def _ensure_active_schedule(self) -> bool:
        """Verify an active schedule exists before exporting."""
        if (
            self.active_chromosome is None
            or self.active_evaluation is None
        ):
            messagebox.showwarning(
                "No Timetable",
                "Run GA or MA first before exporting.",
            )
            return False

        return True

    def _export_csv_clicked(self) -> None:
        """Export active timetable to CSV."""
        if not self._ensure_active_schedule():
            return

        path = filedialog.asksaveasfilename(
            title="Export Timetable CSV",
            defaultextension=".csv",
            initialdir=str(self.results_dir),
            initialfile=f"{self.instance.name}_timetable.csv",
            filetypes=[("CSV files", "*.csv")],
        )

        if not path:
            return

        try:
            export_timetable_csv(
                self.instance,
                self.active_chromosome,
                self.active_evaluation,
                path,
            )

            self.status_var.set(
                f"Exported timetable CSV to {path}."
            )

        except Exception as exc:
            messagebox.showerror(
                "CSV Export Failed",
                str(exc),
            )

    def _export_json_clicked(self) -> None:
        """Export active timetable to JSON."""
        if not self._ensure_active_schedule():
            return

        path = filedialog.asksaveasfilename(
            title="Export Timetable JSON",
            defaultextension=".json",
            initialdir=str(self.results_dir),
            initialfile=f"{self.instance.name}_timetable.json",
            filetypes=[("JSON files", "*.json")],
        )

        if not path:
            return

        try:
            export_timetable_json(
                self.instance,
                self.active_chromosome,
                self.active_evaluation,
                self.active_algo_key or "Solver",
                path,
            )

            self.status_var.set(
                f"Exported timetable JSON to {path}."
            )

        except Exception as exc:
            messagebox.showerror(
                "JSON Export Failed",
                str(exc),
            )

    def _export_html_clicked(self) -> None:
        """Export active timetable as color-coded HTML."""
        if not self._ensure_active_schedule():
            return

        path = filedialog.asksaveasfilename(
            title="Export Color-Coded HTML Timetable",
            defaultextension=".html",
            initialdir=str(self.results_dir),
            initialfile=f"{self.instance.name}_timetable.html",
            filetypes=[("HTML files", "*.html")],
        )

        if not path:
            return

        try:
            export_timetable_html(
                self.instance,
                self.active_chromosome,
                self.active_evaluation,
                self.active_algo_key or "Solver",
                path,
            )

            self.status_var.set(
                f"Exported HTML timetable to {path}."
            )

        except Exception as exc:
            messagebox.showerror(
                "HTML Export Failed",
                str(exc),
            )

    def _export_comparison_clicked(self) -> None:
        """Export comparison results to CSV."""
        rows_to_export = (
            self.benchmark_runs
            or list(self.results_by_algo.values())
        )

        if not rows_to_export:
            messagebox.showwarning(
                "No Results",
                "Run GA/MA or a benchmark first.",
            )
            return

        path = filedialog.asksaveasfilename(
            title="Export Comparison CSV",
            defaultextension=".csv",
            initialdir=str(self.results_dir),
            initialfile=f"{self.instance.name}_comparison.csv",
            filetypes=[("CSV files", "*.csv")],
        )

        if not path:
            return

        try:
            export_comparison_csv(
                rows_to_export,
                path,
            )

            self.status_var.set(
                f"Exported comparison metrics CSV to {path}."
            )

        except Exception as exc:
            messagebox.showerror(
                "Comparison Export Failed",
                str(exc),
            )

    # ------------------------------------------------------------------
    # SQLite Run History
    # ------------------------------------------------------------------

    def _refresh_run_history(self) -> None:
        """Reload SQLite run_results into the history table."""
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        for row in self.db.list_run_results():
            self.history_tree.insert(
                "",
                tk.END,
                values=(
                    row["id"],
                    row["created_at"],
                    row["instance_name"],
                    row["algorithm"],
                    row["hard_violations"],
                    row["soft_penalty"],
                    row["evaluations_used"],
                    row["runtime_seconds"],
                    row["peak_memory_mb"],
                ),
            )


# ----------------------------------------------------------------------
# Application Entry Point
# ----------------------------------------------------------------------

def launch_gui(project_root: Path) -> None:
    """Create the Tk root window and start the application."""
    root = tk.Tk()

    TimetableApp(
        root,
        project_root=project_root,
    )

    root.mainloop()

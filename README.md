# G39 P12 — Automated Faculty Timetable Scheduling System (GA vs. MA)

**Module:** 26CSCI05I Logic and Artificial Intelligence — Fall 2026  
**Institution:** The British University in Egypt (School of Informatics and Computer Science)  
**Group & Idea:** Group Project 39 (G39) — Project Idea 12 (Faculty Timetabling)  
**Teaching Assistant:** Omar Khaled  
**Team Members:**
- Omar Hashem (253790) — Team Leader; Integration (`src/main.py`), Statistical Analysis (`src/statistical_analysis.py`), Summary Rebuild (`src/rebuild_summary.py`)
- Mohammed Magdy (259231) — Domain Models & SQLite (`src/models.py`), Domain Filtering, Lexicographic Evaluator, Clash Interception & MRV Auto-Repair (`src/evaluator.py`)
- Mohammed Amr (256823) — Genetic Algorithm (`src/ga.py`) & Memetic Algorithm with Local Search (`src/ma.py`)
- Karieem Moataz (253447) — Dataset Generators (`src/dataset_generator.py`) & Benchmark Runner (`src/experiments.py`)
- Sama Zakaria (252739) — 5-Tab Tkinter GUI (`src/gui.py`), CSV/JSON/HTML Exporters (`src/exporter.py`), `UserManual.pdf`, QA Tests (`tests/test_timetabling.py`)

---

## Overview

This project implements and compares a standard **Genetic Algorithm (GA)** and a hybrid **Memetic Algorithm (MA)** for the University Faculty Course Timetabling Problem (UCTP) under identical session-based chromosome encoding, pre-filtered domains ($D_s$), lexicographic fitness evaluation $F(X) = (H(X), Q(X))$, paired random seeds, and strict evaluation budget accounting ($E_{\max} = E_{\mathrm{GA}} + E_{\mathrm{LS}}$).

All core scheduling, optimization, SQLite persistence, GUI visualization, clash interception, MRV minimal-disruption auto-repair, and export features run using only the **Python 3.10+ standard library** (`tkinter`, `sqlite3`, `tracemalloc`, `statistics`, `json`, `csv`, `threading`, `unittest`). The statistical testing script (`src/statistical_analysis.py`) additionally uses `scipy` (paired Wilcoxon signed-rank tests with Holm-Bonferroni correction).

---

## Project Structure

```
G39_P12_Implementation/
├── src/
│   ├── __init__.py               # Package initializer
│   ├── main.py                   # Entry point (GUI, dataset generation, CLI benchmarks)
│   ├── models.py                 # Domain dataclasses, validation, and SQLite DatabaseManager
│   ├── evaluator.py              # Domain filtering D_s, F(X)=(H,Q), clash interception & MRV repair
│   ├── ga.py                     # Genetic Algorithm (tournament k=3, 2-pt crossover, mutation)
│   ├── ma.py                     # Memetic Algorithm (GA + Shift/Swap local search & telemetry)
│   ├── dataset_generator.py      # Reproducible Socha Small/Medium/Large & BUE Faculty builders
│   ├── exporter.py               # CSV, JSON, color-coded HTML, and raw benchmark CSV exporters
│   ├── experiments.py            # Multi-scale repeated-run benchmark runner & SVG chart writer
│   ├── gui.py                    # 5-tab Tkinter GUI with worker thread & live plots
│   ├── rebuild_summary.py        # Raw CSV validation and summary/SVG chart regeneration
│   └── statistical_analysis.py   # Paired Wilcoxon signed-rank & Holm-Bonferroni pipeline
├── data/
│   ├── socha_small.json          # 100 sessions, 45 slots, 5 rooms
│   ├── bue_faculty.json          # 120 sessions, 30 slots, 15 rooms
│   ├── socha_medium.json         # 400 sessions, 45 slots, 10 rooms
│   ├── socha_large.json          # 400 sessions, 45 slots, 10 rooms (tighter constraints)
│   └── timetabling.db            # SQLite persistence database
├── tests/
│   └── test_timetabling.py       # 35 automated unit tests
├── results/                      # Benchmark raw/summary CSVs, rebuilt stats, HTML/SVG exports, supplementary sweeps
├── requirements.txt              # Python dependency specification (scipy>=1.11.0 for stats)
├── README.md                     # Installation, architecture, and execution guide
├── UserManual.pdf                # Full step-by-step GUI & CLI user guide
└── Run_Timetable_System.bat      # Windows double-click GUI launcher
```

---

## Installation & Clean-Install Setup

1. **Prerequisites:** Install **Python 3.10+** (verified on Python 3.12.10; include Tcl/Tk support, enabled by default on standard Windows/macOS installers).
2. **Create and activate a virtual environment** *(recommended)*:
   ```powershell
   python -m venv .venv
   # Windows PowerShell / CMD:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependencies from `requirements.txt`** *(needed for `src/statistical_analysis.py`; core GUI & solvers need no external packages)*:
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application & Experiments

All commands below must be executed from the `G39_P12_Implementation/` root directory.

- **Launch the GUI (Desktop App):**
  ```bash
  python -m src.main
  ```
  *(On Windows, you may also double-click `Run_Timetable_System.bat`.)*

- **Generate / Refresh All Four Benchmark JSON Datasets in `data/`:**
  ```bash
  python -m src.main --generate-data
  ```

- **Run the Controlled Multi-Scale Benchmark Suite (10 Paired Seeds x 4 Scales = 80 Runs at `E_max = 2000`):**
  ```bash
  python -m src.main --experiments --runs 10 --evals 2000
  ```

- **Re-Validate Raw CSVs and Rebuild Summary Statistics & Charts:**
  ```bash
  python -m src.rebuild_summary
  ```

- **Run Paired Wilcoxon Signed-Rank Tests with Holm Correction:**
  ```bash
  python -m src.statistical_analysis
  ```

- **Execute the Automated Unit Test Suite (35 Tests):**
  ```bash
  python -m unittest discover -s tests -v
  ```

---

## Git History & Individual Contributions

- **Preserved Git Repository:** The `.git/` directory is preserved inside the implementation archive (`G39_P12_Implementation.zip`) on branch `main`.
- **[Hosted Repository (Optional):](https://github.com/Etsh-eng/G39_P12_Implementation-)** If hosted online, add the repository link here and ensure Teaching Assistant **Omar Khaled** has at least Read/Reporter access.
- **Individual Module Ownership:**
  - **Omar Hashem (253790):** Integration (`src/main.py`), Statistical Analysis (`src/statistical_analysis.py`), Summary Rebuild (`src/rebuild_summary.py`)
  - **Mohammed Magdy (259231):** Domain Models & SQLite (`src/models.py`), Domain Filtering, Evaluator, Clash Interception & MRV Auto-Repair (`src/evaluator.py`)
  - **Mohammed Amr (256823):** Genetic Algorithm (`src/ga.py`) & Memetic Algorithm (`src/ma.py`)
  - **Karieem Moataz (253447):** Dataset Generators (`src/dataset_generator.py`) & Benchmark Runner (`src/experiments.py`)
  - **Sama Zakaria (252739):** 5-Tab Tkinter GUI (`src/gui.py`), Exporters (`src/exporter.py`), `UserManual.pdf`, Unit Tests (`tests/test_timetabling.py`)

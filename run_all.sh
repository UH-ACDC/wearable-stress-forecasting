#!/usr/bin/env bash
# Reproduces every number, table and figure in the paper, in the order of the paper.
# Section, table and figure numbers follow the submitted manuscript (IEEE JBHI).
# Total run time: roughly 30-45 minutes on a laptop CPU.
set -euo pipefail
cd "$(dirname "$0")/src"
run() { echo; echo "##### $* #####"; python3 -W ignore "$@"; }

run cohort.py              # Section III, Table I: windows, cohort, onset counts
run model_performance.py   # Tables III-IV, Sections V-A, V-B
run stress_dynamics.py     # Fig. 3c, Sections V-C, V-D, V-F
run alerts.py              # Table V, Section V-E
run robustness.py          # Section VI
run who_vs_when.py         # Section VII-B
run figures.py             # Figs. 1, 3, 4 (outputs/figures_bold/)
echo; echo "All outputs are in outputs/."

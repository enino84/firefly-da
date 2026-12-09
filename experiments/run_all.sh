#!/usr/bin/env bash
# Runs every experiment. QUICK=1 bash experiments/run_all.sh is the short version.
set -e
cd "$(dirname "$0")"
python exp00_tuning.py
python exp01_oneshot.py
python exp02_cycling.py

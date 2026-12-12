#!/bin/bash
# exp.sh <name> [build_submission args...]  -> builds a test submission in tests/<name>, runs 3 laps, prints the score
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"
REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
BPY="/path/to/newer-python/python.exe"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"
name=$1; shift
cd "/c/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis" || exit 1
mkdir -p "tests/$name"
"$BPY" -I build_submission.py "$REPO/submission.py" "$SPW/tests/$name" "$@" > "tests/$name/build.log" 2>&1 || { echo "[$name] BUILD FAILED"; cat "tests/$name/build.log"; exit 1; }
"$RPY" telemetry_run.py "$REPO" "$SPW/tests/$name/run" 3 "$SPW/tests/$name" > "tests/$name/run.log" 2>&1
if grep -q "^ELAPSED" "tests/$name/run.log"; then
  echo "[$name] $("$BPY" -I score.py "$SPW/tests/$name/submission.py" "$SPW/tests/$name/run_telemetry.npz")"
  grep -E "MAJOR COLLISION" "tests/$name/run.log" | head -3
else
  echo "[$name] RUN FAILED"; tail -5 "tests/$name/run.log"
fi

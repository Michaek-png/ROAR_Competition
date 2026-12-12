#!/bin/bash
# exp2.sh <name> [build_submission args...] -> build tests/<name>, run 3 laps with per-tick command verification, stop at the first collision
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"
REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
BPY="/path/to/newer-python/python.exe"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"
name=$1; shift
cd "/c/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis" || exit 1
mkdir -p "tests/$name"
"$BPY" -I build_submission.py "$REPO/submission.py" "$SPW/tests/$name" "$@" > "tests/$name/build.log" 2>&1 || { echo "[$name] BUILD FAILED"; tail -3 "tests/$name/build.log"; exit 1; }
STOP_ON_CRASH=1 "$RPY" perturb_run.py "$REPO" "$SPW/tests/$name/run" 3 "$SPW/tests/$name" > "tests/$name/run.log" 2>&1
echo "[$name] $(grep -E "^ELAPSED|MAJOR COLLISION|LATE_MSGS|Traceback|Error" "tests/$name/run.log" | sed 's/: \[.*//' | cut -c1-120 | tr '\n' ' ')"

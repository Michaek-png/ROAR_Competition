#!/bin/bash
# sweep.sh <param> v1 v2 ... -> builds tests/sw_<param>_<v> with --set param=v, runs 3 laps (stop at first crash), prints sector table
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"
REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
BPY="/path/to/newer-python/python.exe"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"
param=$1; shift
cd "/c/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis" || exit 1
args=("base=tests/base/run_telemetry.npz")
for v in "$@"; do
  name="sw_${param}_${v}"; mkdir -p "tests/$name"
  "$BPY" -I build_submission.py "$REPO/submission.py" "$SPW/tests/$name" --set "$param=$v" > "tests/$name/build.log" 2>&1 || { echo "[$name] BUILD FAILED"; cat "tests/$name/build.log"; continue; }
  STOP_ON_CRASH=1 "$RPY" perturb_run.py "$REPO" "$SPW/tests/$name/run" 3 "$SPW/tests/$name" > "tests/$name/run.log" 2>&1
  echo "[$name] $(grep -E '^ELAPSED|MAJOR' "tests/$name/run.log" | tr '\n' ' ' | cut -c1-160)"
  args+=("${v}=tests/$name/run_telemetry.npz")
done
"$BPY" -I sectors.py base.npz "${args[@]}"

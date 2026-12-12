#!/bin/bash
# ens.sh <name> [cut specs "tick:val" ...] -> perturbed 3-lap runs of tests/<name>/submission.py (one-tick throttle cut), stop at first crash
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"
REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
BPY="/path/to/newer-python/python.exe"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"
name=$1; shift
cd "/c/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis" || exit 1
specs=("$@"); [ ${#specs[@]} -eq 0 ] && specs=("100:0.0" "200:0.5" "300:0.5" "400:0.8" "250:0.0" "150:0.7")
args=()
for sp in "${specs[@]}"; do
  tk=${sp%%:*}; val=${sp##*:}; tag="p${tk}_${val}"
  CUT_TICK=$tk CUT_VAL=$val STOP_ON_CRASH=1 "$RPY" perturb_run.py "$REPO" "$SPW/tests/$name/$tag" 3 "$SPW/tests/$name" > "tests/$name/$tag.log" 2>&1
  echo "[$name $tag] $(grep -E '^ELAPSED|MAJOR' "tests/$name/$tag.log" | tr '\n' ' ' | cut -c1-200)"
  args+=("$tag=tests/$name/${tag}_telemetry.npz")
done
"$BPY" -I sectors.py base.npz "${args[@]}"

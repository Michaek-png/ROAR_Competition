#!/bin/bash
# inj.sh <name> <tag> <HOLD_SPEC> : run tests/<name>/submission.py with the given one-tick-late injections; print result + per-corner margin of that run
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"; REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"; BPY="/path/to/newer-python/python.exe"
name=$1; tag=$2; spec=$3
HOLD_SPEC="$spec" STOP_ON_CRASH=1 "$RPY" perturb_run.py "$REPO" "$SPW/tests/$name/inj_$tag" 3 "$SPW/tests/$name" > "tests/$name/inj_$tag.log" 2>&1
echo "[$name inj $tag] $(grep -E "^HOLD fired" tests/$name/inj_$tag.log | sed 's/HOLD fired //' | tr '\n' ';') => $(grep -E "^ELAPSED|MAJOR" tests/$name/inj_$tag.log | cut -c1-95 | tr '\n' ' ')"

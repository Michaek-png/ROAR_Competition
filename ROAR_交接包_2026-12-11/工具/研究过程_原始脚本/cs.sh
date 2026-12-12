#!/bin/bash
# cs.sh <name> a1 a2 a3 a4 a5 a6 [extra build args] -> per-sector ay limits via corner_scales (test copy), 3 laps, stop at first crash
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"
REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
BPY="/path/to/newer-python/python.exe"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"
name=$1; a1=$2; a2=$3; a3=$4; a4=$5; a5=$6; a6=$7; shift 7
cd "/c/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis" || exit 1
m() { "$BPY" -I -c "print(round($1/30.0, 5))"; }
cs="[(400,640,$(m $a1)),(640,820,$(m $a2)),(820,1290,$(m $a3)),(1290,1850,$(m $a4)),(1850,2620,$(m $a5)),(2620,2798,$(m $a6)),(0,400,$(m $a6))]"
mkdir -p "tests/$name"
"$BPY" -I build_submission.py "$REPO/submission.py" "$SPW/tests/$name" --set "corner_scales=$cs" "$@" > "tests/$name/build.log" 2>&1 || { echo "[$name] BUILD FAILED"; cat "tests/$name/build.log"; exit 1; }
STOP_ON_CRASH=1 "$RPY" perturb_run.py "$REPO" "$SPW/tests/$name/run" 3 "$SPW/tests/$name" > "tests/$name/run.log" 2>&1
echo "[$name: $a1 $a2 $a3 $a4 $a5 $a6 $*] $(grep -E '^ELAPSED|MAJOR' "tests/$name/run.log" | tr '\n' ' ' | cut -c1-150)"

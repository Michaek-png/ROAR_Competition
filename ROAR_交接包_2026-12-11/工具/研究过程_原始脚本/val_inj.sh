#!/bin/bash
# val_inj.sh <name> : nominal x2 + full one-tick-late injection matrix on tests/<name>/submission.py
SPW="C:/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis"; REPO="C:/Users/wzh07/Desktop/VEX/ROAR/ROAR_Competition/competition_code"
RPY="/c/Users/wzh07/miniconda3/envs/roar_py/python.exe"
cd "/c/Users/wzh07/AppData/Local/Temp/claude/s/021673245492/scratchpad/roar_analysis" || exit 1
n=$1
ALL() { k=$1; for l in 1 2 3; do for c in C1 C2 C3 C4 C5 C6; do echo -n "$l:$c:$k,"; done; done | sed 's/,$//'; }
HB() { k=$1; echo "1:C1:$k,2:C1:$k,3:C1:$k,1:C4:$k,2:C4:$k,3:C4:$k"; }
one() { tag=$1; spec=$2; ct=$3; cv=$4
  HOLD_SPEC="$spec" CUT_TICK=$ct CUT_VAL=$cv STOP_ON_CRASH=1 "$RPY" perturb_run.py "$REPO" "$SPW/tests/$n/$tag" 3 "$SPW/tests/$n" > "tests/$n/$tag.log" 2>&1
  echo "[$n $tag] fired $(grep -c '^HOLD fired' tests/$n/$tag.log) | $(grep -E '^ELAPSED|MAJOR' tests/$n/$tag.log | cut -c1-60 | tr '\n' ' ') | $(grep -o 'LATE_MSGS n=[0-9]*' tests/$n/$tag.log | head -1)"; }
one run1 "" -1 1.0; one run2 "" -1 1.0
one inj_ON1 "$(ALL onset)" -1 1.0; one inj_ON2 "$(ALL onset)" 150 0.0; one inj_ON3 "$(ALL onset)" 200 0.5; one inj_ON4 "$(ALL onset)" 300 0.5
one inj_TR1 "$(ALL thron)" -1 1.0; one inj_TR2 "$(ALL thron)" 150 0.0; one inj_TR3 "$(ALL thron)" 200 0.5; one inj_TR4 "$(ALL thron)" 300 0.5
one inj_HF1 "$(HB hboff)" -1 1.0; one inj_HF2 "$(HB hboff)" 150 0.0
one inj_HN1 "$(HB hbon)" -1 1.0; one inj_HN2 "$(HB hbon)" 150 0.0

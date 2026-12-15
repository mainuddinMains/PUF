#!/bin/bash
# benchmark.sh — CPU 1 thread → CPU all threads → GPU, one after another.
# Each: 1 warm-up (not counted) + 3 timed runs.
# Times + summary → benchmark_log.txt   |   program output → run_output.txt
#
# Run:   nohup bash benchmark.sh &
# Watch: tail -f benchmark_log.txt

cd "$(dirname "$0")" || exit 1           # run from the project folder, wherever it is
[ -f .venv/bin/activate ] && source .venv/bin/activate   # use .venv if there is one
LOG=benchmark_log.txt
: > "$LOG"                     # start with an empty log
: > run_output.txt

echo "Started: $(date)" | tee -a "$LOG"

run() {                        # $1 = name, rest = command
  name=$1; shift
  echo "== $name (warm-up)" | tee -a "$LOG"
  "$@" >> run_output.txt 2>&1 || { echo "$name FAILED (see run_output.txt)" | tee -a "$LOG"; return; }
  for i in 1 2 3; do
    start=$(date +%s.%N)
    "$@" >> run_output.txt 2>&1 || { echo "$name run $i FAILED (see run_output.txt)" | tee -a "$LOG"; return; }
    end=$(date +%s.%N)
    echo "$name run $i: $(awk "BEGIN{printf \"%.1f\", $end-$start}") s" | tee -a "$LOG"
  done
}

# ---- 1) CPU, 1 thread ----
ONE='import cv2; cv2.setNumThreads(1); import run_all; run_all.main()'
run "CPU 1 thread" env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -c "$ONE"

# ---- 2) CPU, all threads (OpenCV default = all CPU threads; 20 on the machine in benchmark_log.txt) ----
run "CPU $(nproc) threads" python run_all.py

# ---- 3) GPU (only if run_all.py supports --gpu) ----
if grep -q -- "--gpu" run_all.py; then
  run "GPU" python run_all.py --gpu
else
  echo "GPU skipped: run_all.py has no --gpu option yet" | tee -a "$LOG"
fi

echo "Finished: $(date)" | tee -a "$LOG"

# ---- summary: median time and speed-up ----
python - "$LOG" <<'EOF' | tee -a "$LOG"
import sys, re, statistics as st
t = {}
for line in open(sys.argv[1]):
    m = re.match(r"(.+) run \d: ([\d.]+) s", line)
    if m: t.setdefault(m[1], []).append(float(m[2]))
base = st.median(t["CPU 1 thread"]) if "CPU 1 thread" in t else None
print("\nRun              Median     Speed-up")
for name, v in t.items():
    med = st.median(v)
    print(f"{name:<16} {med:8.1f} s" + (f"   {base/med:5.1f}x" if base else ""))
EOF

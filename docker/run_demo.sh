#!/bin/bash
# Mesh extraction + superquadric split + comparison of the three methods, for each object in $OBJECTS.
# STAGES: any of "fetch mesh split compare check summary"; SEEDS: random seeds of the comparison.
set -u
OBJECTS="${OBJECTS:-chair2_real}"
STAGES="${STAGES:-fetch mesh split compare check summary}"
SEEDS="${SEEDS:-0}"
VIEWS="${VIEWS:-8}"
COMPARE_TIMEOUT="${COMPARE_TIMEOUT:-1500}"  # raise it when GPU_LOCK makes the runs queue
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$WORK/data" "$WORK/sq_data" "$WORK/results"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has fetch; then python3 docker/fetch_data.py "$OBJECTS" || exit 1; fi
if [ "$OBJECTS" = all ]; then OBJECTS=$(ls "$WORK/data"); fi

for o in $OBJECTS; do
  if has mesh && [ ! -s "$WORK/data/$o/target_obj.csv" ]; then
    echo "[demo] mesh and SDF $o"
    # README command without --image-screenshot-nerf (those images are only for the robot's pose estimation);
    # the superquadric split of preprocess.py follows as its own CPU stage
    timeout 1500 xvfb-run -a python3 preprocess.py "./data/$o" --snapshot base.ingp --taubin-smooth 5 \
      --camera base_cam.json --no-mesh-split > "$WORK/results/$o.mesh.log" 2>&1 || echo "[demo] mesh FAILED: $o"
  fi
  if has split && [ ! -s "$WORK/sq_data/$o.p" ]; then
    echo "[demo] superquadric split $o"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout 3000 python3 docker/split.py "$o" > "$WORK/results/$o.split.log" 2>&1 || echo "[demo] split FAILED: $o"
  fi
  if has compare; then
    for s in $SEEDS; do
      echo "[demo] compare $o seed $s"
      timeout "$COMPARE_TIMEOUT" xvfb-run -a python3 docker/run_comparison.py "$o" --seed "$s" --views "$VIEWS" \
        > "$WORK/results/$o.seed$s.log" 2>&1 || echo "[demo] compare FAILED: $o seed $s"
    done
  fi
  if has check; then
    for s in $SEEDS; do python3 docker/check_grasps.py "$o" --seed "$s"; done
  fi
done
if has summary; then python3 docker/summary.py; fi

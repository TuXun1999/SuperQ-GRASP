---
venue: ICRA
year: 2025
repo: TuXun1999__SuperQ-GRASP
url: https://github.com/TuXun1999/SuperQ-GRASP
commit: 19c4681
paper: "SuperQ-GRASP: Superquadrics-Based Grasp Pose Estimation on Larger Objects for Mobile-Manipulation"
languages: Python (C++/CUDA in instant-ngp)
ros: none
upstream_docker: docker/Dockerfile.nvidia is only a base environment without the code (not built here; its base image is the build stage of ours)
replication_files: docker/Dockerfile.demo, docker/Dockerfile.demo.dockerignore, docker/run_demo.sh, docker/fetch_data.py, docker/split.py, docker/run_comparison.py, docker/check_grasps.py, docker/summary.py, docker/paper_table1.csv
base_image: ubuntu:20.04 (build stage nvidia/cuda:12.1.0-devel-ubuntu20.04)
gpu_required: "yes"
data: "downloaded: the authors' public Google Drive folder, 21 instant-NGP snapshots with camera files, 607 MB"
demo: mesh from the NeRF snapshot, superquadric split, then SuperQ-GRASP against Contact-GraspNet on mesh and on depth over 8 viewpoints (Table I)
run_command: "docker build -f docker/Dockerfile.demo -t osrr/tuxun1999__superq-grasp:demo . && mkdir -p out && docker run --init --rm --gpus all --user $(id -u):$(id -g) -v $PWD/out:/work osrr/tuxun1999__superq-grasp:demo"
result: partial
result_detail: "21 objects x 8 views x 2 seeds: averages match Table I (SuperQ mTD 1.47/1.47 vs 1.34, mNum 18.6/19.6 vs 17.5) but own criterion FAIL: SuperQ has the lowest mTD on 13 and 12 of 21 objects (paper 18 of 20), lowest mRD on 8 and 13 (paper 10)"
fixes: only the python binding of instant-ngp compiled, for Pascal, without GUI/OptiX/Vulkan; all viewpoints instead of one through an untracked copy; Contact-GraspNet without autograd and with a blockwise neighbour search to fit 6 GB; empty depth cloud and zero valid grasps no longer crash; README's import fix for Contact-GraspNet applied in the image
image_size: 8.06 GB
build_minutes: 25
work_minutes: 435
date: "2026-12-27"
---

## Summary
The complete offline part of the paper runs on the authors' own data: mesh extraction from the NeRF snapshots, Marching Primitives
split, grasp prediction, and the comparison with the two Contact-GraspNet baselines (CG+Mesh, CG+Depth). Averaged over the objects,
all three methods are close to Table I, and SuperQ-GRASP has the best average in all three metrics in both seeds. The per-object
ranking is weaker than published: the criterion written beforehand asked for the lowest mTD on 75 % of the objects and got 62 % and
57 % (paper 90 %). The verdict is therefore FAIL and the result `partial`. Table II (Spot robot) was not attempted.

## Repository
- `preprocess.py` (mesh, SDF, split), `grasp_pose_prediction/` (method and baselines), `baseline_comparison.py` (Table I, one viewpoint as shipped).
- Not used: robot code, GroundingDINO, LoFTR pose estimation. LoFTR's code is in the image only because `utils/image_process.py` imports it.
- The three submodules in `.gitmodules` have no pinned commit, and the README names `docker/build.noetic.sh`, which does not exist.
  Pinned here: instant-ngp 5595c47 (last before 2025-06-10), contact_graspnet_pytorch 2d71da4 (weights inside the repository), LoFTR df7ca80.

## Steps
1. Criterion written before the first evaluation run. Per seed: C1 SuperQ lowest mTD on >= 75 % of objects; C2 lowest mRD and C3 highest
   mNum on more objects than either baseline; C4 mean mTD within 20 % and C5 mean mNum within 30 % of the paper for each method.
2. Viewpoint distance: the paper and README give it only for chair2_real (4 NGP units, scale 2.5 = 1.6 m). We used 1.6 m x `nerf_scale` for
   every object (outer sphere 1.5 times that). The script's default of 4 units would put scale-1.5 objects 2.7-4 m away, beyond CG+Depth's 2 m range.
3. Mesh extraction worked on the Quadro P3000. The split took 7 to 161 s per object with one BLAS thread. With default threads under `--cpus=2`
   it was still running after 8 min on chair2_real and was stopped; the split is now its own CPU stage (`docker/split.py`, same functions and defaults).
4. Contact-GraspNet ran out of the 6 GB (`Tried to allocate 1.53 GiB`), also without autograd. The neighbour search now runs in blocks
   of 256 query points; each query is independent, so the result is the same by construction.
5. Full run, two objects at a time. 16 of 42 runs hit our own 25 min timeout while queueing for the shared GPU; they were repeated
   with the same seeds and a longer limit. All 42 are complete. The GPU lock was held only during inference.
6. Reporting fixes in our `summary.py` after the runs: numpy warnings between the numbers hid one run (chair4_pm, seed 0, CG+Depth with no valid
   grasp), and a set with incomplete runs could print PASS. The criterion was not changed.

## Result
Mean over objects [number of objects where the method is best]; mRD in degrees, mTD in metres:

| | Metric | SuperQ-GRASP | CG+Mesh | CG+Depth |
|---|---|---|---|---|
| Paper, 20 objects | mRD | 12.80 [10] | 18.55 [4] | 20.91 [6] |
| Seed 0, 21 objects | mRD | 15.15 [8] | 19.89 [5] | 20.39 [8] |
| Seed 1, 21 objects | mRD | 12.02 [13] | 19.67 [6] | 26.35 [2] |
| Paper | mTD | 1.34 [18] | 1.62 [2] | 1.53 [0] |
| Seed 0 | mTD | 1.47 [13] | 1.69 [2] | 1.52 [6] |
| Seed 1 | mTD | 1.47 [12] | 1.71 [3] | 1.57 [6] |
| Paper | mNum | 17.47 [11] | 14.56 [5] | 11.30 [4] |
| Seed 0 | mNum | 18.64 [9] | 17.64 [8] | 13.24 [4] |
| Seed 1 | mNum | 19.62 [12] | 15.87 [7] | 11.33 [2] |

The paper row is computed from Table I; for mNum the paper's text says 10/5/5, the table's own numbers give 11/5/4.
```
[demo] seed0: C1 mTD ranking False  C2 mRD ranking False  C3 mNum ranking True  C4 mTD within 20% True  C5 mNum within 30% True
[demo] seed1: C1 mTD ranking False  C2 mRD ranking True  C3 mNum ranking True  C4 mTD within 20% True  C5 mNum within 30% True
[demo] RESULT: FAIL
```
**Why C1 fails (analysis after the run, does not change the verdict).** Upstream averages mTD only over views where a method found a grasp.
CG+Depth finds one in 63 and 55 of 84 near views but only 39 and 45 of 84 far views (seeds 0, 1), so its average favours near views. Over the
views where all three methods have a grasp, SuperQ-GRASP has the lowest mTD on 19 of 20 and 20 of 21 objects.

**Independent check** (own code, points sampled on the mesh: finger, palm and arm plates 2 mm clear, and opposed contacts within 30 degrees).
Share of upstream-valid grasps that also pass, both seeds: SuperQ 5919/6429 (92 %), CG+Mesh 5439/5629 (97 %), CG+Depth 3878/4127 (94 %).
Upstream's validity test is thus largely confirmed; SuperQ-GRASP loses slightly more grasps than the baselines.

**Default command** (final image, chair2_real, fresh folder with download): 13.5 min under heavy load, SuperQ identical to the full run (4.00 / 1.54 / 15.50; paper 4.68 /
1.56 / 20.25). CG+Mesh changed (mRD 14.71 to 9.41, mNum 8.88 to 7.62) with the same seed: GPU inference is not deterministic.
For fewer than 20 objects the demo's PASS only means that SuperQ-GRASP found valid grasps on every object.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TuXun1999__SuperQ-GRASP.git
cd TuXun1999__SuperQ-GRASP
docker build -f docker/Dockerfile.demo -t osrr/tuxun1999__superq-grasp:demo .
mkdir -p out
docker run --init --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/out:/work" osrr/tuxun1999__superq-grasp:demo
# everything in the table above (hours): add  -e OBJECTS=all -e SEEDS="0 1"
```
Needs an NVIDIA GPU with 6 GB (driver for CUDA 12.1). Per-object logs and grasps are written to `out/results`.

## Limitations / notes
- The paper's viewpoints, seed and distances are not published; the common 1.6 m is our inference from one README example.
- The released folder has four synthetic chairs (chair4-7_pm) and the paper three; the mapping is not stated, so chairs have no per-object comparison.
- mRD averages signed Euler angles over the views before taking the absolute value, so opposite rotations cancel. It is reported as upstream computes it.
- Contact-GraspNet's inference code never calls `eval()`, so dropout and batch statistics stay in training mode. This is upstream's
  baseline as published; for its effect on 6 objects see the test below.
- 36 CG+Depth views had no depth points within 2 m. Upstream would crash there; they count as "no valid grasp".
- Contact-GraspNet and instant-ngp carry NVIDIA licences for non-commercial research use.

## Reviewer note (2026-12-27)
Both seed tables were read again from the raw logs with a separate parser: same averages and same counts of best objects.

## Test of this branch (2026-12-28)
A second computer (RTX 3090, 2 CPU cores, 24 GB of memory), upstream `main` at 19c4681.
- **Build**: complete, 8.05 GB. The binding of instant-ngp has code for Pascal and PTX; the RTX 3090 compiles the PTX when it loads the
  module, and the mesh extraction worked on all 21 objects.
- **Download**: the 607 MB of all objects came down without problems. In a second download on the same day Google Drive refused a file
  (its download limit). `fetch_data.py` now says this and where to put the files by hand; the runs below use the first download.
- **Default demo** (chair2_real, seed 0): 10 min, PASS. SuperQ-GRASP 6.30 / 1.55 / 11.88 (log above 4.00 / 1.54 / 15.50, paper 4.68 / 1.56 / 20.25).
  The mesh is extracted again on another GPU, so the split and the grasps are not identical.
- **All 21 objects, seed 0** (three objects at a time): the same criterion fails in the same way (C1 False, C2 to C5 True, RESULT: FAIL).

| | SuperQ-GRASP | CG+Mesh | CG+Depth |
|---|---|---|---|
| mRD | 14.54 [13] | 20.52 [3] | 21.38 [5] |
| mTD | 1.47 [12] | 1.70 [1] | 1.51 [8] |
| mNum | 19.09 [9] | 16.95 [7] | 13.20 [5] |
| views with a grasp, near / far (84 each) | 84 / 82 | 77 / 76 | 63 / 37 |
| lowest mTD over the views where all three have a grasp (19 objects) | 17 | 0 | 2 |
| independent check passed | 2910/3207 (91 %) | 2761/2847 (97 %) | 2115/2217 (95 %) |

`summary.py` now prints the comparison over common views too. It is information, not a criterion.
- **mRD with the absolute value taken per view** (from the stored grasps of this run): 29.94 [10], 33.15 [8], 36.72 [3]. The order of the averages is the same.
- **One other viewpoint distance** (one setting, chosen before the run): 1.38 m, that is 4 units with the scale 2.9 of the other real objects; seed 0,
  6 objects chosen beforehand (chair1_real, vacuum_cleaner1_real, cart1_pm, box1_pm, suitcase1_pm, table1_pm). SuperQ-GRASP has the lowest mTD on 6 of 6
  (5 of 6 with 1.6 m). Mean mTD of SuperQ / CG+Mesh / CG+Depth: 1.17 / 1.39 / 1.44, with 1.6 m 1.43 / 1.69 / 1.60, paper 1.30 / 1.66 / 1.51.
  CG+Depth finds a grasp in 19 of 24 far views (12 with 1.6 m). The paper's values are between the two distances; six objects are too few to say more.
- **Contact-GraspNet with `eval()`** (same 6 objects, seed 0, 1.6 m; not used in the demo). The pinned PyTorch port never sets it for inference, while the original
  TensorFlow code passes `is_training = False`. Mean mNum of CG+Mesh 18.8 to 34.9 and of CG+Depth 16.7 to 25.9 (SuperQ-GRASP 23.7). Mean mTD 1.69 to 1.67
  and 1.60 to 1.49 (SuperQ-GRASP 1.43); mean mRD 21.2 to 18.8 and 24.8 to 19.1 (SuperQ-GRASP 10.3).
- **Two crashes of `baseline_comparison.py`**, chair2_real, distance 4, scale 2.5, only the CG+Depth method, without autograd. Over 8 views (seed 0) it stops
  with an AttributeError at line 225 (empty depth cloud). With the one view of the released script it stops with a ZeroDivisionError at line 369
  for 4 of the 10 seeds 0 to 9 (4, 7, 8, 9). With the two small changes given in the pull request all these runs end normally, with the same numbers in the others.
- **Final test** from a fresh clone of this branch, with the files of the first download: 13 min, PASS, SuperQ-GRASP 6.30 / 1.55 / 11.88 again. CG+Mesh changed
  (mRD 11.23 to 18.89, mNum 10.12 to 9.25) with the same seed, as seen before.

"""Run upstream baseline_comparison.py over all viewpoints, with a fixed seed.

The tracked file is not edited. A temporary copy gets two text changes:
  1. `grasp_pose_cands[:1]` -> `grasp_pose_cands` (upstream's own NOTE for the complete review);
  2. `mean_dist = 0` -> a numpy zero, so that a method without any valid grasp gives nan, not ZeroDivisionError.
Three upstream functions are wrapped to store the grasps they return and to turn two crashes
(empty depth cloud; no usable superquadric left) into "no valid grasp", which are counted in the output.
Contact-GraspNet runs without autograd and with a blockwise neighbour search, to fit in 6 GB of GPU memory.
"""
import argparse
import contextlib
import fcntl
import gc
import json
import os
import pickle
import runpy
import sys
import tempfile
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.contextmanager
def gpu_lock():
    """Hold the file named in $GPU_LOCK (if any) during GPU inference; the other steps run on the CPU."""
    path = os.environ.get("GPU_LOCK")
    if not path:
        yield
        return
    with open(path, encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("object")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--distance-m", type=float, default=1.6,
                        help="inner radius in metres (README example: 4 / 2.5 = 1.6 m); outer = 1.5 x inner")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    sys.path.append(os.path.join(ROOT, "contact_graspnet_pytorch"))
    sys.path.append(os.path.join(ROOT, "instant-ngp", "build"))
    work = os.environ.get("WORK", "/work")

    with open(os.path.join("data", args.object, "base_cam.json"), encoding="utf-8") as f:
        scale = json.load(f)["nerf_scale"]

    import grasp_pose_prediction.grasp_contact_graspnet as cg
    import grasp_pose_prediction.grasp_sq_mp as sq
    store = {"sq_split": [], "cg_raw": [], "cg_valid": [], "events": [], "nerf_scale": scale}
    predict_sq, predict_cg, eval_cg = \
        sq.predict_grasp_pose_sq, cg.predict_grasp_pose_contact_graspnet, cg.grasp_pose_eval_gripper_cg

    def predict_sq_logged(*a, **k):
        try:
            res = predict_sq(*a, **k)
        except (IndexError, RuntimeError):
            traceback.print_exc()
            store["events"].append("sq_split exception")
            res = np.zeros((0, 4, 4))
        store["sq_split"].append(np.array(res))
        return res

    def predict_cg_logged(*a, **k):
        # upstream keeps the autograd graph of this pure inference, which needs more than 6 GB; same numbers without it
        with gpu_lock(), torch.no_grad():
            grasps, cloud = predict_cg(*a, **k)
            gc.collect()
            torch.cuda.empty_cache()
        if len(grasps) == 0:
            store["events"].append("empty depth cloud in " + k["mode"])
            grasps = np.zeros((0, 4, 4))
        return grasps, cloud

    def eval_cg_logged(mesh, grasps, *a, **k):
        store["cg_raw"].append(np.array(grasps))
        res = eval_cg(mesh, grasps, *a, **k)
        store["cg_valid"].append(np.array(res))
        return res

    # The neighbour search peaks above 6 GB. Every query point is independent, so do them in blocks of 256.
    from models import pointnet2_utils
    ball_query = pointnet2_utils.query_ball_point

    def ball_query_blocks(radius, nsample, xyz, new_xyz):
        return torch.cat([ball_query(radius, nsample, xyz, q) for q in torch.split(new_xyz, 256, dim=1)], dim=1)

    pointnet2_utils.query_ball_point = ball_query_blocks
    sq.predict_grasp_pose_sq = predict_sq_logged
    cg.predict_grasp_pose_contact_graspnet = predict_cg_logged
    cg.grasp_pose_eval_gripper_cg = eval_cg_logged

    with open("baseline_comparison.py", encoding="utf-8") as f:
        text = f.read()
    for old, new in (("in grasp_pose_cands[:1]:", "in grasp_pose_cands:"),
                     ("mean_dist = 0\n", "mean_dist = np.float64(0)\n")):
        if text.count(old) != 1:
            raise SystemExit("baseline_comparison.py changed: cannot find " + old)
        text = text.replace(old, new)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        copy = os.path.join(tmp, "baseline_comparison_all_views.py")
        with open(copy, "w", encoding="utf-8") as f:
            f.write(text)
        sys.argv = [copy, "./data/" + args.object, "--distance", str(args.distance_m * scale),
                    "--nerf-scale", str(scale), "--iterations-per-method", str(args.views)]
        print("[run]", " ".join(sys.argv[1:]), "seed", args.seed)
        runpy.run_path(copy, run_name="__main__")
    print("[run] events:", store["events"])
    with open(os.path.join(work, "results", f"{args.object}.seed{args.seed}.grasps.pkl"), "wb") as f:
        pickle.dump(store, f)


if __name__ == "__main__":
    main()

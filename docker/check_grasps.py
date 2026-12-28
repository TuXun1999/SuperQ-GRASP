"""Independent check of the grasps that upstream's evaluator calls valid (own code, numpy/scipy/trimesh only).

Works on 400k points sampled on the mesh surface, in the gripper frame and in metres:
  collision: a surface point closer than 2 mm to the finger plates, the palm plate or the arm;
  contacts : in at least one 6 mm x 6 mm cell across the opening, the outermost points on both sides have
             normals within 30 degrees of the closing axis and lie at least 2 mm apart.
"""
import argparse
import os
import pickle

import numpy as np
import trimesh
from scipy.spatial import cKDTree

WIDTH, LENGTH, THICK = 0.09, 0.09, 0.089  # gripper of baseline_comparison.py, metres


def plate_points():
    x = np.linspace(-LENGTH, 0, 31)
    y = np.linspace(-THICK / 2, THICK / 2, 31)
    z = np.linspace(-WIDTH / 2, WIDTH / 2, 31)
    parts = [np.stack(np.meshgrid(x, y, [s * WIDTH / 2]), -1).reshape(-1, 3) for s in (-1, 1)]
    parts.append(np.stack(np.meshgrid([0.0], y, z), -1).reshape(-1, 3))
    parts.append(np.stack(np.meshgrid(np.linspace(0, LENGTH, 31), y, [0.0]), -1).reshape(-1, 3))
    return np.vstack(parts)


def contacts_ok(p, n):
    inside = (p[:, 0] > -LENGTH) & (p[:, 0] < 0) & (abs(p[:, 1]) < THICK / 2) & (abs(p[:, 2]) < WIDTH / 2)
    p, n = p[inside], n[inside]
    if len(p) < 2:
        return False
    cell = np.floor(p[:, 0] / 0.006).astype(int) * 1000 + np.floor(p[:, 1] / 0.006).astype(int)
    order = np.lexsort((p[:, 2], cell))
    cell, z, nz = cell[order], p[order, 2], abs(n[order, 2])
    first = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    last = np.r_[first[1:] - 1, len(cell) - 1]
    c = np.cos(np.pi / 6)
    return bool(np.any((nz[first] > c) & (nz[last] > c) & (z[last] - z[first] > 0.002)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    work = os.environ.get("WORK", "/work")
    path = os.path.join(work, "results", f"{a.object}.seed{a.seed}.grasps.pkl")
    if not os.path.isfile(path):
        print("[check] no grasps for", a.object)
        return
    with open(path, "rb") as f:
        store = pickle.load(f)
    s = store["nerf_scale"]
    mesh = trimesh.load(os.path.join(work, "data", a.object, "target_obj.obj"), force="mesh")
    np.random.seed(0)
    pts, face = trimesh.sample.sample_surface(mesh, 400000)
    pts, nrm = np.asarray(pts) / s, mesh.face_normals[face]
    tree, plates = cKDTree(pts), plate_points()
    half = len(store["cg_valid"]) // 2
    groups = {"sq_split": store["sq_split"], "cg": store["cg_valid"][:half], "cg_depth": store["cg_valid"][half:]}
    for name, views in groups.items():
        total = free = both = 0
        for g in (g for v in views for g in v):
            rot, t = g[:3, :3], g[:3, 3] / s
            near = tree.query_ball_point(t, 0.2)
            ok_c = tree.query(plates @ rot.T + t)[0].min() > 0.002
            ok_n = contacts_ok((pts[near] - t) @ rot, nrm[near] @ rot)
            total, free, both = total + 1, free + ok_c, both + (ok_c and ok_n)
        print(f"[check] {a.object} seed {a.seed} {name}: upstream-valid {total}, "
              f"collision-free {free}, also opposed contacts {both}", flush=True)


if __name__ == "__main__":
    main()

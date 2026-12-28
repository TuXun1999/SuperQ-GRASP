"""Superquadric split only (CPU): the block of preprocess.py after the mesh and SDF are written, same functions
and defaults, so that a shared GPU is needed only for `preprocess.py --no-mesh-split` and the comparison."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    os.chdir(ROOT)
    sys.path.insert(0, ROOT)
    from grasp_pose_prediction.Marching_Primitives.MPS import add_mp_parameters
    from grasp_pose_prediction.Marching_Primitives.sq_split import sq_predict_mp
    from grasp_pose_prediction.superquadrics import read_sq_mp, store_mp_parameters

    parser = argparse.ArgumentParser()
    parser.add_argument("object")
    add_mp_parameters(parser)
    args = parser.parse_args()
    sq = sq_predict_mp(os.path.join("data", args.object, "target_obj.csv"), args)
    vertices, transforms = read_sq_mp(sq, norm_scale=1.0, norm_d=0.0)
    store_mp_parameters("./grasp_pose_prediction/Marching_Primitives/sq_data/" + args.object + ".p",
                        vertices, transforms, [1.0, 0.0])
    print("[split]", args.object, len(transforms), "superquadrics")


if __name__ == "__main__":
    main()

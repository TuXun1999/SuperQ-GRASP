"""Collect the "Average Results" that upstream prints, compare them with Table I, print the verdict."""
import csv
import glob
import math
import os
import re
import sys

METHODS = ("sq_split", "cg", "cg_depth")
PAT = re.compile(r"==== Average Results: (\w+)===\n([\d.nae+-]+)\n([\d.nae+-]+)\n([\d.nae+-]+)\n(\d+)")
# a nan average (no valid grasp in any view) comes with numpy warnings between the numbers
WARN = re.compile(r"^.*Warning: .*\n  .*\n", re.M)
VIEW = re.compile(r"======Valid Results at Pose (\d+) for (\w+)\n======Num of Valid Grasp Poses====\n\d+\n"
                  r"======Relative Distance =====\n([\d.e+-]+)")
METRICS = (("mRD", 0, min), ("mTD", 1, min), ("mNum", 2, max))


def means_and_wins(rows):
    """rows: {object: {method: (mRD, mTD, mNum)}}; nan never wins."""
    out = {}
    for name, i, best in METRICS:
        bad = math.inf if best is min else -math.inf
        wins = dict.fromkeys(METHODS, 0)
        for r in rows.values():
            vals = {m: bad if math.isnan(r[m][i]) else r[m][i] for m in METHODS}
            top = best(vals.values())
            for m in METHODS:
                wins[m] += vals[m] == top and top != bad
        mean = {}
        for m in METHODS:
            v = [r[m][i] for r in rows.values() if not math.isnan(r[m][i])]
            mean[m] = sum(v) / len(v) if v else math.nan
        out[name] = (mean, wins)
    return out


def common_views(rows):
    """Not a criterion (added after the first full run). Upstream averages mTD over the views where a method found
    a grasp, so the methods are averaged over different views. Here: only views where all three have a grasp."""
    wins, n = dict.fromkeys(METHODS, 0), 0
    for r in rows.values():
        shared = set.intersection(*(set(r.get(m, {})) for m in METHODS))
        if shared:
            n += 1
            wins[min(METHODS, key=lambda m: sum(r[m][v] for v in shared))] += 1
    print(f"  lowest mTD over the views where all three methods have a grasp ({n} objects; information only): {wins}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    paper = {}
    with open(os.path.join(here, "paper_table1.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            paper.setdefault(r["object"], {})[r["method"]] = (float(r["mRD"]), float(r["mTD"]), float(r["mNum"]))
    if sys.argv[1:] == ["paper"]:
        runs = {"paper": paper}
    else:
        runs, valid, views, incomplete = {}, {}, {}, 0
        for path in sorted(glob.glob(os.path.join(os.environ.get("WORK", "/work"), "results", "*.seed*.log"))):
            obj, seed = re.fullmatch(r"(.+)\.(seed\d+)\.log", os.path.basename(path)).groups()
            with open(path, encoding="utf-8", errors="replace") as f:
                text = WARN.sub("", f.read())
            got = {m[0]: tuple(float(x) for x in m[1:]) for m in PAT.findall(text)}
            if set(got) != set(METHODS):
                print("[demo] incomplete:", os.path.basename(path), sorted(got))
                incomplete += 1
                continue
            runs.setdefault(seed, {})[obj] = {m: v[:3] for m, v in got.items()}
            for view, m, dist in VIEW.findall(text):
                views.setdefault(seed, {}).setdefault(obj, {}).setdefault(m, {})[view] = float(dist)
            valid.setdefault(seed, {})[obj] = {m: v[3] for m, v in got.items()}
        for seed, rows in runs.items():
            print(f"\n{seed}: object, method: mRD deg / mTD / mNum / views with a valid grasp   (paper)")
            for obj, r in rows.items():
                for m in METHODS:
                    p = paper.get(obj, {}).get(m)
                    print(f"  {obj:22s}{m:9s}{r[m][0]:7.2f}{r[m][1]:7.2f}{r[m][2]:7.2f}{valid[seed][obj][m]:4.0f}   {p or '-'}")
        runs["paper"] = paper
    stats = {k: means_and_wins(v) for k, v in runs.items() if v}
    for k, st in stats.items():
        print(f"\n{k} ({len(runs[k])} objects): mean over objects [objects where best]")
        for name, _, _ in METRICS:
            print(f"  {name:5s}" + "".join(f"  {m} {st[name][0][m]:.2f} [{st[name][1][m]}]" for m in METHODS))
        if k != "paper":
            common_views(views.get(k, {}))
    if sys.argv[1:] == ["paper"]:
        return 0
    if len(stats) < 2:
        print("[demo] RESULT: FAIL (no complete run)")
        return 1
    ok = incomplete == 0
    for k, st in stats.items():
        if k == "paper":
            continue
        n = len(runs[k])
        if n < 20:  # a subset cannot be compared with Table I: only check that the method works
            good = all(runs[k][o]["sq_split"][2] > 0 for o in runs[k])
            print(f"[demo] {k}: subset of {n}; SuperQ-GRASP finds valid grasps on every object: {good}")
            ok &= good
            continue
        ref = stats["paper"]
        c1 = st["mTD"][1]["sq_split"] >= 0.75 * n
        w = st["mRD"][1]
        c2 = w["sq_split"] > max(w["cg"], w["cg_depth"])
        w = st["mNum"][1]
        c3 = w["sq_split"] > max(w["cg"], w["cg_depth"])
        c4 = all(abs(st["mTD"][0][m] / ref["mTD"][0][m] - 1) <= 0.2 for m in METHODS)
        c5 = all(abs(st["mNum"][0][m] / ref["mNum"][0][m] - 1) <= 0.3 for m in METHODS)
        print(f"[demo] {k}: C1 mTD ranking {c1}  C2 mRD ranking {c2}  C3 mNum ranking {c3}  "
              f"C4 mTD within 20% {c4}  C5 mNum within 30% {c5}")
        ok &= c1 and c2 and c3 and c4 and c5
    print("[demo] RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

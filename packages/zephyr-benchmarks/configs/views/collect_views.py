"""Collect the cross-view transfer runs into one table (exploratory, not in the paper).

Reads ``views-on-<camera>/<network>-cv_<k>/seed-17/evaluation.json`` under the runs root
(the paper's bucket, or a local mirror), splits the dynamic-foraging scores by camera, and
writes one row per network, test set and fold (each fold's mean over its clips), then prints
the mean and SD over folds of each network on each test set. Folds not finished yet are
skipped and counted.

    uv run python collect_views.py [--root s3://.../zephyr-manuscript-runs] [--out views.csv]
"""

import argparse
import json
import re

import fsspec
import pandas as pd

ROOT = "s3://aind-scratch-data/vr-foraging/zephyr-manuscript-runs"
NETWORKS = ["face", "side", "front", "all-cameras"]
SCORED = ["face", "side", "front", "df"]
METRICS = ["head_inhale_f1", "inhale_f1", "correlation"]
SEED = 17


def camera(clip_id: str) -> str:
    """The camera of a clip id (``..._span1_FaceCamera``, ``..._span1_bottom_camera``)."""
    tail = re.split(r"_span\d+_", clip_id)[-1]
    return {
        "FaceCamera": "face",
        "SideCamera": "side",
        "FrontCamera": "front",
        "side_camera_right": "df-side",
        "bottom_camera": "df-bottom",
    }.get(tail, tail)


def collect(root: str, prefix: str = "views-on", networks=NETWORKS, folds=range(5)):
    fs, base = fsspec.core.url_to_fs(root)
    rows, missing = [], []
    for scored in SCORED:
        for network in networks:
            for k in folds:
                path = f"{base}/{prefix}-{scored}/{network}-cv_{k}/seed-{SEED}/evaluation.json"
                if not fs.exists(path):
                    missing.append(path)
                    continue
                result = json.loads(fs.cat_file(path))
                clips = pd.DataFrame(result["clips"])
                clips["test"] = clips["clip_id"].map(camera)
                for test, group in clips.groupby("test"):
                    rows.append(
                        {
                            "network": network,
                            "test": test,
                            "fold": f"cv_{k}",
                            "n_clips": len(group),
                            **{m: group[m].mean() for m in METRICS if m in group},
                        }
                    )
    return pd.DataFrame(rows), missing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=ROOT)
    p.add_argument("--out", default="views.csv")
    a = p.parse_args()
    table, missing = collect(a.root)
    if missing:
        print(f"{len(missing)} runs not finished yet")
    if table.empty:
        return
    table.to_csv(a.out, index=False)
    order = ["face", "side", "front", "df-side", "df-bottom"]
    for metric in METRICS:
        if metric not in table:
            continue
        grid = table.groupby(["network", "test"])[metric].agg(["mean", "std", "count"])
        text = grid.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f} ({int(r['count'])})", axis=1)
        wide = text.unstack("test").reindex(index=NETWORKS, columns=order)
        print(f"\n{metric} (mean ± SD over folds, n folds)\n{wide.to_string()}")


if __name__ == "__main__":
    main()

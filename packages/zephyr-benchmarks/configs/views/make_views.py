# /// script
# requires-python = ">=3.11"
# dependencies = ["tomli-w"]
# ///
"""Write the cross-view transfer experiments and their matrices (exploratory, not in the paper).

Each camera network of the paper (face, side, front, all-cameras; five folds each, seed 17)
is scored as it is, without training, on the held-out animals (test_a) of every camera, and
on the dynamic-foraging sessions (all three animals, both cameras). One experiment per
camera scored, since an experiment has one preprocessing recipe and the paper's caches are
the face at 360x270 and the side and front at their native 720x540: views-on-<camera>.toml
copies that camera's paper experiment fold by fold (its train and val clips only fix the
recipe and keep the leakage check), with one fold ``<network>-cv_<k>`` per network and fold,
``init_from`` the network's best.pt. Dynamic foraging (views-on-df.toml) uses the face
experiment's folds for the recipe (360x270, as the dynamic-foraging cache) and scores the
whole dynamic-foraging list. The capsule runs them with --evaluate-only.

    uv run make_views.py
"""

import copy
import tomllib
from pathlib import Path

import tomli_w

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "manuscript"
NETWORKS = ["face", "side", "front", "all-cameras"]
CAMERAS = ["face", "side", "front"]
SEED = 17
INIT = "/scratch/zephyr-train/init/{network}/{fold}/seed-{seed}/best.pt"
"""Where the capsule fetches a finished run's best.pt (train_capsule.INIT)."""
DF_ASSET = "83202e20-159b-4ef1-bb23-ad86d5dafbec"  # s3://aind-scratch-data/vr-foraging/zephyr-df-dataset
DF_CLIPS = "../../manuscript/clips/clips-df.toml"
TOP = ["seeds", "features_dir", "device", "amp", "num_workers"]


def moved(path: str) -> str:
    """A clip list path of a paper experiment (relative to manuscript/experiments/), as
    seen from views/experiments/."""
    return path if Path(path).is_absolute() or path.startswith("/") else f"../../manuscript/{path[3:]}"


def relocate(fold: dict) -> dict:
    fold = copy.deepcopy(fold)
    for source in fold["train"]:
        source["clips"] = moved(source["clips"])
    fold["val"]["clips"] = moved(fold["val"]["clips"])
    for test in fold["test"].values():
        test["clips"] = moved(test["clips"])
    return fold


def experiment(scored: str, base: str, tests) -> dict:
    """*tests*(paper fold) -> the test groups each fold scores."""
    with (PAPER / "experiments" / f"{base}.toml").open("rb") as handle:
        paper = tomllib.load(handle)
    out = {k: paper[k] for k in TOP}
    out["seeds"] = [SEED]
    out["output_dir"] = f"/results/views-on-{scored}"
    out["fold"] = []
    for network in NETWORKS:
        for fold in paper["fold"]:
            new = relocate(fold)
            new["test"] = tests(new)
            out["fold"].append(
                {
                    "name": f"{network}-{fold['name']}",
                    "init_from": INIT.format(network=network, fold=fold["name"], seed=SEED),
                    **{k: v for k, v in new.items() if k != "name"},
                }
            )
    return out


def header(lines: list[str]) -> str:
    return "".join(f"# {line}\n" for line in lines) + "\n"


def main() -> None:
    (HERE / "experiments").mkdir(exist_ok=True)
    (HERE / "matrices").mkdir(exist_ok=True)
    plans = {c: (c, lambda f: {"test_a": f["test"]["test_a"]}) for c in CAMERAS}
    plans["df"] = ("face", lambda f: {"df": {"clips": DF_CLIPS}})
    for scored, (base, tests) in plans.items():
        name = f"views-on-{scored}"
        what = (
            "the dynamic-foraging sessions (3 animals, side and bottom)"
            if scored == "df"
            else f"the {scored} camera's held-out animals (test_a)"
        )
        data = experiment(scored, base, tests)
        text = header(
            [
                f"Cross-view transfer (exploratory): each paper camera network ({', '.join(NETWORKS)}),",
                f"each fold, scored as it is on {what}.",
                f"The folds' train and val are manuscript/experiments/{base}.toml's: they only fix",
                "the preprocessing; nothing trains (train_capsule.py --evaluate-only).",
                "Written by make_views.py (never edit by hand).",
            ]
        ) + tomli_w.dumps(data)
        (HERE / "experiments" / f"{name}.toml").write_text(text, encoding="utf-8")

        matrix = {
            "experiment": f"views/experiments/{name}.toml",
            "seeds": [SEED],
        }
        args = ["--num-workers=4", "--evaluate-only"]
        if scored == "df":
            matrix["data_asset"] = [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}]
            args.append("--stage=auto")
        matrix["run"] = [{"name": name, "args": args}]
        text = header(
            [
                f"Cross-view transfer (exploratory): every paper camera network scored on {what},",
                "without training. One computation for all folds (inference only).",
                f"  uv run launch.py <this folder>/{name}.toml [--smoke] [--submit]",
                "Written by make_views.py (never edit by hand).",
            ]
        ) + tomli_w.dumps(matrix)
        (HERE / "matrices" / f"{name}.toml").write_text(text, encoding="utf-8")
        print(f"{name}: {len(data['fold'])} folds")


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = ["tomli-w"]
# ///
"""Write the view-generalization experiments and their matrices (exploratory, not in the paper).

Cross-view transfer (views-on-<camera>): each camera network of the paper (face, side,
front, all-cameras; five folds each, seed 17) is scored as it is, without training, on the
held-out animals (test_a) of every camera, and on the dynamic-foraging sessions (all three
animals, both cameras). One experiment per camera scored, since an experiment has one
preprocessing recipe and the paper's caches are the face at 360x270 and the side and front
at their native 720x540: views-on-<camera>.toml copies that camera's paper experiment fold by
fold (its train and val clips only fix the recipe and keep the leakage check), with one fold
``<network>-cv_<k>`` per network and fold, ``init_from`` the network's best.pt. Dynamic
foraging (views-on-df.toml) uses the face experiment's folds for the recipe (360x270, as the
dynamic-foraging cache) and scores the whole dynamic-foraging list. The capsule runs them
with --evaluate-only.

Augmentation sweep (aug-face, matrix augmentation.toml): the face network of cv_0 trained
as the paper's (same fold, settings and stopping) with one augmentation change per run,
scoring the face's held-out animals and sessions and the dynamic-foraging sessions; then
aug-on-side / aug-on-front score each run's best.pt on the side and front cameras' held-out
animals of cv_0 (--evaluate-only, after the sweep has finished).

Architecture wave 1 (aug-face again, matrix architecture.toml): the same face network of
cv_0 with the paper's augmentation and one network change per run (zephyr's spatial_pool and
center_input); arch-on-side / arch-on-front score them on the other cameras as above. The
sweep's aug-base is their baseline.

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
PAPER_STOPPING = {"epochs": 200, "min_epochs": 40, "patience": 12}
"""The paper's matrices' training changes (matrices/face.toml)."""

GEOMETRY = {
    "rotation": 20.0,
    "scale": 0.3,
    "shear": 10.0,
    "aspect": 0.2,
    "perspective": 0.08,
    "shift_px": 8,
}
SWEEP = {
    "aug-base": {},
    "aug-scale50": {"scale": 0.5},
    "aug-perspective15": {"perspective": 0.15},
    "aug-resample60": {"resample": 0.6},
    "aug-geometry": GEOMETRY,
    "aug-all": {
        **GEOMETRY,
        "resample": 0.5,
        "blur": 1.0,
        "illumination": 0.2,
        "brightness": 0.25,
        "contrast": 0.3,
        "noise": 4.0,
    },
}
"""Augmentation sweep: each run's changes to the paper's augmentation (aug-base: none).
The first wave, six runs; candidates for a second: rotation 30, scale 0.3, shear 15,
aspect 0.3, perspective 0.08, blur 1.5, illumination 0.3 on their own."""

ARCHITECTURE = {
    "arch-gap": {"spatial_pool": "avg"},
    "arch-avgmax": {"spatial_pool": "avgmax"},
    "arch-meansub": {"center_input": True},
    "arch-gap-meansub": {"spatial_pool": "avg", "center_input": True},
}
"""Architecture wave 1: each run's network changes (zephyr 53a8d10+), the paper's
augmentation (flip stays 0.0, as the experiment sets it); baseline the sweep's aug-base."""


def moved(path: str) -> str:
    """A clip list path of a paper experiment (relative to manuscript/experiments/), as
    seen from views/experiments/."""
    return path if path.startswith("/") else f"../../manuscript/{path[3:]}"


def relocate(fold: dict) -> dict:
    fold = copy.deepcopy(fold)
    for source in fold["train"]:
        source["clips"] = moved(source["clips"])
    fold["val"]["clips"] = moved(fold["val"]["clips"])
    for test in fold["test"].values():
        test["clips"] = moved(test["clips"])
    return fold


def paper(camera: str) -> dict:
    with (PAPER / "experiments" / f"{camera}.toml").open("rb") as handle:
        return tomllib.load(handle)


def scoring(name: str, base: str, networks: dict[str, str], folds, tests) -> dict:
    """An experiment named *name* scoring each network on *base*'s paper folds *folds*:
    *networks* maps a fold-name prefix to the run whose best.pt it scores; *tests*(paper
    fold) gives the test groups."""
    source = paper(base)
    out = {k: source[k] for k in TOP}
    out["seeds"] = [SEED]
    out["output_dir"] = f"/results/{name}"
    out["fold"] = []
    for prefix, run in networks.items():
        for fold in source["fold"]:
            if folds is not None and fold["name"] not in folds:
                continue
            new = relocate(fold)
            new["test"] = tests(new)
            out["fold"].append(
                {
                    "name": f"{prefix}-{fold['name']}",
                    "init_from": INIT.format(
                        network=run, fold=fold["name"] if run in NETWORKS else f"face-{fold['name']}", seed=SEED
                    ),
                    **{k: v for k, v in new.items() if k != "name"},
                }
            )
    return out


def header(lines: list[str]) -> str:
    return "".join(f"# {line}\n" for line in lines) + "\n"


def write(path: Path, lines: list[str], data: dict) -> None:
    lines = [*lines, "Written by make_views.py (never edit by hand)."]
    path.write_text(header(lines) + tomli_w.dumps(data), encoding="utf-8")


def test_a(fold: dict) -> dict:
    return {"test_a": fold["test"]["test_a"]}


def cross_view() -> None:
    plans = {c: (c, test_a) for c in CAMERAS}
    plans["df"] = ("face", lambda f: {"df": {"clips": DF_CLIPS}})
    for scored, (base, tests) in plans.items():
        name = f"views-on-{scored}"
        what = (
            "the dynamic-foraging sessions (3 animals, side and bottom)"
            if scored == "df"
            else f"the {scored} camera's held-out animals (test_a)"
        )
        data = scoring(name, base, {n: n for n in NETWORKS}, None, tests)
        write(
            HERE / "experiments" / f"{name}.toml",
            [
                f"Cross-view transfer (exploratory): each paper camera network ({', '.join(NETWORKS)}),",
                f"each fold, scored as it is on {what}.",
                f"The folds' train and val are manuscript/experiments/{base}.toml's: they only fix",
                "the preprocessing; nothing trains (train_capsule.py --evaluate-only).",
            ],
            data,
        )
        args = ["--num-workers=4", "--evaluate-only"]
        matrix: dict = {"experiment": f"views/experiments/{name}.toml", "seeds": [SEED]}
        if scored == "df":
            matrix["data_asset"] = [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}]
            args.append("--stage=auto")
        matrix["run"] = [{"name": name, "args": args}]
        write(
            HERE / "matrices" / f"{name}.toml",
            [
                f"Cross-view transfer (exploratory): every paper camera network scored on {what},",
                "without training. One computation for all folds (inference only).",
                f"  uv run launch.py <this folder>/{name}.toml [--smoke] [--submit]",
            ],
            matrix,
        )
        print(f"{name}: {len(data['fold'])} folds")


def sweep() -> None:
    source = paper("face")
    fold = relocate(next(f for f in source["fold"] if f["name"] == "cv_0"))
    fold["name"] = "face-cv_0"
    fold["test"] = {
        "test_a": fold["test"]["test_a"],
        "test_b": fold["test"]["test_b"],
        "df": {"clips": DF_CLIPS},
    }
    data = {k: source[k] for k in TOP}
    data["seeds"] = [SEED]
    data["output_dir"] = "/results/aug-face"
    data["fold"] = [fold]
    write(
        HERE / "experiments" / "aug-face.toml",
        [
            "Augmentation sweep (exploratory): the face network of cv_0 as the paper trains it",
            "(manuscript/experiments/face.toml's fold cv_0, renamed face-cv_0), scoring the face's",
            "held-out animals (test_a) and sessions (test_b) and the dynamic-foraging sessions",
            "(df). matrices/augmentation.toml changes its augmentation one run at a time.",
        ],
        data,
    )
    runs = [
        {
            "name": name,
            "args": ["--num-workers=4", "--stage=auto"],
            "train_params": {**PAPER_STOPPING, **({"augmentation": change} if change else {})},
        }
        for name, change in SWEEP.items()
    ]
    matrix = {
        "experiment": "views/experiments/aug-face.toml",
        "seeds": [SEED],
        "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
        "run": runs,
    }
    write(
        HERE / "matrices" / "augmentation.toml",
        [
            "Augmentation sweep (exploratory): the face network of cv_0 trained with the paper's",
            "settings and stopping, one augmentation change per run on top of the paper's",
            "augmentation (aug-base: none), one computation each. Needs zephyr with the new knobs.",
            "Then aug-on-side.toml and aug-on-front.toml score each run on the other cameras.",
            "  uv run launch.py <this folder>/augmentation.toml [--smoke] [--submit]",
        ],
        matrix,
    )
    print(f"augmentation: {len(runs)} runs")
    on_cameras("aug", "Augmentation sweep", "augmentation.toml", list(SWEEP))


def on_cameras(prefix: str, what: str, source: str, runs: list[str]) -> None:
    """<prefix>-on-side / -front: every run of matrices/*source* (face, cv_0) scored as it
    is on that camera's held-out animals of cv_0, without training."""
    for camera in ("side", "front"):
        name = f"{prefix}-on-{camera}"
        data = scoring(name, camera, {r: r for r in runs}, ["cv_0"], test_a)
        write(
            HERE / "experiments" / f"{name}.toml",
            [
                f"{what} (exploratory): each run of matrices/{source} (face,",
                f"cv_0) scored as it is on the {camera} camera's held-out animals of cv_0 (test_a).",
                f"The folds' train and val are manuscript/experiments/{camera}.toml's cv_0: they only",
                "fix the preprocessing; nothing trains (train_capsule.py --evaluate-only).",
            ],
            data,
        )
        write(
            HERE / "matrices" / f"{name}.toml",
            [
                f"{what} (exploratory): every run of {source} scored on the {camera}",
                "camera's held-out animals of cv_0, without training; after those runs have finished.",
                f"  uv run launch.py <this folder>/{name}.toml [--smoke] [--submit]",
            ],
            {
                "experiment": f"views/experiments/{name}.toml",
                "seeds": [SEED],
                "run": [{"name": name, "args": ["--num-workers=4", "--evaluate-only"]}],
            },
        )
        print(f"{name}: {len(data['fold'])} folds")


def architecture() -> None:
    runs = [
        {
            "name": name,
            "args": ["--num-workers=4", "--stage=auto"],
            "train_params": {**PAPER_STOPPING, **change},
        }
        for name, change in ARCHITECTURE.items()
    ]
    write(
        HERE / "matrices" / "architecture.toml",
        [
            "Architecture wave 1 (exploratory): the face network of cv_0 trained as the sweep's",
            "aug-base (paper's settings, augmentation and stopping) with one network change per",
            "run, one computation each. Needs zephyr with spatial_pool / center_input (53a8d10).",
            "Then arch-on-side.toml and arch-on-front.toml score each run on the other cameras.",
            "  uv run launch.py <this folder>/architecture.toml [--smoke] [--submit]",
        ],
        {
            "experiment": "views/experiments/aug-face.toml",
            "seeds": [SEED],
            "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
            "run": runs,
        },
    )
    print(f"architecture: {len(runs)} runs")
    on_cameras("arch", "Architecture wave 1", "architecture.toml", list(ARCHITECTURE))


def main() -> None:
    (HERE / "experiments").mkdir(exist_ok=True)
    (HERE / "matrices").mkdir(exist_ok=True)
    cross_view()
    sweep()
    architecture()


if __name__ == "__main__":
    main()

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

Architecture wave 2 (matrix bottleneck.toml): the per-frame embedding narrowed to 16
(zephyr's embed), alone and with perspective 0.15.

Replication (matrices rep-seed23 and rep-cv_1): aug-base and aug-perspective15 again on a
second seed of cv_0 and on cv_1, scored on side and front as the sweep is.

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

BOTTLENECK = {
    "arch-embed16": {"embed": 16},
    "arch-embed16-perspective15": {"embed": 16, "augmentation": {"perspective": 0.15}},
}
"""Architecture wave 2: the per-frame embedding narrowed from 128 to 16 before the TCN
(zephyr f31df18+), alone and with the sweep's perspective warp; baselines aug-base and
aug-perspective15."""

ARCH3 = {
    "arch-embnorm": {"embed_norm": True},
    "arch-embnorm-perspective15": {
        "embed_norm": True,
        "augmentation": {"perspective": 0.15},
    },
    "arch-diff": {"input_diff": True},
    "arch-diff-perspective15": {"input_diff": True, "augmentation": {"perspective": 0.15}},
    "arch-orbit": {"orbit_pool": True, "widths": [16, 32, 48, 64]},
}
"""Architecture wave 3 (zephyr c1bed5b+): the embedding standardized over the window
before the TCN, frame differences as input (each alone and with the sweep's perspective
warp), and the embedding averaged over the crop's 8 rotations and mirrorings (half-width
encoder, as it runs 8 times); baselines aug-base and aug-perspective15."""

REPLICATE = ["aug-base", "aug-perspective15"]
REPLICAS = {"rep-seed23": ("cv_0", 23), "rep-cv_1": ("cv_1", 17)}
"""aug-perspective15's front gain checked with its baseline on a second seed of cv_0 and on
fold cv_1. The seed-23 runs keep the sweep's names (they land in its folders, seed-23/);
the cv_1 runs are named <run>-cv_1, since a run name holds one experiment TOML."""

SWEEP2 = {
    "aug-perspective25": {"perspective": 0.25},
    "aug-perspective30": {"perspective": 0.3},
    "aug-perspective15-resample60": {"perspective": 0.15, "resample": 0.6},
}
"""Augmentation sweep, second wave: the perspective warp pushed further, and with the
first wave's other gain (resample 0.6). Same experiment and stopping as the first."""

CAMERA_FILES = {"face": "FaceCamera", "side": "SideCamera", "front": "FrontCamera"}
HELD_OUT = {"two-face-front": ("face", "front"), "two-face-side": ("face", "side")}
"""Two-camera training: the paper's all-cameras network of cv_0 trained on the labels of two
cameras only (the paper's all-cameras clip list, filtered), scored on every camera's held-out
animals, so the third is a camera it never saw, and on the dynamic-foraging sessions."""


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


def scoring(
    name: str, base: str, networks: dict[str, str], folds, tests, seed: int = SEED
) -> dict:
    """An experiment named *name* scoring each network on *base*'s paper folds *folds*:
    *networks* maps a fold-name prefix to the run whose best.pt it scores; *tests*(paper
    fold) gives the test groups."""
    source = paper(base)
    out = {k: source[k] for k in TOP}
    out["seeds"] = [seed]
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
                        network=run,
                        fold=fold["name"]
                        if run in NETWORKS
                        else f"face-{fold['name']}",
                        seed=seed,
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


def face_experiment(fold_name: str, seed: int = SEED) -> dict:
    """The face network of paper fold *fold_name* as the paper trains it (renamed
    face-<fold>), scored on test_a, test_b and the dynamic-foraging sessions."""
    source = paper("face")
    fold = relocate(next(f for f in source["fold"] if f["name"] == fold_name))
    fold["name"] = f"face-{fold_name}"
    fold["test"] = {
        "test_a": fold["test"]["test_a"],
        "test_b": fold["test"]["test_b"],
        "df": {"clips": DF_CLIPS},
    }
    data = {k: source[k] for k in TOP}
    data["seeds"] = [seed]
    data["output_dir"] = "/results/aug-face"
    data["fold"] = [fold]
    return data


def sweep() -> None:
    data = face_experiment("cv_0")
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
            "train_params": {
                **PAPER_STOPPING,
                **({"augmentation": change} if change else {}),
            },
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


def on_cameras(
    prefix: str,
    what: str,
    source: str,
    runs: list[str],
    fold: str = "cv_0",
    seed: int = SEED,
) -> None:
    """<prefix>-on-side / -front: every run of matrices/*source* (face, *fold*, *seed*)
    scored as it is on that camera's held-out animals of *fold*, without training. The
    matrix's run is named after the file, which is where its results land."""
    for camera in ("side", "front"):
        name = f"{prefix}-on-{camera}"
        data = scoring(name, camera, {r: r for r in runs}, [fold], test_a, seed)
        write(
            HERE / "experiments" / f"{name}.toml",
            [
                f"{what} (exploratory): each run of matrices/{source} (face,",
                f"{fold}) scored as it is on the {camera} camera's held-out animals of {fold} (test_a).",
                f"The folds' train and val are manuscript/experiments/{camera}.toml's {fold}: they only",
                "fix the preprocessing; nothing trains (train_capsule.py --evaluate-only).",
            ],
            data,
        )
        write(
            HERE / "matrices" / f"{name}.toml",
            [
                f"{what} (exploratory): every run of {source} scored on the {camera}",
                f"camera's held-out animals of {fold}, without training; after those runs have finished.",
                f"  uv run launch.py <this folder>/{name}.toml [--smoke] [--submit]",
            ],
            {
                "experiment": f"views/experiments/{name}.toml",
                "seeds": [seed],
                "run": [
                    {
                        "name": name,
                        "args": ["--num-workers=4", "--evaluate-only"],
                    }
                ],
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


def bottleneck() -> None:
    runs = [
        {
            "name": name,
            "args": ["--num-workers=4", "--stage=auto"],
            "train_params": {**PAPER_STOPPING, **change},
        }
        for name, change in BOTTLENECK.items()
    ]
    write(
        HERE / "matrices" / "bottleneck.toml",
        [
            "Architecture wave 2 (exploratory): the face network of cv_0 as the sweep's aug-base",
            "with the per-frame embedding narrowed to 16 before the TCN (embed = 16), alone and",
            "with perspective 0.15; one computation each. Needs zephyr with embed (f31df18).",
            "Then bottleneck-on-side.toml and bottleneck-on-front.toml score them on the other",
            "cameras.",
            "  uv run launch.py <this folder>/bottleneck.toml [--smoke] [--submit]",
        ],
        {
            "experiment": "views/experiments/aug-face.toml",
            "seeds": [SEED],
            "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
            "run": runs,
        },
    )
    print(f"bottleneck: {len(runs)} runs")
    on_cameras("bottleneck", "Architecture wave 2", "bottleneck.toml", list(BOTTLENECK))


def arch3() -> None:
    runs = [
        {
            "name": name,
            "args": ["--num-workers=4", "--stage=auto"],
            "train_params": {**PAPER_STOPPING, **change},
        }
        for name, change in ARCH3.items()
    ]
    write(
        HERE / "matrices" / "architecture-3.toml",
        [
            "Architecture wave 3 (exploratory): the face network of cv_0 as the sweep's aug-base",
            "with embed_norm, input_diff (each alone and with perspective 0.15) or orbit_pool;",
            "one computation each. Needs zephyr c1bed5b. Then arch3-on-side.toml and",
            "arch3-on-front.toml score them on the other cameras.",
            "  uv run launch.py <this folder>/architecture-3.toml [--smoke] [--submit]",
        ],
        {
            "experiment": "views/experiments/aug-face.toml",
            "seeds": [SEED],
            "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
            "run": runs,
        },
    )
    print(f"architecture-3: {len(runs)} runs")
    on_cameras("arch3", "Architecture wave 3", "architecture-3.toml", list(ARCH3))


def replicate() -> None:
    for tag, (fold, seed) in REPLICAS.items():
        experiment = "aug-face" if fold == "cv_0" else f"aug-face-{fold}"
        if experiment != "aug-face":
            write(
                HERE / "experiments" / f"{experiment}.toml",
                [
                    f"Replication (exploratory): aug-face.toml on paper fold {fold} (renamed",
                    f"face-{fold}): the face network as the paper trains it, scored on test_a,",
                    "test_b and the dynamic-foraging sessions.",
                ],
                face_experiment(fold, seed),
            )
        names = {r: r if fold == "cv_0" else f"{r}-{fold}" for r in REPLICATE}
        runs = [
            {
                "name": names[r],
                "args": ["--num-workers=4", "--stage=auto"],
                "train_params": {
                    **PAPER_STOPPING,
                    **({"augmentation": SWEEP[r]} if SWEEP[r] else {}),
                },
            }
            for r in REPLICATE
        ]
        write(
            HERE / "matrices" / f"{tag}.toml",
            [
                f"Replication (exploratory): {', '.join(REPLICATE)} of the sweep again, on fold",
                f"{fold} with seed {seed}; one computation each. Then {tag}-on-side.toml and",
                f"{tag}-on-front.toml score them on the other cameras.",
                f"  uv run launch.py <this folder>/{tag}.toml [--smoke] [--submit]",
            ],
            {
                "experiment": f"views/experiments/{experiment}.toml",
                "seeds": [seed],
                "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
                "run": runs,
            },
        )
        print(f"{tag}: {len(runs)} runs")
        on_cameras(tag, "Replication", f"{tag}.toml", list(names.values()), fold, seed)


def sweep2() -> None:
    runs = [
        {
            "name": name,
            "args": ["--num-workers=4", "--stage=auto"],
            "train_params": {**PAPER_STOPPING, "augmentation": change},
        }
        for name, change in SWEEP2.items()
    ]
    write(
        HERE / "matrices" / "augmentation-2.toml",
        [
            "Augmentation sweep, second wave (exploratory): as augmentation.toml (face, cv_0),",
            "the perspective warp at 0.25 and 0.3 (its maximum) and perspective 0.15 with",
            "resample 0.6; one computation each. Then aug2-on-side.toml and aug2-on-front.toml",
            "score them on the other cameras.",
            "  uv run launch.py <this folder>/augmentation-2.toml [--smoke] [--submit]",
        ],
        {
            "experiment": "views/experiments/aug-face.toml",
            "seeds": [SEED],
            "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
            "run": runs,
        },
    )
    print(f"augmentation-2: {len(runs)} runs")
    on_cameras(
        "aug2", "Augmentation sweep, second wave", "augmentation-2.toml", list(SWEEP2)
    )


def camera_clips(cameras: tuple[str, ...]) -> tuple[str, set[str]]:
    """views/clips/clips-<cameras>.toml: the paper's all-cameras list with only *cameras*'
    clips; returns its path as an experiment in views/experiments/ sees it, and its groups
    (most recordings have every camera, a few do not)."""
    with (PAPER / "clips" / "clips-all.toml").open("rb") as handle:
        source = tomllib.load(handle)
    suffixes = tuple(f"_{CAMERA_FILES[c]}.mp4" for c in cameras)
    data = {k: v for k, v in source.items() if k != "clip"}
    data["clip"] = [c for c in source["clip"] if c["video"].endswith(suffixes)]
    name = f"clips-{'+'.join(cameras)}.toml"
    (HERE / "clips").mkdir(exist_ok=True)
    write(
        HERE / "clips" / name,
        [
            f"manuscript/clips/clips-all.toml with only the {', '.join(cameras)} cameras' clips",
            f"({len(data['clip'])} clips), for the two-camera trainings.",
        ],
        data,
    )
    return f"../clips/{name}", {c["group"] for c in data["clip"]}


def two_cameras() -> None:
    source = paper("all-cameras")
    lists = {c: camera_clips((c,)) for c in CAMERAS}
    runs = []
    for name, cameras in HELD_OUT.items():
        fold = relocate(next(f for f in source["fold"] if f["name"] == "cv_0"))
        trained, present = camera_clips(cameras)
        for part in [*fold["train"], fold["val"]]:
            part["clips"] = trained
            part["groups"] = [g for g in part["groups"] if g in present]
        groups = fold["test"]["test_a"]["groups"]
        # each camera's test set: the test_a recordings that have that camera
        fold["test"] = {
            f"test_a-{c}": {"clips": path, "groups": [g for g in groups if g in has]}
            for c, (path, has) in lists.items()
        } | {"df": {"clips": DF_CLIPS}}
        fold["name"] = (
            f"{name}-cv_0"  # not "cv_0": its test sets are not the paper split's
        )
        data = {k: source[k] for k in TOP}
        data["seeds"] = [SEED]
        data["output_dir"] = f"/results/{name}"
        data["fold"] = [fold]
        write(
            HERE / "experiments" / f"{name}.toml",
            [
                "Two-camera training (exploratory): the paper's all-cameras network of cv_0 (its",
                f"fold, settings and recipe) trained on the {' and '.join(cameras)} cameras' labels",
                "only, scored on each camera's held-out animals (test_a-<camera>; the third camera",
                "is never trained on) and on the dynamic-foraging sessions (df).",
            ],
            data,
        )
        runs.append((name, cameras))
    for name, cameras in runs:
        write(
            HERE / "matrices" / f"{name}.toml",
            [
                "Two-camera training (exploratory): the all-cameras network of cv_0 on the",
                f"{' and '.join(cameras)} cameras only, with the paper's matrix settings; one computation.",
                f"  uv run launch.py <this folder>/{name}.toml [--smoke] [--submit]",
            ],
            {
                "experiment": f"views/experiments/{name}.toml",
                "seeds": [SEED],
                "data_asset": [{"id": DF_ASSET, "mount": "zephyr-df-dataset"}],
                "run": [
                    {
                        "name": name,
                        "args": ["--num-workers=4", "--stage=auto"],
                        "train_params": PAPER_STOPPING,
                    }
                ],
            },
        )
        print(f"{name}: trains on {', '.join(cameras)}")


def main() -> None:
    (HERE / "experiments").mkdir(exist_ok=True)
    (HERE / "matrices").mkdir(exist_ok=True)
    cross_view()
    sweep()
    architecture()
    bottleneck()
    arch3()
    replicate()
    sweep2()
    two_cameras()


if __name__ == "__main__":
    main()

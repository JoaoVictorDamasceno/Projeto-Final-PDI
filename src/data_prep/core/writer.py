import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Callable

import yaml

from .sources import CONTAINED_FILTER_SOURCES, MASK_SOURCES, Collected, Sample

CLASSES = ["polyp"]
SPLIT_NAMES = ("train", "val", "test")


def new_stem(sample: Sample) -> str:
    return f"{sample.source}_{sample.image_path.stem}"  # evita colisão entre datasets


def clean_output(root: Path) -> None:
    # sem isso, uma imagem que muda de split entre execuções fica nos dois
    for sub in ("images", "labels"):
        shutil.rmtree(root / sub, ignore_errors=True)


def write_split(samples: list[Sample], split_name: str, root: Path) -> None:
    img_out = root / "images" / split_name
    lbl_out = root / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        stem = new_stem(sample)
        shutil.copy2(sample.image_path, img_out / f"{stem}{sample.image_path.suffix.lower()}")
        (lbl_out / f"{stem}.txt").write_text("\n".join(box.as_line() for box in sample.boxes))


def write_data_yaml(root: Path, test_only: bool = False) -> Path:
    # o Ultralytics exige train e val; num dataset só de teste todos apontam para test
    folders = {name: f"images/{'test' if test_only else name}" for name in SPLIT_NAMES}
    data = {"path": str(root.resolve()), **folders, "nc": len(CLASSES), "names": CLASSES}
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def build_manifest(*, boxes: str, split: str, seed: int, splits: dict[str, list[Sample]],
                   collected: dict[str, Collected], ratios: dict | None = None,
                   group_of: Callable[[Sample], str] | None = None, extra: dict | None = None) -> dict:
    sources = list(collected)
    by_source = {s: {"images": 0, "boxes": 0} for s in sources}
    by_split = {}
    for name in SPLIT_NAMES:
        samples = splits.get(name, [])
        by_split[name] = {"images": len(samples), "boxes": sum(len(s.boxes) for s in samples)}
        for sample in samples:
            by_source[sample.source]["images"] += 1
            by_source[sample.source]["boxes"] += len(sample.boxes)

    manifest = {
        "boxes": boxes,
        "split": split,
        "seed": seed,
        "ratios": ratios,
        "sources": sources,
        "single_box_sources": [s for s in sources if s in MASK_SOURCES] if boxes == "whole-mask" else [],
        "contained_filtered": [s for s in sources if s in CONTAINED_FILTER_SOURCES] if boxes == "components" else [],
        "counts": {"splits": by_split, "sources": by_source},
        **(extra or {}),
    }
    if group_of:
        manifest["groups"] = {new_stem(s): group_of(s) for samples in splits.values() for s in samples}
    return manifest


def write_dataset(root: Path, splits: dict[str, list[Sample]], manifest: dict, test_only: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    clean_output(root)
    for name, samples in splits.items():
        write_split(samples, name, root)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return write_data_yaml(root, test_only)

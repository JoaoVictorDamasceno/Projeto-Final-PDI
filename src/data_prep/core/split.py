import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

from .sources import Sample

SEED = 42
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def expand(token: str) -> list[int]:
    # "121-123,126" -> [121, 122, 123, 126]
    frames = []
    for part in token.split(","):
        if "-" in part:
            start, end = map(int, part.split("-"))
            frames += range(start, end + 1)
        else:
            frames.append(int(part))
    return frames


def etis_groups(config: dict) -> list[list[int]]:
    groups = {token: expand(token) for token in config["groups"]}
    for tokens in config.get("merge", []):
        frames = []
        for token in tokens:
            frames += groups.pop(token)
        groups["+".join(tokens)] = frames
    return list(groups.values())


def cvc_groups(config: dict) -> list[list[int]]:
    return [list(range(start, end + 1)) for start, end in config["ranges"]]


def frame_to_group(groups: list[list[int]], name: str) -> dict[int, int]:
    table = {}
    for index, frames in enumerate(groups):
        for frame in frames:
            if frame in table:
                raise SystemExit(f"{name}: frame {frame} aparece em dois grupos")
            table[frame] = index
    return table


def load_group_of(path: Path) -> Callable[[Sample], str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    tables = {
        "cvcclinicdb": frame_to_group(cvc_groups(config["cvcclinicdb"]), "cvcclinicdb"),
        "etislarib": frame_to_group(etis_groups(config["etislarib"]), "etislarib"),
    }

    def group_of(sample: Sample) -> str:
        table = tables.get(sample.source)
        if table is None:  # HyperKvasir e externos: cada imagem é um grupo
            return f"{sample.source}:{sample.image_path.stem}"
        frame = int(sample.image_path.stem)
        if frame not in table:
            raise SystemExit(f"{sample.source}: frame {frame} não está em nenhum grupo de {path.name}")
        return f"{sample.source}:{table[frame]}"

    return group_of


def print_splits(splits: dict[str, list[Sample]]) -> None:
    for name, samples in splits.items():
        print(f"{name}: {len(samples)} imagens, {sum(len(s.boxes) for s in samples)} caixas")


def random_split(samples: list[Sample], ratios: dict = RATIOS, seed: int = SEED) -> dict[str, list[Sample]]:
    shuffled = samples.copy()
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    # round() em vez de int(): com 1808 imagens dá 1446/181/181 (como no artigo)
    n_train = round(n * ratios["train"])
    n_val = round(n * ratios["val"])
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def grouped_split(samples: list[Sample], group_of: Callable[[Sample], str],
                  ratios: dict = RATIOS, seed: int = SEED) -> dict[str, list[Sample]]:
    # Sorteia grupos inteiros, fonte por fonte, para manter a proporção em cada fonte.
    rng = random.Random(seed)
    by_source = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        by_source[sample.source][group_of(sample)].append(sample)

    splits = {name: [] for name in ratios}
    for source in sorted(by_source):
        groups = list(by_source[source].values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)  # grupos grandes primeiro, os pequenos ajustam as sobras
        total = sum(len(g) for g in groups)
        target = {name: total * ratio for name, ratio in ratios.items()}
        current = {name: 0 for name in ratios}
        for group in groups:
            chosen = max(ratios, key=lambda name: target[name] - current[name])
            splits[chosen].extend(group)
            current[chosen] += len(group)
    return splits


def subsample(samples: list[Sample], limit: int, seed: int = SEED) -> list[Sample]:
    if limit >= len(samples):
        return samples
    chosen = random.Random(seed).sample(samples, limit)
    return sorted(chosen, key=lambda s: s.image_path)

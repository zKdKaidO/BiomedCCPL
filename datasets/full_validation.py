"""Default-off full held-out validation with train-only support sampling."""
from collections import defaultdict
import json
from pathlib import Path
import random


def full_validation_rows(split_path, shots, seed):
    """Read metadata only. Never create a split, few-shot pickle or TEST fallback."""
    path = Path(split_path)
    if not path.is_file():
        raise FileNotFoundError("FULL_VAL requires an existing official split; random fallback forbidden")
    data = json.loads(path.read_text(encoding="utf-8"))
    if type(shots) is not int or shots < 1 or not data.get("train") or not data.get("val"):
        raise ValueError("FULL_VAL needs positive K and nonempty official train/val")
    groups, classes = defaultdict(list), {}
    identities = {}
    for split in ("train", "val", "test"):
        rows = data.get(split, [])
        seen = set()
        for relative, label, name in rows:
            normalized = str(Path(relative)).replace("\\", "/").casefold()
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("Split identity must remain inside dataset")
            if normalized in seen:
                raise ValueError("Duplicate image identity within split")
            seen.add(normalized)
            if type(label) is not int or classes.setdefault(label, name) != name:
                raise ValueError("Inconsistent official class mapping")
            if split == "train":
                groups[label].append([relative, label, name])
        identities[split] = seen
    if any(identities[a] & identities[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Official split image identities overlap")
    if sorted(classes) != list(range(len(classes))) or set(groups) != set(classes):
        raise ValueError("Official training classes incomplete")
    if {r[1] for r in data["val"]} != set(classes):
        raise ValueError("Full validation must include every class")
    if any(len(rows) < shots for rows in groups.values()):
        raise ValueError("Official train cannot supply exact K per class")
    rng = random.Random(seed)
    selected = [r for label in sorted(groups) for r in rng.sample(groups[label], shots)]
    return selected, data["val"]


class LockedTestRecords:
    """Nonempty metadata view so legacy DataManager can construct its TEST loader.

    Any attempt to retrieve a TEST sample fails before image decoding. This avoids
    substituting validation for TEST while preserving the external Dassl package.
    """
    def __init__(self, records):
        self._records = records

    def __len__(self):
        return len(self._records)

    def __getitem__(self, index):
        raise RuntimeError("TEST locked in FULL_VAL research mode; separate final TEST authorization required")

    def __iter__(self):
        raise RuntimeError("TEST locked in FULL_VAL research mode")

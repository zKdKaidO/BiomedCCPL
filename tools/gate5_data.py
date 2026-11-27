"""Gate 5 Case B filtering and support sampling, independent of model outcomes."""
from collections import Counter, defaultdict
import random

KS = (1, 2, 4, 8, 12, 16)
METHODS = ("E0", "E3Q", "E3M")


def derived_partition(records):
    grouped=defaultdict(list)
    for r in records:
        grouped[r["file_sha256"]].append(r)
    for h,rows in grouped.items():
        if len({r["label"] for r in rows}) != 1:
            raise ValueError(f"Conflicting labels in exact-hash cluster {h}")
    val_hashes={r["file_sha256"] for r in records if r["split"]=="val"}
    test_hashes={r["file_sha256"] for r in records if r["split"]=="test"}
    kept={s:[] for s in ("train","val","test")}
    excluded=[]
    for original in records:
        r=dict(original)
        reason=[]
        if r["split"]=="val" and r["file_sha256"] in test_hashes:
            reason=["VALIDATION_HASH_IN_ORIGINAL_TEST"]
        if r["split"]=="train":
            if r["file_sha256"] in val_hashes:
                reason.append("TRAIN_HASH_IN_ORIGINAL_VALIDATION")
            if r["file_sha256"] in test_hashes:
                reason.append("TRAIN_HASH_IN_ORIGINAL_TEST")
        if reason:
            excluded.append({**r,"exclusion_reasons":reason})
        else:
            kept[r["split"]].append(r)
    for a,b in (("train","val"),("train","test"),("val","test")):
        if {r["file_sha256"] for r in kept[a]} & {r["file_sha256"] for r in kept[b]}:
            raise ValueError("Filtered partitions overlap by hash")
    return kept,excluded


def support_rows(train,shots,seed=1):
    """Original class-wise random.sample convention after stable hash deduplication.

    K-specific sampling preserves benchmark random.sample behavior; nestedness is
    measured rather than imposed by changing the official sampling convention.
    """
    by_class=defaultdict(dict)
    for r in sorted(train,key=lambda r:(r["label"],r["relative_path"])):
        by_class[r["label"]].setdefault(r["file_sha256"],r)
    if sorted(by_class)!=[0,1,2,3]:
        raise ValueError("Support requires all four BTMRI classes")
    rng=random.Random(seed)
    selected=[]
    for label in sorted(by_class):
        pool=list(by_class[label].values())
        if len(pool)<shots:
            raise ValueError("Insufficient unique eligible training hashes")
        selected.extend(rng.sample(pool,shots))
    if len({r["file_sha256"] for r in selected}) != len(selected):
        raise ValueError("Duplicate support hash")
    return selected


def counts(records):
    return {str(c):sum(r["label"]==c for r in records) for c in range(4)}


def representative_rows(records):
    result={}
    for r in sorted(records,key=lambda r:r["relative_path"]):
        result.setdefault(r["file_sha256"],r)
    return list(result.values())

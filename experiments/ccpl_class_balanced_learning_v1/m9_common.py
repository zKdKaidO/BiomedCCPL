"""M9 — Class-Balanced Complementary Learning (CBCL). Shared constants, paths and the balanced sampler.

BTMRI only. The M8 model (GAVGModel) and the M3 data/config helpers are imported READ-ONLY from
experiments/ccpl_global_anchored_grounding_v1 and experiments/ccpl_parameter_efficient_v1. No historical
model is constructed for evaluation, trained or executed; historical directories are never written.
"""
import hashlib
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M3_DIR = ROOT / "experiments" / "ccpl_parameter_efficient_v1"
M8_DIR = ROOT / "experiments" / "ccpl_global_anchored_grounding_v1"
for p in (str(EXP), str(M8_DIR), str(M3_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.remove(str(EXP))
sys.path.insert(0, str(EXP))  # own modules first

import pe_common as C3  # noqa: E402  (sets offline env, CUBLAS workspace, repo path)

DATASET = "BTMRI"
VARIANT = "M9"
KS = C3.KS
SEEDS = C3.SEEDS
ALPHA = C3.ALPHA
CLASSNAMES = C3.CLASSNAMES
NUM_CLASSES = len(CLASSNAMES)
MAX_EPOCH = C3.MAX_EPOCH
STAGE1_EPOCHS = C3.M3_STAGE1_EPOCHS
GAMMA = 0.5
VAL_MANIFEST_SHA = "f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6"
VAL_COUNT = 1106
SAMPLER_POLICY = ("torch.Generator (CPU, private; never the global RNG) seeded with int(sha256('M9-CBCL|seed=<s>|"
                  "epoch=<e>')[:16], 16) & (2**63-1); draws in order: per-class within-class permutation (class id "
                  "ascending), group-order permutation, per-group class-order permutation")

EXPECTED_PARAMS = {
    "context": 3072, "prototype_learners": 602112, "cross_attention": 1183104, "bottleneck_module": 394368,
    "stage1_trainable": 3072, "stage2_trainable": 1785216, "total_unique_adapted": 1788288,
}

RUNS = EXP / "runs"
CKPTS = EXP / "checkpoints"
LOGS = EXP / "logs"
PRED = EXP / "predictions"
EVALS = EXP / "eval_runs"
STATUS = EXP / "STATUS.json"
QUEUE = EXP / "RUN_QUEUE.csv"
LOCK = EXP / "RUNNER.lock"
CODE_FILES = ("m9_common.py", "m9_train.py", "m9_eval.py", "runner.py", "preflight.py")
M8_CODE_FILES = ("m8_model.py", "m8_common.py")
M3_CODE_FILES = ("pe_common.py", "pe_model.py", "pe_train.py")

digest, seal, sha_file, read, write_json, tensor_digest = (C3.digest, C3.seal, C3.sha_file, C3.read,
                                                         C3.write_json, C3.tensor_digest)
load_split, load_support, support_path, build_cfg, make_train_loader, pid_alive = (
    C3.load_split, C3.load_support, C3.support_path, C3.build_cfg, C3.make_train_loader, C3.pid_alive)


def run_id(k, seed):
    return f"{DATASET}.K{k}.seed{seed}.{VARIANT}"


def queue_rows():
    return [(k, s) for k in KS for s in SEEDS]


def budget(k, num_classes=NUM_CLASSES):
    n = num_classes * k
    s1, s2 = STAGE1_EPOCHS, MAX_EPOCH - STAGE1_EPOCHS
    return {"stage1_presentations": s1 * n, "stage2_presentations": s2 * n, "total_presentations": MAX_EPOCH * n,
            "stage1_updates": s1 * n, "stage2_updates": s2 * k, "total_updates": s1 * n + s2 * k,
            "stage2_groups_per_epoch": k, "stage2_effective_batch": num_classes}


def code_hashes():
    out = {n: sha_file(EXP / n) for n in CODE_FILES if (EXP / n).exists()}
    out.update({f"M8/{n}": sha_file(M8_DIR / n) for n in M8_CODE_FILES})
    out.update({f"M3/{n}": sha_file(M3_DIR / n) for n in M3_CODE_FILES})
    return out


# ----------------------------------------------------------------------------- balanced sampler
def sampler_seed(seed, epoch):
    h = hashlib.sha256(f"M9-CBCL|seed={seed}|epoch={epoch}".encode()).hexdigest()
    return int(h[:16], 16) & (2**63 - 1)


def balanced_groups(labels, seed, epoch):
    """Return a list of groups (lists of dataset indices). Generic in the number of classes C.

    Each class must have the same count K. Produces exactly K groups, each containing exactly one index of
    every class; every index appears exactly once. Group order and within-group class order are shuffled.
    Uses a private torch.Generator, never the global RNG.
    """
    import torch
    classes = sorted(set(labels))
    by_class = {c: [i for i, y in enumerate(labels) if y == c] for c in classes}
    counts = {len(v) for v in by_class.values()}
    if len(counts) != 1:
        raise ValueError(f"Class-balanced grouping requires equal per-class counts, got {[len(v) for v in by_class.values()]}")
    k = counts.pop()
    g = torch.Generator().manual_seed(sampler_seed(seed, epoch))
    shuffled = {c: [by_class[c][j] for j in torch.randperm(k, generator=g).tolist()] for c in classes}
    groups = [[shuffled[c][j] for c in classes] for j in range(k)]
    order = torch.randperm(k, generator=g).tolist()
    groups = [groups[j] for j in order]
    out = []
    for grp in groups:
        perm = torch.randperm(len(classes), generator=g).tolist()
        out.append([grp[p] for p in perm])
    return out


def order_hash(groups):
    return digest(groups)


def file_sha(path):
    return sha_file(path)

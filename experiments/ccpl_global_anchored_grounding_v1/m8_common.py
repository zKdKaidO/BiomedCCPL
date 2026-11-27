"""M8 — Global-Anchored Visual Grounding (GAVG). Shared constants and paths.

BTMRI only. The M3 data binding / config / support helpers are imported READ-ONLY from
experiments/ccpl_parameter_efficient_v1 (pe_common, pe_model, pe_train). No historical model is
ever constructed, trained or evaluated by this experiment; M3 files are only read (code import,
saved JSON records and hashes).
"""
import hashlib
import os
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
M3_DIR = ROOT / "experiments" / "ccpl_parameter_efficient_v1"
for p in (str(M3_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pe_common as C3  # noqa: E402  (sets offline env, CUBLAS workspace, repo path)

DATASET = "BTMRI"
VARIANT = "M8"
KS = C3.KS
SEEDS = C3.SEEDS
ALPHA = C3.ALPHA
CLASSNAMES = C3.CLASSNAMES
MAX_EPOCH = C3.MAX_EPOCH            # 50
STAGE1_EPOCHS = C3.M3_STAGE1_EPOCHS  # 10
GAMMA = 0.5                          # fixed raw-logit fusion weight (not tuned, not learned)
VAL_MANIFEST_SHA = "f0ebfa81ab182dc619aa280c519a7f988eb72ca06d56047bd72b9d2c07655be6"
VAL_COUNT = 1106

EXPECTED_PARAMS = {
    "context": 3072,
    "prototype_learners": 602112,
    "cross_attention": 1183104,
    "bottleneck_module": 394368,
    "stage1_trainable": 3072,
    "stage2_trainable": 1785216,
    "total_unique_adapted": 1788288,
}

RUNS = EXP / "runs"
CKPTS = EXP / "checkpoints"
LOGS = EXP / "logs"
PRED = EXP / "predictions"
EVALS = EXP / "eval_runs"
STATUS = EXP / "STATUS.json"
QUEUE = EXP / "RUN_QUEUE.csv"
LOCK = EXP / "RUNNER.lock"
CODE_FILES = ("m8_common.py", "m8_model.py", "m8_train.py", "m8_eval.py", "runner.py", "preflight.py")
M3_CODE_FILES = ("pe_common.py", "pe_model.py", "pe_train.py")

# re-exported helpers
digest, seal, sha_file, read, write_json, tensor_digest = (C3.digest, C3.seal, C3.sha_file, C3.read,
                                                         C3.write_json, C3.tensor_digest)
load_split, load_support, support_path, build_cfg, make_train_loader, pid_alive = (
    C3.load_split, C3.load_support, C3.support_path, C3.build_cfg, C3.make_train_loader, C3.pid_alive)


def run_id(k, seed):
    return f"{DATASET}.K{k}.seed{seed}.{VARIANT}"


def queue_rows():
    return [(k, s) for k in KS for s in SEEDS]


def steps(k):
    per_epoch = 4 * k
    return {"stage1": STAGE1_EPOCHS * per_epoch, "stage2": (MAX_EPOCH - STAGE1_EPOCHS) * per_epoch,
            "total": MAX_EPOCH * per_epoch}


def code_hashes():
    out = {n: sha_file(EXP / n) for n in CODE_FILES if (EXP / n).exists()}
    out.update({f"M3/{n}": sha_file(M3_DIR / n) for n in M3_CODE_FILES})
    return out


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

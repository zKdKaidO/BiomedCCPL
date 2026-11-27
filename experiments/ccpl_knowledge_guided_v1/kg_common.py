"""M5 (knowledge-guided Stage 1) constants. Data binding, split/support validation,
config and loader are reused unchanged from ccpl_parameter_efficient_v1/pe_common.py.
BTMRI only. No validation/TEST loader is built here.
"""
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
PE_EXP = EXP.parent / "ccpl_parameter_efficient_v1"
if str(PE_EXP) not in sys.path:
    sys.path.insert(0, str(PE_EXP))
import pe_common as PE  # noqa: E402

DATASET, KS, SEEDS, MAX_EPOCH = PE.DATASET, PE.KS, PE.SEEDS, PE.MAX_EPOCH
VARIANT = "M5"
STAGE1_EPOCHS = 10
LAMBDA_SCCM, LAMBDA_KDSP, KD_T = 1.0, 0.5, 1.0
MAD_SCALE, MAD_K = 1.4826, 3.0
EXPECTED_PARAMS = {"total": 1788288, "stage1": 3072, "stage2": 1785216}

BANK_SOURCE_JSON = PE.ROOT / "research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json"
BANK_SOURCE_CACHE = PE.ROOT / "research/dual_teacher_ccpl_v1/teacher_bank.pt"
BANK_PT = EXP / "bank" / "medical_bank.pt"
BANK_MANIFEST = EXP / "MEDICAL_BANK_MANIFEST.json"

RUNS, CKPTS, LOGS = EXP / "runs", EXP / "checkpoints", EXP / "logs"
STATUS, QUEUE, LOCK = EXP / "STATUS.json", EXP / "RUN_QUEUE.csv", EXP / "RUNNER.lock"

digest, seal, sha_file, read, write_json, tensor_digest = PE.digest, PE.seal, PE.sha_file, PE.read, PE.write_json, PE.tensor_digest


def run_id(k, seed):
    return f"{DATASET}.K{k}.seed{seed}.{VARIANT}"


def queue_rows():
    return [(k, s) for k in KS for s in SEEDS]


def stage_for_epoch(epoch0):
    return 1 if epoch0 < STAGE1_EPOCHS else 2


def load_bank(device="cpu"):
    """Fixed normalized [4, J, 512] class-specific bank; verified against its manifest."""
    import torch
    man = read(BANK_MANIFEST)
    if seal(man) != man or sha_file(BANK_PT) != man["bank_pt_sha256"]:
        raise ValueError("Medical bank manifest/file mismatch")
    b = torch.load(BANK_PT, map_location="cpu", weights_only=False)
    if b["class_names"] != PE.CLASSNAMES or tensor_digest(b["embeddings"]) != man["embeddings_tensor_sha256"]:
        raise ValueError("Medical bank class mapping / embedding digest mismatch")
    return b["embeddings"].to(device), man

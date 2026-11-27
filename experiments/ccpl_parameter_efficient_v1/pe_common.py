"""Shared constants, data binding and helpers for the parameter-efficient CCPL pilot.

BTMRI only. Training uses the audited Gate5 hash-filtered split and support
manifests. No validation or TEST loader is ever constructed by this module.
"""
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OUTDATED_IGNORE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

DATASET = "BTMRI"
KS = (1, 2, 4, 8, 16)
SEEDS = (1, 2, 3)
VARIANTS = ("M1", "M2", "M3")
ALPHA = {1: 0.2, 2: 0.4, 4: 0.1, 8: 0.2, 16: 0.3}
CLASSNAMES = ["glioma tumor", "meningioma tumor", "pituitary tumor", "normal brain"]
MAX_EPOCH = 50
M3_STAGE1_EPOCHS = 10  # 20% of the 50-epoch / 200*K-step original budget
EXPECTED_PARAMS = {
    "M0": 14782464,
    "M1": 7692288,
    "M2": 1788288,
    "M3_stage1": 3072,
    "M3_stage2": 1785216,
    "M3_total": 1788288,
    "bottleneck_module": 394368,
    "prototype_learners": 602112,
    "context": 3072,
}

SPLIT_PATH = ROOT / "knowledge/datasets/BTMRI/gate5_v1/SPLIT.json"
SPLIT_SHA = "e08dbc2a43d32c0e3760711b8533d9002c61b318c7de09dc1be2f108d2260e78"
GATE5_SUPPORTS = ROOT / "knowledge/datasets/BTMRI/gate5_v1/supports"
MULTISEED_SUPPORTS = ROOT / "knowledge/datasets/BTMRI/gate5_multiseed_v1/supports"
LOCAL_SUPPORTS = EXP / "supports"
BASE_CONFIGS = ROOT / "docs/btmri_gate5_v1/configs"  # resolved historical M0 (E0) configs
ORIGINAL_YAML = ROOT / "configs/trainers/BiomedCCPL/few_shot"

RUNS = EXP / "runs"
CKPTS = EXP / "checkpoints"
LOGS = EXP / "logs"
STATUS = EXP / "STATUS.json"
QUEUE = EXP / "RUN_QUEUE.csv"
LOCK = EXP / "RUNNER.lock"


def run_id(k, seed, variant):
    return f"{DATASET}.K{k}.seed{seed}.{variant}"


def queue_rows():
    """K ascending, then seed ascending, then M1/M2/M3. M0 is never queued."""
    return [(k, s, v) for k in KS for s in SEEDS for v in VARIANTS]


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def seal(document):
    document = copy.deepcopy(document)
    document.pop("content_sha256", None)
    document["content_sha256"] = digest(document)
    return document


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj, new=False):
    """Atomic JSON write. new=True refuses to overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if new and path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def tensor_digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    header = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    return hashlib.sha256(digest(header).encode() + tensor.numpy().tobytes()).hexdigest()


def load_split():
    split = read(SPLIT_PATH)
    if seal(split) != split or split["content_sha256"] != SPLIT_SHA:
        raise ValueError("Audited Gate5 split seal mismatch")
    return split


def support_path(k, seed):
    if seed == 1:
        return GATE5_SUPPORTS / f"K{k}.seed1.json"
    if k in (1, 2, 4):
        return MULTISEED_SUPPORTS / f"K{k}.seed{seed}.json"
    return LOCAL_SUPPORTS / f"K{k}.seed{seed}.json"


def validate_support(split, support, k, seed):
    if seal(support) != support:
        raise ValueError("Support seal mismatch")
    if support["K"] != k or support["seed"] != seed or support["split_content_sha256"] != split["content_sha256"]:
        raise ValueError("Support/split/K/seed binding mismatch")
    rows = support["records"]
    if len(rows) != 4 * k or any(sum(r["label"] == c for r in rows) != k for c in range(4)):
        raise ValueError("Support class counts mismatch")
    permitted = {(r["relative_path"], r["label"], r["file_sha256"]) for r in split["partitions"]["train"]}
    if any((r["relative_path"], r["label"], r["file_sha256"]) not in permitted for r in rows):
        raise ValueError("Support outside eligible (leakage-filtered) train")
    heldout = {r["file_sha256"] for r in split["all_original_records"] if r["split"] in ("val", "test")}
    hashes = [r["file_sha256"] for r in rows]
    if len(set(hashes)) != len(hashes) or set(hashes) & heldout:
        raise ValueError("Support hash duplication or held-out (val/TEST) contamination")
    if any(r["class_name"] != CLASSNAMES[r["label"]] for r in rows):
        raise ValueError("Class mapping mismatch")
    return support


def load_support(split, k, seed):
    return validate_support(split, read(support_path(k, seed)), k, seed)


def build_cfg(k, seed, output_dir=""):
    """Historical resolved M0 (Gate5 E0) config for this K; seed set explicitly.

    The training-relevant fields are cross-checked against the original
    repository few-shot YAML so that M1/M2/M3 share M0's protocol.
    """
    from dassl.config import get_cfg_default
    from train import extend_cfg
    import yaml

    cfg = get_cfg_default()
    extend_cfg(cfg)
    cfg.merge_from_file(str(BASE_CONFIGS / f"K{k}.E0.yaml"))
    cfg.SEED = seed
    cfg.OUTPUT_DIR = str(output_dir)
    cfg.DATASET.NUM_SHOTS = k
    cfg.freeze()
    orig = yaml.safe_load((ORIGINAL_YAML / str(k) / "BTMRI.yaml").read_text())
    checks = {
        "alpha": (cfg.TRAINER.BIOMEDCCPL.ALPHA, orig["TRAINER"]["BIOMEDCCPL"]["ALPHA"], ALPHA[k]),
        "protonum": (cfg.TRAINER.BIOMEDCCPL.PROTONUM, orig["TRAINER"]["BIOMEDCCPL"]["PROTONUM"], 14),
        "crosslayers": (list(cfg.TRAINER.BIOMEDCCPL.CROSSLAYERS), orig["TRAINER"]["BIOMEDCCPL"]["CROSSLAYERS"], [3, 7, 11]),
        "lr": (cfg.OPTIM.LR, orig["OPTIM"]["LR"], 0.0025),
        "max_epoch": (cfg.OPTIM.MAX_EPOCH, orig["OPTIM"]["MAX_EPOCH"], MAX_EPOCH),
        "optim": (cfg.OPTIM.NAME, orig["OPTIM"]["NAME"], "sgd"),
        "sched": (cfg.OPTIM.LR_SCHEDULER, orig["OPTIM"]["LR_SCHEDULER"], "cosine"),
        "warmup_epoch": (cfg.OPTIM.WARMUP_EPOCH, orig["OPTIM"]["WARMUP_EPOCH"], 1),
        "warmup_type": (cfg.OPTIM.WARMUP_TYPE, orig["OPTIM"]["WARMUP_TYPE"], "constant"),
        "batch": (cfg.DATALOADER.TRAIN_X.BATCH_SIZE, orig["DATALOADER"]["TRAIN_X"]["BATCH_SIZE"], 1),
        "transforms": (list(cfg.INPUT.TRANSFORMS), orig["INPUT"]["TRANSFORMS"], ["random_resized_crop", "normalize"]),
        "prec": (cfg.TRAINER.BIOMEDCCPL.PREC, "fp32", "fp32"),
        "dataset": (cfg.DATASET.NAME, "BTMRI", DATASET),
    }
    for name, (a, b, c) in checks.items():
        if not (a == b == c):
            raise ValueError(f"Protocol field {name} mismatch: resolved={a} original={b} expected={c}")
    if cfg.DATALOADER.NUM_WORKERS != 0:
        raise ValueError("Deterministic loader requires NUM_WORKERS=0")
    return cfg


def make_train_loader(cfg, split, rows):
    from dassl.data.datasets import Datum
    from dassl.data.data_manager import build_data_loader
    from dassl.data.transforms import build_transform

    source = Path(split["source_root"]) / "BTMRI"
    samples = [Datum(impath=str(source / r["relative_path"]), label=r["label"], classname=r["class_name"]) for r in rows]
    loader = build_data_loader(cfg, sampler_type=cfg.DATALOADER.TRAIN_X.SAMPLER, data_source=samples,
                               batch_size=cfg.DATALOADER.TRAIN_X.BATCH_SIZE,
                               tfm=build_transform(cfg, is_train=True), is_train=True)
    return loader


def steps_per_run(k):
    return MAX_EPOCH * 4 * k  # batch size 1, 4 classes x K supports per epoch


def pid_alive(pid):
    """Windows-safe liveness check (os.kill would terminate on Windows)."""
    if not pid:
        return False
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        k32.CloseHandle(h)

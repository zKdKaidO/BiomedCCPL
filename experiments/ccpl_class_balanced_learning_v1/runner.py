"""Sequential M9 queue: 15 training jobs, then 15 single-pass VAL evaluation jobs. BTMRI only.

Usage (from F:\\BiomedCCPL):
  .venv\\Scripts\\python.exe experiments\\ccpl_class_balanced_learning_v1\\runner.py --execute
Re-running resumes: validated COMPLETE runs / EVAL files are skipped; interrupted training resumes from
its last 5-epoch state; a job failing twice is not retried. Each checkpoint is evaluated exactly once.
"""
import argparse
import csv
from datetime import datetime, timezone
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m9_common as M  # noqa: E402

MAX_ATTEMPTS = 2


def now():
    return datetime.now(timezone.utc).isoformat()


class Logger:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("a", encoding="utf-8")
        self.extra = None

    def __call__(self, msg):
        line = f"[{now()}] {msg}"
        self.f.write(line + "\n")
        self.f.flush()
        if self.extra:
            self.extra.write(line + "\n")
            self.extra.flush()
        print(line, flush=True)


def complete_valid(rid):
    p = M.RUNS / rid / "COMPLETE.json"
    if not p.is_file():
        return False
    d = M.read(p)
    ck = M.CKPTS / f"{rid}.final.pt"
    return M.seal(d) == d and d.get("status") == "COMPLETE" and ck.is_file() and M.sha_file(ck) == d["checkpoint_sha256"]


def eval_done(rid):
    p = M.EVALS / f"{rid}.EVAL.json"
    return p.is_file() and M.seal(M.read(p)) == M.read(p)


def failures(rid, kind):
    p = M.RUNS / rid / f"FAILED.{kind}.json"
    return M.read(p)["attempts"] if p.is_file() else []


def check_queue_file():
    with M.QUEUE.open(encoding="utf-8") as f:
        rows = [(int(r["K"]), int(r["seed"]), r["variant"], r["dataset"]) for r in csv.DictReader(f)]
    if [(k, s) for k, s, _, _ in rows] != M.queue_rows() or len(rows) != 15 or any(
            v != "M9" or d != "BTMRI" for _, _, v, d in rows):
        raise ValueError("RUN_QUEUE.csv does not match the 15-job BTMRI M9 protocol")
    return [(k, s) for k, s, _, _ in rows]


def check_preflight():
    pf = M.read(M.EXP / "PREFLIGHT_REPORT.json")
    if pf.get("status") != "PASS":
        raise RuntimeError("Preflight did not pass")
    man = M.read(M.EXP / "EXPERIMENT_MANIFEST.json")
    cur = M.code_hashes()
    for name, h in man["code_sha256"].items():
        if cur.get(name) != h:
            raise RuntimeError(f"Source {name} changed after manifest/preflight")


def acquire_lock():
    if M.LOCK.exists():
        old = M.read(M.LOCK)
        if old.get("pid") != os.getpid() and M.pid_alive(old.get("pid")):
            raise RuntimeError(f"Another runner is active (pid {old['pid']})")
    M.write_json(M.LOCK, {"pid": os.getpid(), "started_utc": now(), "python": sys.executable})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    rows = check_queue_file()
    check_preflight()
    rids = [M.run_id(k, s) for k, s in rows]
    if not args.execute:
        print({"queue": len(rows), "trained": sum(map(complete_valid, rids)), "evaluated": sum(map(eval_done, rids))})
        return
    acquire_lock()
    import torch
    log = Logger(M.LOGS / "runner.log")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    gpu = torch.cuda.get_device_name(0)
    from m9_train import train_condition

    status = {"experiment": "ccpl_class_balanced_learning_v1", "variant": "M9", "state": "RUNNING",
              "pid": os.getpid(), "python": sys.executable, "gpu": gpu, "started_utc": now(),
              "planned_training_jobs": 15, "planned_evaluation_jobs": 15, "historical_model_executions": 0,
              "trained": [], "evaluated": [], "failed": [], "skipped_failed": [], "current": None}

    def save_status(**kw):
        status.update(kw)
        status["heartbeat_utc"] = now()
        status["trained_count"] = len(status["trained"])
        status["evaluated_count"] = len(status["evaluated"])
        try:
            free, total = torch.cuda.mem_get_info()
            status["gpu_memory_used_mib"] = round((total - free) / 2**20)
        except Exception:
            pass
        # Status is bookkeeping only: a transient Windows file lock (a reader holding STATUS.json during
        # os.replace) must never fail a training/evaluation job (amendment A1, see EXPERIMENT_MANIFEST.json).
        import time as _t
        for attempt in range(10):
            try:
                M.write_json(M.STATUS, status)
                return
            except PermissionError:
                _t.sleep(0.2 * (attempt + 1))

    def run_job(kind, order, rid, fn):
        prior = failures(rid, kind)
        if len(prior) >= MAX_ATTEMPTS:
            status["skipped_failed"].append(f"{kind}:{rid}")
            log(f"SKIP {kind} {rid}: failed {len(prior)} times; not retried")
            return False
        run_dir = M.RUNS / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        log.extra = (run_dir / f"{kind}.log").open("a", encoding="utf-8")
        log(f"START {kind} {order}/15 {rid} attempt {len(prior) + 1}")
        save_status(current={"phase": kind, "order": order, "run_id": rid, "started_utc": now(), "attempt": len(prior) + 1})
        try:
            fn()
            return True
        except Exception as e:
            tb = traceback.format_exc()
            log(f"FAILED {kind} {rid}: {e!r}\n{tb}")
            prior.append({"utc": now(), "error": repr(e), "traceback": tb})
            M.write_json(run_dir / f"FAILED.{kind}.json", {"run_id": rid, "attempts": prior})
            status["failed"].append({"phase": kind, "run_id": rid, "error": repr(e), "utc": now()})
            torch.cuda.empty_cache()
            return False
        finally:
            log.extra.close()
            log.extra = None
            save_status(current=None)

    log(f"RUNNER START pid={os.getpid()} gpu={gpu} queue=15 M9 train + 15 M9 eval; historical executions=0")
    for order, ((k, s), rid) in enumerate(zip(rows, rids), 1):
        if complete_valid(rid):
            status["trained"].append(rid)
            continue

        def progress(p):
            cur = dict(status["current"] or {})
            cur.update(p)
            save_status(current=cur)

        def do_train(k=k, s=s, rid=rid):
            res = train_condition(k, s, log, on_progress=progress)
            status["trained"].append(rid)
            log(f"COMPLETE train {rid} presentations={res['image_presentations']} updates={res['optimizer_updates']} seconds={res['training_seconds_this_attempt']:.1f} "
                f"peak_mib={res['peak_cuda_allocated_bytes'] / 2**20:.0f}")
        run_job("train", order, rid, do_train)

    from m9_eval import evaluate_condition, load_validation
    val = None
    for order, ((k, s), rid) in enumerate(zip(rows, rids), 1):
        if eval_done(rid):
            status["evaluated"].append(rid)
            continue
        if not complete_valid(rid):
            log(f"SKIP eval {rid}: training not complete")
            continue
        if val is None:
            val = load_validation()
            M.write_json(M.PRED / "EVALUATION_MANIFEST.json", {
                "split_content_sha256": val["split"]["content_sha256"], "partition": "val",
                "sample_count": len(val["manifest"]), "evaluation_manifest_sha256": val["manifest_sha256"],
                "class_map": {str(i): c for i, c in enumerate(M.CLASSNAMES)}, "preprocessing": val["preprocessing"],
                "image_tensor_sha256": val["image_tensor_sha256"], "helper_code_sha256": val["helper_sha256"],
                "paths": {"global": "s_G = beta * z @ t_G^T (frozen context, cached text)",
                          "vgap": "s_V = beta * <z, t_V(x,c)> (M3 grounding)",
                          "combined": "s_F = s_G + 0.5 * (s_V - s_G)"},
                "rows": val["manifest"], "test_access": False})
            log(f"VALIDATION n={len(val['manifest'])} manifest={val['manifest_sha256']}")

        def do_eval(k=k, s=s, rid=rid):
            evaluate_condition(k, s, val, log)
            status["evaluated"].append(rid)
        run_job("eval", order, rid, do_eval)

    final = "COMPLETE" if len(status["trained"]) == 15 and len(status["evaluated"]) == 15 else "FINISHED_WITH_FAILURES"
    save_status(state=final, finished_utc=now())
    log(f"RUNNER END state={final} trained={len(status['trained'])}/15 evaluated={len(status['evaluated'])}/15")
    try:
        M.LOCK.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()

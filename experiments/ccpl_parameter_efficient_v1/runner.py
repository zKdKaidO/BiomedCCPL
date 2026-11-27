"""Sequential 45-job BTMRI M1/M2/M3 training queue. Training only; no VAL/TEST evaluation.

Usage (from F:\\BiomedCCPL):
  .venv\\Scripts\\python.exe experiments\\ccpl_parameter_efficient_v1\\runner.py --execute
Re-running the same command resumes: validated COMPLETE runs are skipped,
interrupted runs continue from their last 5-epoch resume state, runs that
failed twice are not retried.
"""
import argparse
import csv
from datetime import datetime, timezone
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pe_common as C  # noqa: E402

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
    p = C.RUNS / rid / "COMPLETE.json"
    if not p.is_file():
        return False
    d = C.read(p)
    if C.seal(d) != d or d.get("status") != "COMPLETE":
        return False
    ck = C.CKPTS / f"{rid}.final.pt"
    return ck.is_file() and C.sha_file(ck) == d["checkpoint_sha256"]


def failures(rid):
    p = C.RUNS / rid / "FAILED.json"
    return C.read(p)["attempts"] if p.is_file() else []


def check_queue_file():
    with C.QUEUE.open(encoding="utf-8") as f:
        rows = [(int(r["K"]), int(r["seed"]), r["variant"]) for r in csv.DictReader(f)]
    if rows != C.queue_rows() or len(rows) != 45 or any(v == "M0" for _, _, v in rows):
        raise ValueError("RUN_QUEUE.csv does not match the 45-job M1/M2/M3 protocol")
    if any(C.run_id(k, s, v).split(".")[0] != "BTMRI" for k, s, v in rows):
        raise ValueError("Non-BTMRI job in queue")
    return rows


def check_preflight():
    pf = C.read(C.EXP / "PREFLIGHT_REPORT.json")
    if pf.get("status") != "PASS":
        raise RuntimeError("Preflight did not pass")
    man = C.read(C.EXP / "EXPERIMENT_MANIFEST.json")
    for name in ("pe_common.py", "pe_model.py", "pe_train.py"):
        if C.sha_file(C.EXP / name) != man["code_sha256"][name]:
            raise RuntimeError(f"Source {name} changed after manifest/preflight")


def acquire_lock():
    if C.LOCK.exists():
        old = C.read(C.LOCK)
        if old.get("pid") != os.getpid() and C.pid_alive(old.get("pid")):
            raise RuntimeError(f"Another runner is active (pid {old['pid']})")
    C.write_json(C.LOCK, {"pid": os.getpid(), "started_utc": now(), "python": sys.executable})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    rows = check_queue_file()
    check_preflight()
    if not args.execute:
        print({"queue": len(rows), "complete": sum(complete_valid(C.run_id(*r)) for r in rows)})
        return
    acquire_lock()
    import torch
    log = Logger(C.LOGS / "runner.log")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    gpu = torch.cuda.get_device_name(0)
    from pe_train import train_condition

    status = {"experiment": "ccpl_parameter_efficient_v1", "state": "RUNNING", "pid": os.getpid(),
              "python": sys.executable, "gpu": gpu, "started_utc": now(), "planned_runs": 45, "m0_runs": 0,
              "completed": [], "failed": [], "skipped_failed": [], "current": None}

    def save_status(**kw):
        status.update(kw)
        status["heartbeat_utc"] = now()
        status["completed_count"] = len(status["completed"])
        try:
            free, total = torch.cuda.mem_get_info()
            status["gpu_memory_used_mib"] = round((total - free) / 2**20)
            status["process_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        except Exception:
            pass
        C.write_json(C.STATUS, status)

    log(f"RUNNER START pid={os.getpid()} python={sys.executable} gpu={gpu} queue=45 M0=0")
    for order, (k, s, v) in enumerate(rows, 1):
        rid = C.run_id(k, s, v)
        if complete_valid(rid):
            status["completed"].append(rid)
            continue
        prior = failures(rid)
        if len(prior) >= MAX_ATTEMPTS:
            status["skipped_failed"].append(rid)
            log(f"SKIP {rid}: failed {len(prior)} times; not retried")
            continue
        run_dir = C.RUNS / rid
        run_dir.mkdir(parents=True, exist_ok=True)
        log.extra = (run_dir / "train.log").open("a", encoding="utf-8")
        log(f"START {order}/45 {rid} attempt {len(prior) + 1}")
        save_status(current={"order": order, "run_id": rid, "started_utc": now(), "attempt": len(prior) + 1})

        def progress(p):
            cur = dict(status["current"] or {})
            cur.update(p)
            save_status(current=cur)

        try:
            res = train_condition(k, s, v, log, on_progress=progress)
            status["completed"].append(rid)
            log(f"COMPLETE {rid} steps={res['optimizer_steps']} seconds={res['training_seconds_this_attempt']:.1f} "
                f"peak_mib={res['peak_cuda_allocated_bytes'] / 2**20:.0f}")
        except Exception as e:  # recorded, not silently retried
            tb = traceback.format_exc()
            log(f"FAILED {rid}: {e!r}\n{tb}")
            prior.append({"utc": now(), "error": repr(e), "traceback": tb})
            C.write_json(run_dir / "FAILED.json", {"run_id": rid, "attempts": prior})
            status["failed"].append({"run_id": rid, "error": repr(e), "utc": now()})
            torch.cuda.empty_cache()
        finally:
            log.extra.close()
            log.extra = None
        save_status(current=None)
    final = "COMPLETE" if len(status["completed"]) == 45 else "FINISHED_WITH_FAILURES"
    save_status(state=final, finished_utc=now())
    log(f"RUNNER END state={final} completed={len(status['completed'])}/45")
    try:
        C.LOCK.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()

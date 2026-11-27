"""Create CCPL_CLASS_BALANCED_LEARNING_RESULTS_UPLOAD.zip (compact results only).
Includes paired Global/VGAP/Combined predictions with raw logits for all 15 runs and EVALUATION_MANIFEST.json.
Excludes checkpoints, images, feature caches, resume states and raw per-step logs.
"""
import sys
import zipfile
from pathlib import Path

EXP = Path(__file__).resolve().parent
ZIP = EXP / "CCPL_CLASS_BALANCED_LEARNING_RESULTS_UPLOAD.zip"
TOP = ["EXPERIMENT_PROTOCOL.md", "EXPERIMENT_MANIFEST.json", "PREFLIGHT_REPORT.json", "STAGE1_REUSE_AUDIT.json", "SAMPLER_AUDIT.json", "OPTIMIZATION_STATISTICS.csv",
       "ALL_RUN_METRICS.csv", "AGGREGATED_METRICS.csv", "PER_CLASS_METRICS.csv", "TRAINING_BEHAVIOR.csv",
       "GLOBAL_LOCAL_DIAGNOSTICS.csv", "COMPLEMENTARITY_ANALYSIS.csv", "CLASS_LEVEL_COMPLEMENTARITY.csv",
       "LOGIT_MARGIN_STATISTICS.csv", "STABILITY_SUMMARY.csv", "PARAMETER_RUNTIME.csv", "FAILURE_FLAGS.csv",
       "VALIDATION_REPORT.json", "SUMMARY.md", "RUN_QUEUE.csv", "STATUS.json",
       "CCPL_CLASS_BALANCED_LEARNING_RESULTS.xlsx"]


def main():
    files = [EXP / n for n in TOP]
    files += sorted(EXP.glob("*.py")) + sorted(EXP.glob("*.ps1"))
    files += sorted((EXP / "predictions").glob("*.json"))
    files += sorted((EXP / "eval_runs").glob("*.EVAL.json"))
    files += sorted((EXP / "runs").glob("*/COMPLETE.json"))
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.exit(f"Missing deliverables: {missing}")
    preds = [f for f in files if f.parent.name == "predictions" and f.name.endswith(".M9.json")]
    if len(preds) != 15 or not (EXP / "predictions" / "EVALUATION_MANIFEST.json").is_file():
        sys.exit("Prediction files incomplete")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            z.write(f, f.relative_to(EXP).as_posix())
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
        assert z.testzip() is None
    print(ZIP, len(names), "files", round(ZIP.stat().st_size / 2**20, 2), "MiB",
          "predictions:", sum(n.startswith("predictions/") for n in names))


if __name__ == "__main__":
    main()

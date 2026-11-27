"""Prediction accounting utilities for a future authorized full-validation pilot.

This module has no dataset loader, training or model execution entry point.
"""
import math


def metrics_from_predictions(labels, predictions, n_classes):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
    if not labels or len(labels) != len(predictions) or set(labels) != set(range(n_classes)):
        raise ValueError("Final metrics require all individual labels and every class")
    if any(p not in range(n_classes) for p in predictions):
        raise ValueError("Invalid prediction label")
    precision, recall, f1, count = precision_recall_fscore_support(labels, predictions,
        labels=list(range(n_classes)), zero_division=0)
    return {"sample_count": len(labels), "accuracy": 100 * accuracy_score(labels, predictions),
        "balanced_accuracy": 100 * balanced_accuracy_score(labels, predictions),
        "macro_f1": 100 * float(f1.mean()), "confusion_matrix": confusion_matrix(labels, predictions, labels=list(range(n_classes))).tolist(),
        "per_class": [{"class_id": i, "n": int(count[i]), "precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i])} for i in range(n_classes)]}


def batch_diagnostics(ids, labels, predictions, batch_size, n_classes):
    if batch_size < 1 or not ids or len(set(ids)) != len(ids) or len(ids) != len(labels) or len(ids) != len(predictions):
        raise ValueError("Unique matching image identities and positive batch size required")
    correct, total, traces = 0, 0, []
    for start in range(0, len(ids), batch_size):
        ys, ps = labels[start:start + batch_size], predictions[start:start + batch_size]
        n_correct = sum(y == p for y, p in zip(ys, ps))
        correct, total = correct + n_correct, total + len(ys)
        traces.append({"batch": len(traces), "correct": n_correct, "total": len(ys),
            "class_counts": [ys.count(i) for i in range(n_classes)], "cumulative_correct": correct,
            "cumulative_total": total, "cumulative_accuracy": 100 * correct / total})
    return {"batches": traces, "final": metrics_from_predictions(labels, predictions, n_classes),
            "batch_is_independent_replicate": False}


def assert_same_image_predictions(reference, candidate, atol=1e-5, rtol=1e-5):
    """Compare {image_id: logit tensor} across batch sizes or sample ordering."""
    import torch
    if set(reference) != set(candidate):
        raise ValueError("Different validation image identities")
    for key in reference:
        a, b = reference[key], candidate[key]
        if not torch.allclose(a, b, atol=atol, rtol=rtol) or a.argmax().item() != b.argmax().item():
            raise ValueError(f"Batch/order prediction invariance failed: {key}")


def wilson_image_accuracy_interval(correct, total, z=1.959963984540054):
    """Image-IID descriptive interval only; not a substitute for patient grouping."""
    if total < 1 or not 0 <= correct <= total:
        raise ValueError("Invalid correct/total")
    p = correct / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return {"lower": center-half, "upper": center+half, "sampling_unit": "image",
            "assumption": "IID images; provisional until patient independence is established"}

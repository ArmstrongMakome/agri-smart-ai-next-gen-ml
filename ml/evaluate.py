"""Evaluation without importing TensorFlow, so result handling is testable alone."""
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from backend.domain import CLASS_IDS, MIN_SCORE, MIN_MARGIN


def compute_metrics(labels, probs):
    probs = np.asarray(probs)
    if not len(labels) or probs.shape != (len(labels), 4) or not np.all(np.isfinite(probs)) or np.any(probs < 0) or np.any(probs > 1) or not np.allclose(probs.sum(axis=1), 1, atol=.01):
        raise ValueError("Evaluation requires one four-class probability row per test image.")
    predicted = probs.argmax(axis=1)
    ordered = np.sort(probs, axis=1)
    accepted = (ordered[:, -1] >= MIN_SCORE) & (ordered[:, -1] - ordered[:, -2] >= MIN_MARGIN)
    macro = float(f1_score(labels, predicted, labels=range(4), average="macro", zero_division=0))
    return {"test_examples": len(labels), "accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": macro, "proposed_target_macro_f1": .8, "target_met_on_this_test_only": macro >= .8,
            "per_class": classification_report(labels, predicted, labels=range(4), target_names=CLASS_IDS, output_dict=True, zero_division=0),
            "confusion_matrix_labels": CLASS_IDS, "confusion_matrix": confusion_matrix(labels, predicted, labels=range(4)).tolist(),
            "abstention": {"min_score": MIN_SCORE, "min_margin": MIN_MARGIN, "coverage": float(accepted.mean()),
                           "accepted_examples": int(accepted.sum()),
                           "accepted_accuracy": float(np.mean(predicted[accepted] == np.asarray(labels)[accepted])) if accepted.any() else None},
            "limitation": "Held-out dataset performance is not South African field validation. Softmax scores are not calibrated confidence and do not detect all unsupported inputs."}

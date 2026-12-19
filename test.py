"""Verify example predictions, evaluate labelled pairs, or replay five folds."""

import argparse
from pathlib import Path

import numpy as np

from data_processing import (
    ASSETS,
    PAIR_FIELDS,
    ROOT,
    SCORE_FIELDS,
    Features,
    labels,
    read_rows,
)
from predict import (
    ERRORS,
    FEATURES,
    MODEL,
    add_options,
    check_output,
    load_model,
    predict_logits,
    probabilities,
    save_predictions,
    select_device,
)

METRICS = ("precision", "recall", "F1", "accuracy")
CV_DIR = ASSETS / "cv"
EXAMPLE = ROOT / "examples" / "pairs.csv"
EXPECTED = ROOT / "examples" / "expected.csv"


def metrics(truth: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Macro-average over both classes. Undefined ratios contribute zero."""
    matrix = np.bincount(2 * truth + predictions, minlength=4).reshape(2, 2)
    tp = matrix.diagonal()
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    precision = tp / predicted.clip(min=1)
    recall = tp / support.clip(min=1)
    f1 = 2 * tp / (support + predicted).clip(min=1)
    return np.array([precision.mean(), recall.mean(), f1.mean(), tp.sum() / len(truth)])


def report(name: str, values: np.ndarray) -> None:
    print(name, " ".join(f"{key}={value:.6f}" for key, value in zip(METRICS, values)))


def compare(observed: np.ndarray, reference: np.ndarray, tolerance: float) -> None:
    if observed.shape != reference.shape or not np.isfinite(reference).all():
        raise ValueError("Reference scores are incomplete or invalid")
    error = np.abs(observed - reference).max()
    mismatches = np.count_nonzero(observed.argmax(1) != reference.argmax(1))
    print(f"  max absolute difference={error:.3g}, class mismatches={mismatches}")
    if not np.isfinite(error) or error > tolerance or mismatches:
        raise ValueError(
            "Predictions differ from the reference. Check the model and features."
        )


def replay(features: Features, device: str, batch_size: int) -> tuple[list, np.ndarray]:
    path = CV_DIR / "folds.csv"
    if not path.is_file():
        raise FileNotFoundError(
            "Install the optional CV bundle with python setup_assets.py --cv"
        )
    fields = (*PAIR_FIELDS, "label", "fold", "logit_antagonism", "logit_synergy")
    rows = read_rows(path, fields)
    truth = labels(rows)
    indices = features.indices(rows)
    folds = np.array([int(row["fold"]) for row in rows])
    if np.unique(folds, return_counts=True)[1].tolist() != [
        390,
        390,
        390,
        389,
        389,
    ] or set(folds) != set(range(5)):
        raise ValueError("Unexpected fold IDs or counts in folds.csv")
    reference = np.array(
        [[r["logit_antagonism"], r["logit_synergy"]] for r in rows], dtype=np.float32
    )
    logits = np.empty_like(reference)
    per_fold = []
    for fold in range(5):
        mask = folds == fold
        model = load_model(CV_DIR / f"fold_{fold}.safetensors", device)
        logits[mask] = predict_logits(model, features, indices[mask], batch_size)
        values = metrics(truth[mask], logits[mask].argmax(1))
        per_fold.append(values)
        report(f"Fold {fold} (n={mask.sum()})", values)
        compare(logits[mask], reference[mask], tolerance=1e-4)
    report("Five-fold mean", np.mean(per_fold, axis=0))
    return rows, probabilities(logits)


def score_archive(path: Path) -> None:
    """Recompute metrics from stored predictions without loading a model."""
    rows = read_rows(path, ("label", *SCORE_FIELDS))
    truth = labels(rows)
    scores = np.array([[r[k] for k in SCORE_FIELDS] for r in rows], dtype=np.float64)
    if not ((scores >= 0) & (scores <= 1)).all() or not np.allclose(scores.sum(1), 1):
        raise ValueError("Expected two probabilities that sum to one per row")
    pred = scores.argmax(1)
    if "fold" not in rows[0]:
        report(f"Stored scores (n={len(rows)})", metrics(truth, pred))
        return
    folds = np.array([int(row["fold"]) for row in rows])
    values = [metrics(truth[folds == i], pred[folds == i]) for i in np.unique(folds)]
    report(f"Stored scores ({len(values)}-fold mean)", np.mean(values, axis=0))


def evaluate(args: argparse.Namespace) -> None:
    if args.input is None and (args.model != MODEL or args.features != FEATURES):
        raise ValueError(
            "Custom weights or features require --input with labelled pairs"
        )
    if args.scores:
        if args.output:
            raise ValueError(
                "--scores reads existing predictions and does not take --output"
            )
        score_archive(args.scores)
        return
    source = CV_DIR / "folds.csv" if args.cv else args.input or EXAMPLE
    if args.output:
        check_output(args.output, source, EXPECTED, args.model, args.features)
    device = select_device(args)
    features = Features.load(args.features)
    if args.cv:
        rows, scores = replay(features, device, args.batch_size)
    else:
        fields = (*PAIR_FIELDS, "label") if args.input else PAIR_FIELDS
        rows = read_rows(source, fields)
        truth = labels(rows) if args.input else None
        indices = features.indices(rows)
        model = load_model(args.model, device)
        scores = probabilities(
            predict_logits(model, features, indices, args.batch_size)
        )
        if truth is not None:
            report(f"Input (n={len(rows)})", metrics(truth, scores.argmax(1)))
        else:
            expected = read_rows(EXPECTED, (*PAIR_FIELDS, *SCORE_FIELDS))
            if not np.array_equal(indices, features.indices(expected)):
                raise ValueError("Example pairs differ from the reference")
            reference = np.array(
                [[r[k] for k in SCORE_FIELDS] for r in expected], dtype=np.float32
            )
            compare(scores, reference, tolerance=1e-5)
            print(f"Example check passed ({len(rows)} rows).")
    if args.output:
        save_predictions(args.output, rows, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", type=Path, help="CSV with drug1,drug2,strain,label")
    mode.add_argument(
        "--scores", type=Path, help="Evaluate stored probabilities without inference"
    )
    mode.add_argument(
        "--cv",
        action="store_true",
        help="Evaluate the symmetric Transformer across five folds",
    )
    parser.add_argument(
        "--output", type=Path, help="Optional CSV with per-row predictions"
    )
    add_options(parser)
    try:
        evaluate(parser.parse_args())
    except ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

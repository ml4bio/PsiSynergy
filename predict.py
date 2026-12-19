"""Predict antagonism and synergy for pairs with precomputed features."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file

from data_processing import ASSETS, CLASSES, ROOT, SCORE_FIELDS, Features, read_rows
from Net.model import ComboSynergyNet

MODEL = ASSETS / "inference" / "model.safetensors"
FEATURES = ASSETS / "inference" / "features.npz"
ERRORS = (OSError, ValueError, RuntimeError, SafetensorError, csv.Error)


def load_model(path: Path, device: str) -> ComboSynergyNet:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Install the corresponding model bundle first."
        )
    model = ComboSynergyNet()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def predict_logits(
    model: ComboSynergyNet,
    features: Features,
    indices: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Group by strain to reuse encoder outputs, then restore CSV order."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if model.training:
        raise ValueError("Call model.eval() before prediction")
    device = next(model.parameters()).device
    logits = np.empty((len(indices), 2), dtype=np.float32)
    for strain in np.unique(indices[:, 2]):
        positions = np.flatnonzero(indices[:, 2] == strain)
        evo = torch.from_numpy(features.evo[strain : strain + 1]).to(device)
        kmer = torch.from_numpy(features.kmer[strain : strain + 1]).to(device)
        context = model.encode_strain(evo, kmer)
        # Score each unordered pair once, including when duplicates span batches.
        unique, inverse = np.unique(
            np.sort(indices[positions, :2], axis=1), axis=0, return_inverse=True
        )
        scores = np.empty((len(unique), 2), dtype=np.float32)
        for start in range(0, len(unique), batch_size):
            batch = unique[start : start + batch_size]
            inputs = features.kpgt[batch].reshape(len(batch), -1)
            pairs = model.drug_enc(torch.from_numpy(inputs).to(device))
            scores[start : start + len(batch)] = (
                model.classify(pairs[None], *context)[0].cpu().numpy()
            )
        logits[positions] = scores[inverse.reshape(-1)]
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits. Check features and weights.")
    return logits


def probabilities(logits: np.ndarray) -> np.ndarray:
    return torch.from_numpy(logits).softmax(dim=1).numpy()


def save_predictions(path: Path, rows: list[dict], scores: np.ndarray) -> None:
    columns = (*SCORE_FIELDS, "prediction")
    if set(columns).intersection(rows[0]):
        raise ValueError(f"Input uses reserved output columns: {', '.join(columns)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "predictions.csv"
        with staged.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, [*rows[0], *columns], lineterminator="\n")
            writer.writeheader()
            for row, score in zip(rows, scores, strict=True):
                writer.writerow(
                    {
                        **row,
                        "p_antagonism": f"{score[0]:.8f}",
                        "p_synergy": f"{score[1]:.8f}",
                        "prediction": CLASSES[int(score.argmax())],
                    }
                )
        staged.replace(path)
    print(f"Wrote {len(rows)} predictions to {path}")


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model", type=Path, default=MODEL, help="Binary .safetensors checkpoint"
    )
    parser.add_argument(
        "--features", type=Path, default=FEATURES, help="Named feature table (.npz)"
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--batch-size", type=int, default=256, help="Pairs per batch within each strain"
    )


def select_device(args: argparse.Namespace) -> str:
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    if args.device != "cpu" and torch.cuda.is_available():
        return "cuda"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return "cpu"


def check_output(path: Path, *inputs: Path) -> None:
    if path.suffix.lower() != ".csv":
        raise ValueError("--output must be a CSV file")
    if any(path.resolve() == source.resolve() for source in inputs):
        raise ValueError("Output must differ from the input files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "examples" / "pairs.csv")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    add_options(parser)
    args = parser.parse_args()
    try:
        check_output(args.output, args.input, args.features, args.model)
        device = select_device(args)
        rows = read_rows(args.input)
        features = Features.load(args.features)
        indices = features.indices(rows)
        model = load_model(args.model, device)
        logits = predict_logits(model, features, indices, args.batch_size)
        save_predictions(args.output, rows, probabilities(logits))
    except ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

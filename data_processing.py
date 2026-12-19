"""Read and validate named features and pair tables for PsiSynergy."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Net.model import (
    DRUG_FEATURE_DIM,
    EVO_FEATURE_DIM,
    EVO_TOKEN_COUNT,
    KMER_FEATURE_DIM,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
CLASSES = ("antagonism", "synergy")
PAIR_FIELDS = ("drug1", "drug2", "strain")
SCORE_FIELDS = ("p_antagonism", "p_synergy")


def _names(values: np.ndarray, key: str) -> dict[str, int]:
    if values.ndim != 1 or not values.size or values.dtype.kind != "U":
        raise ValueError(f"{key} must be a nonempty vector of Unicode strings")
    names = values.tolist()
    if any(not name or name != name.strip() for name in names):
        raise ValueError(f"{key} contains empty or untrimmed identifiers")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate identifier in {key}")
    return {name: i for i, name in enumerate(names)}


def _matrix(values: np.ndarray, key: str, shape: tuple[int, ...]) -> np.ndarray:
    if values.shape != shape or values.dtype.kind not in "fiu":
        raise ValueError(
            f"{key} must be numeric with shape {shape}, got {values.shape}"
        )
    array = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{key} contains non-finite values")
    return array


@dataclass(frozen=True)
class Features:
    drugs: dict[str, int]
    strains: dict[str, int]
    kpgt: np.ndarray
    evo: np.ndarray
    kmer: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "Features":
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Install the inference bundle first."
            )
        if path.suffix != ".npz":
            raise ValueError("Expected a .npz feature archive")
        with np.load(path, allow_pickle=False) as data:
            missing = {"drug_names", "strain_names", "kpgt", "evo", "kmer"} - set(data)
            if missing:
                raise ValueError(
                    f"Missing feature arrays: {', '.join(sorted(missing))}"
                )
            drugs = _names(data["drug_names"], "drug_names")
            strains = _names(data["strain_names"], "strain_names")
            return cls(
                drugs,
                strains,
                _matrix(data["kpgt"], "kpgt", (len(drugs), DRUG_FEATURE_DIM)),
                _matrix(
                    data["evo"], "evo", (len(strains), EVO_TOKEN_COUNT, EVO_FEATURE_DIM)
                ),
                _matrix(data["kmer"], "kmer", (len(strains), KMER_FEATURE_DIM)),
            )

    def indices(self, rows: list[dict]) -> np.ndarray:
        result = np.empty((len(rows), 3), dtype=np.int64)
        for i, row in enumerate(rows):
            for j, field in enumerate(PAIR_FIELDS):
                lookup = self.strains if field == "strain" else self.drugs
                name = row[field]
                if name not in lookup:
                    raise ValueError(f"Data row {i + 1}: unknown {field} {name!r}")
                result[i, j] = lookup[name]
        return result


def read_rows(path: Path, required=PAIR_FIELDS) -> list[dict[str, str]]:
    """Preserve input columns, order and repeated pairs."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if not all(fields) or len(fields) != len(set(fields)):
            raise ValueError("CSV headers must be unique and nonempty")
        missing = [key for key in required if key not in fields]
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(missing)}")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Line {reader.line_num}: wrong number of columns")
            for key in required:
                row[key] = row[key].strip()
                if not row[key]:
                    raise ValueError(f"Line {reader.line_num}: empty {key}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return rows


def labels(rows: list[dict]) -> np.ndarray:
    mapping = {"0": 0, "1": 1, "antagonism": 0, "synergy": 1}
    values = []
    for i, row in enumerate(rows, 1):
        key = row["label"].lower()
        if key not in mapping:
            raise ValueError(f"Data row {i}: expected antagonism (0) or synergy (1)")
        values.append(mapping[key])
    return np.array(values, dtype=np.int64)

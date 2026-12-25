"""Build a PsiSynergy feature bundle from SMILES and genome FASTA files.

Drugs come from a CSV with `name` and `smiles`. Strains come from a CSV with
`name`, `genome` and `orfs`: the genome FASTA is counted into k-mers and the
ORF FASTA is scored with Evo. Either side may instead be copied from an
existing bundle, so a new drug table can reuse the published strain features.

    python encode_features.py --drugs my_drugs.csv --reuse-strains assets/inference/features.npz
"""

import argparse
from pathlib import Path

import numpy as np

from Net.model import DRUG_FEATURE_DIM, EVO_FEATURE_DIM, EVO_TOKEN_COUNT, KMER_FEATURE_DIM
from data_processing import read_rows
from encode import kmer

ROOT = Path(__file__).resolve().parent


def drug_table(path: Path, kpgt_root: Path, checkpoint: Path, device: str):
    from encode import drugs

    rows = read_rows(path, required=("name", "smiles"))
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate drug name")
    print(f"Encoding {len(names)} molecules with KPGT")
    return names, drugs.embed([r["smiles"] for r in rows], kpgt_root, checkpoint, device)


def strain_table(path: Path, device: str):
    from encode import genome

    rows = read_rows(path, required=("name", "genome", "orfs"))
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate strain name")
    evo = np.empty((len(rows), EVO_TOKEN_COUNT, EVO_FEATURE_DIM), dtype=np.float32)
    counts = np.empty((len(rows), KMER_FEATURE_DIM), dtype=np.float32)
    for i, row in enumerate(rows):
        print(f"[{i + 1}/{len(rows)}] {row['name']}: counting k-mers")
        counts[i] = kmer.from_genome(Path(row["genome"]))
        print(f"[{i + 1}/{len(rows)}] {row['name']}: scoring ORFs with Evo")
        evo[i] = genome.from_fasta(Path(row["orfs"]), device=device)
    return names, evo, counts


def borrow(path: Path, keys: tuple[str, ...]) -> tuple:
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[key] for key in keys)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drugs", type=Path, help="CSV with name and smiles")
    parser.add_argument("--strains", type=Path, help="CSV with name, genome and orfs")
    parser.add_argument("--reuse-drugs", type=Path, help="Copy drugs from this bundle")
    parser.add_argument("--reuse-strains", type=Path, help="Copy strains from this bundle")
    parser.add_argument("--kpgt-root", type=Path, help="KPGT checkout")
    parser.add_argument("--kpgt-checkpoint", type=Path, help="KPGT base model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("features.npz"))
    args = parser.parse_args()

    if bool(args.drugs) == bool(args.reuse_drugs):
        parser.error("Give exactly one of --drugs or --reuse-drugs")
    if bool(args.strains) == bool(args.reuse_strains):
        parser.error("Give exactly one of --strains or --reuse-strains")

    if args.drugs:
        if not (args.kpgt_root and args.kpgt_checkpoint):
            parser.error("--drugs needs --kpgt-root and --kpgt-checkpoint")
        names, kpgt = drug_table(args.drugs, args.kpgt_root, args.kpgt_checkpoint, args.device)
        drug_names = np.array(names, dtype=np.str_)
    else:
        drug_names, kpgt = borrow(args.reuse_drugs, ("drug_names", "kpgt"))

    if args.strains:
        names, evo, counts = strain_table(args.strains, args.device)
        strain_names = np.array(names, dtype=np.str_)
    else:
        strain_names, evo, counts = borrow(args.reuse_strains, ("strain_names", "evo", "kmer"))

    for array, shape, label in (
        (kpgt, (len(drug_names), DRUG_FEATURE_DIM), "kpgt"),
        (evo, (len(strain_names), EVO_TOKEN_COUNT, EVO_FEATURE_DIM), "evo"),
        (counts, (len(strain_names), KMER_FEATURE_DIM), "kmer"),
    ):
        if array.shape != shape:
            raise ValueError(f"{label} has shape {array.shape}, expected {shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        drug_names=drug_names,
        kpgt=np.asarray(kpgt, dtype=np.float32),
        strain_names=strain_names,
        evo=np.asarray(evo, dtype=np.float32),
        kmer=np.asarray(counts, dtype=np.float32),
    )
    print(f"Wrote {args.output} with {len(drug_names)} drugs and {len(strain_names)} strains")


if __name__ == "__main__":
    main()

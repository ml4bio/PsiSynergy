# Supplying precomputed features

Use `--features` to select a NumPy `.npz` archive. Each drug and strain has one row, independent of the number of pairs. No pair embeddings are needed. The [default identifiers](identifiers.md) come from the bundled archive.

| Key | Shape | Content |
| --- | --- | --- |
| `drug_names` | `(D,)` | Unique drug IDs as NumPy Unicode strings |
| `kpgt` | `(D, 2304)` | KPGT base embeddings, in drug ID order |
| `strain_names` | `(S,)` | Unique strain IDs as NumPy Unicode strings |
| `evo` | `(S, 128, 4096)` | Evo token matrices, in strain ID order |
| `kmer` | `(S, 512)` | Raw k-mer counts in the original feature order, in strain ID order |

The loader checks dimensions, unique identifiers and finite values. It converts numeric arrays to float32. It cannot detect a permutation of the feature columns or a mismatch between an ID and its embedding. Use the same representation and preprocessing as the checkpoint. Object arrays and pickle files are unsupported.

## Example: substitute a drug table

Given a Unicode vector `drug_names.npy` and a matching matrix `kpgt.npy`, reuse the bundled strain features.

```python
import numpy as np

with np.load("assets/inference/features.npz", allow_pickle=False) as data:
    np.savez_compressed(
        "custom.npz",
        drug_names=np.load("drug_names.npy", allow_pickle=False),
        kpgt=np.load("kpgt.npy", allow_pickle=False),
        strain_names=data["strain_names"],
        evo=data["evo"],
        kmer=data["kmer"],
    )
```

```bash
python predict.py --features custom.npz --input pairs.csv --output outputs/custom.csv
```

Each `drug1` and `drug2` value in `pairs.csv` must match an entry in the replacement table. To use a different compatible checkpoint, add `--model path/to/model.safetensors`. The loader requires the complete binary Transformer state dictionary.

## Building a bundle from raw inputs

`encode_features.py` writes an archive with the layout above. Each side can be
computed or copied from an existing bundle.

```bash
# New compounds against the six published strains
python encode_features.py --drugs my_drugs.csv \
    --kpgt-root /path/to/KPGT --kpgt-checkpoint /path/to/base.pth \
    --reuse-strains assets/inference/features.npz --output custom.npz

# A new strain alongside the published drugs
python encode_features.py --reuse-drugs assets/inference/features.npz \
    --strains my_strains.csv --output custom.npz
```

`my_drugs.csv` has `name` and `smiles`. `my_strains.csv` has `name`, `genome`
and `orfs`, naming a genome FASTA and a FASTA of predicted ORFs.

| Feature | How it is computed | Cost |
| --- | --- | --- |
| `kmer` | Canonical 5-mer counts over the genome. A k-mer and its reverse complement share one column; positions outside A, C, G and T are skipped. | Seconds |
| `evo` | Every ORF is truncated to 2,500 bases and scored with Evo 1 8k. The 128 ORFs with the highest mean log-probability are embedded and mean-pooled over position. | GPU-hours per strain |
| `kpgt` | RDKit canonical SMILES, then the KPGT base model. | Minutes |

Evo and KPGT are not installed by `environment.yml`. Install
[evo-model](https://github.com/evo-design/evo) for strains and check out
[KPGT](https://github.com/lihan97/KPGT) for drugs.

KPGT's own dependencies are particular, and a current environment needs three
adjustments, all confirmed against a clean install:

- **DGL 1.x, not 2.x.** DGL 2 loads a `graphbolt` shared library built for one
  exact PyTorch version, and the generic wheel does not carry it. `dgl==1.1.3`
  has no such dependency.
- **`torchdata==0.7.1`.** DGL imports `torchdata.datapipes`, which later
  releases removed.
- **SciPy below 1.11, or a shim.** KPGT's descriptor normalization refers to
  `scipy.stats.gilbrat`, which SciPy renamed to `gibrat`. On a newer SciPy,
  set `scipy.stats.gilbrat = scipy.stats.gibrat` before importing KPGT.

`dgllife` and `pandas_flavor` are also required and are not listed by KPGT.

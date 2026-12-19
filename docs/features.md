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

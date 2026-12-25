# PsiSynergy

Inference and evaluation code for *Genome-informed discovery of drug synergies against multidrug-resistant clinical pathogens* (submitted).

PsiSynergy uses a [symmetric Transformer](Net/model.py) to predict **antagonism** or **synergy** for a drug pair in a bacterial strain. Swapping the two drugs gives the same prediction.

## Quick start

Clone the repository and create a Python 3.11 environment. A CPU is sufficient.

```bash
git clone https://github.com/ml4bio/PsiSynergy.git
cd PsiSynergy
conda env create -f environment.yml
conda activate psisynergy
```

Alternatively, run `python -m pip install -r requirements.txt` in an existing environment.

Download the weights and run the example. They come from [Junbos/PsiSynergy](https://huggingface.co/Junbos/PsiSynergy) on Hugging Face and cover [79 drugs and six strains](docs/identifiers.md).

```bash
python setup_assets.py
python predict.py
python test.py
```

For files already on disk, use `python setup_assets.py --from-dir /path/to/files`.

## Predict drug interactions

Use a CSV with the columns `drug1`, `drug2` and `strain`. The default [example](examples/pairs.csv) includes a reversed pair to check order invariance.

```csv
drug1,drug2,strain
Amoxicillin,Oxacillin,E. coli BW25113
Tobramycin,Tigecycline,E. coli BW25113
Amikacin,Cefotaxime,E. coli iAi1
Oxacillin,Amoxicillin,E. coli BW25113
```

```bash
python predict.py --input examples/pairs.csv --output outputs/predictions.csv --device cpu
```

The output keeps the input rows and adds `p_antagonism`, `p_synergy` and `prediction`. See [expected output](examples/expected.csv).

Names are case-sensitive. To score other drugs or strains, build a feature bundle with `encode_features.py`, or [supply one you already have](docs/features.md).

```bash
python encode_features.py --drugs my_drugs.csv \
    --kpgt-root /path/to/KPGT --kpgt-checkpoint /path/to/base.pth \
    --reuse-strains assets/inference/features.npz --output custom.npz
python predict.py --features custom.npz --input pairs.csv
```

Two checkpoints are released, both used in the compound-library screen. `model.safetensors` is trained with drug-swap augmentation and is the default; `model_noaug.safetensors` is trained without it. Select the second with `--model assets/inference/model_noaug.safetensors`.

By default, the program uses CUDA when available and otherwise runs on CPU. Use `--batch-size` to set the number of pairs processed together for each strain. See `python predict.py --help` for all options.

## Evaluate predictions

| Command | What it checks |
| --- | --- |
| `python test.py` | Compare the four example predictions with the expected scores. |
| `python test.py --input labelled.csv` | Evaluate new pairs with a `label` column containing `antagonism` (0) or `synergy` (1). |
| `python test.py --scores examples/held_out_drugs.csv` | Recompute metrics from archived scores without running inference. |
| `python test.py --cv` | Evaluate the symmetric Transformer across five folds. |

For five-fold evaluation, run `python setup_assets.py --cv` to add the fold checkpoints. Add `--output outputs/folds.csv` to the test command to save per-row predictions. See [evaluation protocols](docs/evaluation.md) for details.

## Model and data

The model applies a shared encoder to the two KPGT drug embeddings. Their sum, absolute difference and elementwise product form an order-independent representation. This representation queries the strain's Evo tokens by cross-attention. A classifier combines the result with the drug-pair representation and encoded k-mer counts.

The benchmark derives from Brochado *et al.*, *Species-specific activity of antibacterial drug combinations*, **Nature** 559, 259–263 (2018). Feature representations use KPGT (Li *et al.*, **Nature Communications** 14, 7568, 2023) and Evo (Nguyen *et al.*, **Science** 386, eado9336, 2024).

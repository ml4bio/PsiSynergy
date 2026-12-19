# Evaluating the symmetric Transformer

Precision, recall and F1 are macro-averages over antagonism and synergy. An undefined class ratio contributes zero. Accuracy is the fraction of correctly classified rows.

## Installation check

`python test.py` runs the inference checkpoint on four example rows and compares both scores with [reference predictions](../examples/expected.csv). The tolerance is 0.00001 per score and all predicted classes must agree. This check uses examples from the training collection.

## Your own data

```bash
python test.py --input labelled.csv --output outputs/evaluation.csv
```

Use the [prediction format](../README.md#predict-drug-interactions) plus a `label` column. The binary labels are 0 for antagonism and 1 for synergy. In the original three-category data, antagonism was 0 and synergy was 2. Exclude neutral rows **before** mapping synergy to 1.

The inference checkpoint was trained on 1,948 drug-pair–strain observations with both drug orientations. Use independent data to estimate performance on new samples.

## Five-fold evaluation

```bash
python setup_assets.py --cv
python test.py --cv --output outputs/folds.csv
```

The CV archive contains five checkpoints of the same symmetric Transformer and `folds.csv`. The split used stratified five-fold sampling of triplets with shuffling and seed 0. Training used both drug orientations. Each evaluation row appears once. The same drug or strain may occur in multiple folds.

The test selects the checkpoint by `fold` and compares predictions with the saved logits. The mean gives each fold equal weight. Fold accuracy was used for checkpoint selection.

| Reference run | Rows | Precision | Recall | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformer, five-fold mean | 1,948 | 0.889516 | 0.888935 | 0.888880 | 0.889115 |
| Leave-drug-out, archived predictions | 146 | 0.797303 | 0.780543 | 0.782268 | 0.787671 |

## Leave-drug-out scores

```bash
python test.py --scores examples/held_out_drugs.csv
```

This command recomputes metrics from the 146 labels and saved Transformer scores. The split-specific checkpoint was selected using evaluation accuracy. Only the scores are included for this split.

"""KPGT drug embeddings from SMILES.

Follows the procedure that produced the bundled drug table. Each molecule
contributes three inputs: a KPGT graph, a 512-bit RDKit topological
fingerprint and the normalized RDKit 2D descriptors. `generate_fps` returns
one 2304-dimensional vector per molecule.

KPGT needs DGL and its own pretrained checkpoint, neither of which the
inference environment installs. Point `--kpgt-root` at a checkout of
https://github.com/lihan97/KPGT and `--kpgt-checkpoint` at `pretrained/base/base.pth`.
See docs/features.md for the DGL, torchdata and SciPy versions KPGT needs.
"""

from collections.abc import Sequence
from pathlib import Path
import sys

import numpy as np

from Net.model import DRUG_FEATURE_DIM

MAX_PATH_LENGTH = 5
VIRTUAL_NODES = 2
FINGERPRINT_BITS = 512


def canonical_smiles(smiles: str) -> str:
    """RDKit canonical SMILES, as used when the bundled features were built."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.warning")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    return Chem.MolToSmiles(molecule)


def fingerprints(molecules: Sequence[str]) -> np.ndarray:
    """512-bit RDKit topological fingerprints, paths of length 1 to 7."""
    from rdkit import Chem

    rows = []
    for smiles in molecules:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"RDKit could not parse {smiles!r}")
        rows.append(
            list(
                Chem.RDKFingerprint(
                    molecule, minPath=1, maxPath=7, fpSize=FINGERPRINT_BITS
                )
            )
        )
    return np.asarray(rows, dtype=np.float32)


def descriptors(molecules: Sequence[str], generator) -> np.ndarray:
    """Normalized RDKit 2D descriptors, with missing values set to zero.

    The generator returns a validity flag first, which KPGT drops.
    """
    rows = [generator.process(smiles) for smiles in molecules]
    values = np.asarray(rows, dtype=object)[:, 1:].astype(np.float32)
    return np.where(np.isnan(values), 0.0, values).astype(np.float32, copy=False)


class _Dataset:
    """The ordered tuples `Collator_tune` expects."""

    def __init__(self, smiles, graphs, ecfp, md, labels):
        self.rows = list(zip(smiles, graphs, ecfp, md, labels))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def load_model(kpgt_root: Path, checkpoint: Path, device: str):
    """Build the LiGhT base model and load the pretrained weights."""
    import torch

    root = Path(kpgt_root).resolve()
    if not (root / "src").is_dir():
        raise FileNotFoundError(f"{root} does not look like a KPGT checkout")
    for entry in (str(root), str(root / "src")):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    from src.data.featurizer import N_ATOM_TYPES, N_BOND_TYPES, Vocab
    from src.model.light import LiGhTPredictor as LiGhT
    from src.model_config import config_dict

    config = config_dict["base"]
    vocab = Vocab(N_ATOM_TYPES, N_BOND_TYPES)
    model = LiGhT(
        d_node_feats=config["d_node_feats"],
        d_edge_feats=config["d_edge_feats"],
        d_g_feats=config["d_g_feats"],
        d_hpath_ratio=config["d_hpath_ratio"],
        n_mol_layers=config["n_mol_layers"],
        path_length=config["path_length"],
        n_heads=config["n_heads"],
        n_ffn_dense_layers=config["n_ffn_dense_layers"],
        input_drop=0,
        attn_drop=0,
        feat_drop=0,
        n_node_types=vocab.vocab_size,
    ).to(device)
    state = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    model.eval()
    return model


def embed(
    smiles: Sequence[str],
    kpgt_root: Path,
    checkpoint: Path,
    device: str = "cuda:0",
    batch_size: int = 32,
) -> np.ndarray:
    """Encode molecules into the `(N, 2304)` table the model expects."""
    import torch
    from torch.utils.data import DataLoader

    model = load_model(kpgt_root, checkpoint, device)

    from src.data.collator import Collator_tune
    from src.data.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
    from src.data.featurizer import smiles_to_graph_tune

    molecules = [canonical_smiles(s) for s in smiles]
    graphs = [
        smiles_to_graph_tune(
            s, max_length=MAX_PATH_LENGTH, n_virtual_nodes=VIRTUAL_NODES
        )
        for s in molecules
    ]
    if any(graph is None for graph in graphs):
        bad = [s for s, g in zip(molecules, graphs) if g is None]
        raise ValueError(f"KPGT could not build graphs for: {bad[:5]}")

    ecfp = fingerprints(molecules)
    md = descriptors(molecules, RDKit2DNormalized())
    if not np.isfinite(ecfp).all() or not np.isfinite(md).all():
        raise ValueError("Non-finite KPGT preprocessing features")

    dataset = _Dataset(
        molecules,
        graphs,
        torch.from_numpy(ecfp),
        torch.from_numpy(md),
        torch.zeros((len(molecules), 1), dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=Collator_tune(MAX_PATH_LENGTH),
    )

    rows = np.empty((len(molecules), DRUG_FEATURE_DIM), dtype=np.float32)
    offset = 0
    with torch.no_grad():
        for _, graph, batch_ecfp, batch_md, _ in loader:
            # generate_fps strips virtual nodes in place, so each graph may be
            # passed exactly once. Do not reuse a batch for a warm-up call.
            features = model.generate_fps(
                graph.to(device), batch_ecfp.to(device), batch_md.to(device)
            )
            batch = features.detach().cpu().numpy().astype(np.float32, copy=False)
            if batch.ndim != 2 or batch.shape[1] != DRUG_FEATURE_DIM:
                raise RuntimeError(f"KPGT returned shape {batch.shape}")
            rows[offset : offset + len(batch)] = batch
            offset += len(batch)
    if offset != len(molecules):
        raise RuntimeError(f"KPGT produced {offset} of {len(molecules)} rows")
    return rows

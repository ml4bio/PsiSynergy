"""Evo strain features: the 128 most confidently modelled ORFs, mean pooled.

Reproduces the procedure used for the bundled strain features. Every ORF is
scored with Evo, the ORFs are ranked by the mean log-probability Evo assigns
to them, and the top 128 are embedded and pooled over sequence position.

Evo is a 7B-parameter model and a bacterial genome has thousands of ORFs, so
this takes GPU-hours per strain. The bundled archive already covers the six
strains in the paper; this module is for adding a new one.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from Net.model import EVO_FEATURE_DIM, EVO_TOKEN_COUNT

MODEL_NAME = "evo-1-8k-base"
MAX_BASES = 2500


def load_evo(name: str = MODEL_NAME, device: str = "cuda:0"):
    """Load Evo. Requires the `evo-model` package and a GPU."""
    import torch  # noqa: F401
    from evo import Evo

    bundle = Evo(name)
    model, tokenizer = bundle.model, bundle.tokenizer
    model.to(device)
    model.eval()
    return model, tokenizer


def _identity_unembed():
    """A drop-in for Evo's unembedding layer that returns hidden states.

    Built here rather than at import time so the module loads without torch,
    and as an nn.Module so assigning it keeps Evo's submodule structure.
    """
    from torch import nn

    class Identity(nn.Module):
        def unembed(self, hidden):
            return hidden

        def forward(self, hidden):
            return hidden

    return Identity()


def _tokens(tokenizer, sequence: str, device: str):
    import torch

    ids = tokenizer.tokenize(sequence[:MAX_BASES])
    return torch.tensor(ids, dtype=torch.int, device=device).unsqueeze(0)


def mean_log_probability(model, tokenizer, sequence: str, device: str) -> float:
    """Average log-probability Evo assigns to the sequence's own bases."""
    import torch

    ids = _tokens(tokenizer, sequence, device)
    with torch.inference_mode():
        logits, _ = model(ids)
    # Upcast before the softmax: Evo runs in reduced precision and the
    # per-position log-probabilities are small.
    logprobs = torch.log_softmax(logits.float(), dim=-1)[:, :-1]
    targets = ids[:, 1:].long()
    if logprobs.shape[1] != targets.shape[1]:
        raise ValueError(
            f"Evo returned {logprobs.shape[1]} predictions for {targets.shape[1]} tokens"
        )
    return float(logprobs.gather(2, targets.unsqueeze(-1)).squeeze(-1).mean())


def embed(model, tokenizer, sequence: str, device: str) -> np.ndarray:
    """Mean-pool Evo's hidden states over the sequence, giving one vector."""
    import torch

    original, model.unembed = model.unembed, _identity_unembed()
    try:
        with torch.inference_mode():
            hidden, _ = model(_tokens(tokenizer, sequence, device))
    finally:
        model.unembed = original
    pooled = hidden.float().mean(dim=1).squeeze(0).cpu().numpy()
    if pooled.shape != (EVO_FEATURE_DIM,):
        raise ValueError(f"Evo returned {pooled.shape}, expected ({EVO_FEATURE_DIM},)")
    return pooled


def select_top(scores: Sequence[float], count: int = EVO_TOKEN_COUNT) -> list[int]:
    """Indices of the highest-scoring ORFs, best first."""
    if len(scores) < count:
        raise ValueError(f"Need at least {count} ORFs, got {len(scores)}")
    return np.argsort(np.asarray(scores, dtype=np.float64))[::-1][:count].tolist()


def from_orfs(
    orfs: Iterable[tuple[str, str]],
    model,
    tokenizer,
    device: str = "cuda:0",
    count: int = EVO_TOKEN_COUNT,
    progress=None,
) -> np.ndarray:
    """Build one strain's `(128, 4096)` matrix from its ORF sequences."""
    sequences = [sequence for _, sequence in orfs]
    scores = []
    for i, sequence in enumerate(sequences):
        scores.append(mean_log_probability(model, tokenizer, sequence, device))
        if progress is not None:
            progress("score", i + 1, len(sequences))

    chosen = select_top(scores, count)
    rows = np.empty((count, EVO_FEATURE_DIM), dtype=np.float32)
    for i, index in enumerate(chosen):
        rows[i] = embed(model, tokenizer, sequences[index], device)
        if progress is not None:
            progress("embed", i + 1, count)
    return rows


def from_fasta(path: Path, device: str = "cuda:0", progress=None) -> np.ndarray:
    """Build one strain's matrix from a FASTA of predicted ORFs."""
    from encode.kmer import read_fasta

    model, tokenizer = load_evo(device=device)
    return from_orfs(read_fasta(path), model, tokenizer, device, progress=progress)

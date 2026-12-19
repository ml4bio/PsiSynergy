"""Inference architecture for the binary PsiSynergy Transformer."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DRUG_FEATURE_DIM = 2304
EVO_TOKEN_COUNT = 128
EVO_FEATURE_DIM = 4096
KMER_FEATURE_DIM = 512
NUM_CLASSES = 2


class MLP(nn.Module):
    """Feed-forward block with optional input and hidden normalization."""

    def __init__(
        self,
        dims: Sequence[int],
        act: type[nn.Module] = nn.ReLU,
        dropout: float = 0.1,
        layernorm: bool = False,
        residual: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        self.residual = residual and dims[0] == dims[-1]
        self.ln_in = nn.LayerNorm(dims[0]) if layernorm else None
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                if layernorm:
                    layers.append(nn.LayerNorm(dims[index + 1]))
                layers.extend((act(), nn.Dropout(dropout)))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        if self.ln_in is not None:
            inputs = self.ln_in(inputs)
        outputs = self.net(inputs)
        if self.residual:
            outputs = outputs + inputs
        return outputs


class AttentionPoolWithWeights(nn.Module):
    """Attention pool retained to exactly match the saved parameter names."""

    def __init__(self, d_in: int, d_hid: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.Tanh(),
            nn.Linear(d_hid, 1),
        )

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.score(inputs).squeeze(-1)
        attention = torch.softmax(logits, dim=1)
        pooled = (inputs * attention.unsqueeze(-1)).sum(dim=1)
        return pooled, attention


class DrugPairEncoder(nn.Module):
    """Shared drug encoder followed by order-invariant pair fusion."""

    def __init__(
        self,
        d_in: int,
        d_hidden: int = 512,
        d_out: int = 256,
        dropout: float = 0.1,
        noise_std: float = 0.02,
        enc_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.enc = MLP([d_in, d_hidden, d_hidden], dropout=dropout, layernorm=True)
        self.post = MLP([3 * d_hidden, d_out], dropout=dropout, layernorm=True)
        self.noise_std = noise_std
        self.enc_dropout = enc_dropout

    def combine(self, left: Tensor, right: Tensor) -> Tensor:
        if self.training and self.noise_std > 0:
            left = left + self.noise_std * torch.randn_like(left)
            right = right + self.noise_std * torch.randn_like(right)
            left = F.dropout(left, p=self.enc_dropout, training=True)
            right = F.dropout(right, p=self.enc_dropout, training=True)
        symmetric = torch.cat(
            [left + right, torch.abs(left - right), left * right], dim=-1
        )
        return self.post(symmetric)

    def forward(self, drug_pair: Tensor) -> Tensor:
        feature_dim = drug_pair.shape[1] // 2
        left = self.enc(drug_pair[:, :feature_dim])
        right = self.enc(drug_pair[:, feature_dim:])
        return self.combine(left, right)


class ORFSetEncoder(nn.Module):
    """Fixed-length evolutionary-token encoder from the trained model."""

    def __init__(
        self,
        d_orf_in: int = EVO_FEATURE_DIM,
        d_proj: int = 512,
        n_layers: int = 2,
        n_heads: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_orf_in, d_proj), nn.ReLU(), nn.Dropout(dropout)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_proj,
            nhead=n_heads,
            dim_feedforward=4 * d_proj,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool = AttentionPoolWithWeights(d_proj, d_proj)

    def forward(self, evo_tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        tokens = self.proj(evo_tokens)
        tokens = self.enc(tokens)
        pooled, attention = self.pool(tokens)
        return pooled, tokens, attention


class ComboSynergyNet(nn.Module):
    """Fuse an unordered drug pair with strain-specific token and k-mer features."""

    def __init__(
        self,
        d_drug_in: int = DRUG_FEATURE_DIM,
        d_kmer_in: int = KMER_FEATURE_DIM,
        d_orf_in: int = EVO_FEATURE_DIM,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.drug_enc = DrugPairEncoder(
            d_in=d_drug_in, d_hidden=512, d_out=256, dropout=dropout
        )
        self.orf_enc = ORFSetEncoder(
            d_orf_in=d_orf_in,
            d_proj=512,
            n_layers=2,
            n_heads=2,
            dropout=dropout,
        )
        self.kmer_enc = MLP([d_kmer_in, 512, 256], dropout=dropout, layernorm=True)
        self.q_proj = nn.Linear(256, 512)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=2,
            batch_first=True,
            dropout=0.1,
        )
        self.concat_fuse = MLP(
            [256 + 512 + 256, 1024, 512, 256],
            dropout=dropout,
            layernorm=True,
        )
        self.head = MLP([256, 256], dropout=dropout, layernorm=True)
        self.cls = nn.Linear(256, num_classes)

    def encode_strain(self, evo: Tensor, kmer: Tensor) -> tuple[Tensor, Tensor]:
        _, tokens, _ = self.orf_enc(evo)
        return F.normalize(tokens, dim=-1), self.kmer_enc(kmer)

    def classify(self, pairs: Tensor, tokens: Tensor, counts: Tensor) -> Tensor:
        """Each pair is an independent query. Shape: [strains, pairs, 256]."""
        query = F.normalize(self.q_proj(pairs), dim=-1)
        cross, _ = self.cross_attn(query, tokens, tokens, need_weights=False)
        features = counts[:, None, :].expand_as(pairs)
        shared = self.concat_fuse(torch.cat([pairs, cross, features], dim=-1))
        return self.cls(self.head(shared))

    def forward(self, evo: Tensor, kmer: Tensor, drug_pair: Tensor) -> Tensor:
        """Return two logits for each aligned (strain, drug pair) row."""
        pairs = self.drug_enc(drug_pair).unsqueeze(1)
        return self.classify(pairs, *self.encode_strain(evo, kmer)).squeeze(1)

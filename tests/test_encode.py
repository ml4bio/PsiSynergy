"""Exercise the feature builders that do not need Evo, KPGT or a GPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from encode import kmer
from encode.genome import select_top


class KmerTest(unittest.TestCase):
    def test_columns_are_canonical_and_sorted(self):
        columns = kmer.canonical_kmers()
        self.assertEqual(len(columns), 512)
        self.assertEqual(columns, sorted(columns))
        self.assertTrue(all(len(c) == 5 for c in columns))
        present = set(columns)
        pairs = [c for c in columns if kmer.reverse_complement(c) in present]
        self.assertEqual(pairs, [])

    def test_counts_every_window(self):
        counts = kmer.count(["ACGTACGTAC"])
        self.assertEqual(counts.sum(), 6)

    def test_reverse_complement_gives_same_counts(self):
        forward = kmer.count(["ACGTTGCAAGGCTA"])
        reverse = kmer.count([kmer.reverse_complement("ACGTTGCAAGGCTA")])
        np.testing.assert_array_equal(forward, reverse)

    def test_skips_ambiguous_positions(self):
        self.assertEqual(kmer.count(["ACGTN"]).sum(), 0)
        self.assertEqual(kmer.count(["ACGTNACGTA"]).sum(), 1)

    def test_short_sequence_contributes_nothing(self):
        self.assertEqual(kmer.count(["ACGT"]).sum(), 0)

    def test_reads_multiline_fasta(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "genome.fa"
            path.write_text(">one desc\nACGT\nACGT\n>two\nTTTT\n")
            records = list(kmer.read_fasta(path))
        self.assertEqual(records, [("one", "ACGTACGT"), ("two", "TTTT")])

    def test_from_genome_matches_manual_count(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "genome.fa"
            path.write_text(">a\nACGTACGTAC\n>b\nGGGGGGGGGG\n")
            np.testing.assert_array_equal(
                kmer.from_genome(path), kmer.count(["ACGTACGTAC", "GGGGGGGGGG"])
            )


class SelectTopTest(unittest.TestCase):
    def test_returns_highest_first(self):
        self.assertEqual(select_top([0.1, 0.9, 0.5, 0.3], 3), [1, 2, 3])

    def test_rejects_too_few_orfs(self):
        with self.assertRaises(ValueError):
            select_top([0.1, 0.2], 3)


class FakeTokenizer:
    def tokenize(self, sequence):
        return [1] + [{"A": 0, "C": 1, "G": 2, "T": 3}[b] for b in sequence]


class FakeEvo:
    """Stands in for Evo: logits when unembedding, hidden states without it."""

    def __init__(self, vocab=4, hidden=4096):
        import torch

        self.torch, self.vocab, self.hidden = torch, vocab, hidden
        self.unembed = "original"
        self.calls = []

    def __call__(self, ids):
        torch = self.torch
        length = ids.shape[1]
        generator = torch.Generator().manual_seed(int(ids.sum()))
        states = torch.randn(1, length, self.hidden, generator=generator)
        if getattr(self.unembed, "unembed", None) is not None:
            self.calls.append("hidden")
            return states, None
        self.calls.append("logits")
        return states[:, :, : self.vocab], None


class EvoLogicTest(unittest.TestCase):
    def setUp(self):
        from encode import genome

        self.genome = genome
        self.model, self.tokenizer = FakeEvo(), FakeTokenizer()

    def test_log_probability_matches_reference_alignment(self):
        import torch

        ids = torch.tensor(self.tokenizer.tokenize("ACGT")).unsqueeze(0)
        logits, _ = self.model(ids)
        expected = (
            torch.log_softmax(logits.float(), dim=-1)[:, :-1]
            .gather(2, ids[:, 1:].unsqueeze(-1))
            .squeeze(-1)
            .mean()
        )
        got = self.genome.mean_log_probability(
            self.model, self.tokenizer, "ACGT", "cpu"
        )
        self.assertAlmostEqual(got, float(expected), places=5)

    def test_embed_pools_and_restores_unembed(self):
        vector = self.genome.embed(self.model, self.tokenizer, "ACGTACGT", "cpu")
        self.assertEqual(vector.shape, (4096,))
        self.assertEqual(self.model.unembed, "original")
        self.assertIn("hidden", self.model.calls)

    def test_embed_restores_unembed_after_failure(self):
        broken = FakeEvo(hidden=8)
        with self.assertRaises(ValueError):
            self.genome.embed(broken, self.tokenizer, "ACGT", "cpu")
        self.assertEqual(broken.unembed, "original")

    def test_from_orfs_ranks_then_embeds(self):
        orfs = [(f"orf{i}", "ACGT" * (i + 2)) for i in range(6)]
        scores = [
            self.genome.mean_log_probability(self.model, self.tokenizer, s, "cpu")
            for _, s in orfs
        ]
        matrix = self.genome.from_orfs(
            orfs, self.model, self.tokenizer, "cpu", count=3
        )
        self.assertEqual(matrix.shape, (3, 4096))
        best = self.genome.select_top(scores, 3)
        np.testing.assert_allclose(
            matrix[0],
            self.genome.embed(self.model, self.tokenizer, orfs[best[0]][1], "cpu"),
            rtol=1e-6,
        )

    def test_truncates_long_orfs(self):
        long_sequence = "ACGT" * 2000
        self.assertEqual(
            len(self.tokenizer.tokenize(long_sequence[: self.genome.MAX_BASES])),
            self.genome.MAX_BASES + 1,
        )

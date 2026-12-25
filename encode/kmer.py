"""Canonical 5-mer counts over a bacterial genome."""

from collections.abc import Iterable, Iterator
from itertools import product
from pathlib import Path

import numpy as np

K = 5
ALPHABET = "ACGT"
_COMPLEMENT = str.maketrans(ALPHABET, "TGCA")


def reverse_complement(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def canonical_kmers(k: int = K) -> list[str]:
    """The feature columns, in the order the trained model expects.

    A k-mer and its reverse complement share one column, named by whichever
    sorts first, and the columns are in lexicographic order.
    """
    every = ("".join(letters) for letters in product(ALPHABET, repeat=k))
    return sorted({min(kmer, reverse_complement(kmer)) for kmer in every})


def read_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (identifier, sequence) pairs, uppercased."""
    name, chunks = None, []
    with Path(path).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name, chunks = line[1:].split()[0] if len(line) > 1 else "", []
            else:
                chunks.append(line.upper())
    if name is not None:
        yield name, "".join(chunks)


def count(sequences: Iterable[str], k: int = K) -> np.ndarray:
    """Count canonical k-mers across the given sequences.

    Positions holding anything other than A, C, G or T are skipped, so an
    assembly with ambiguity codes contributes only its resolved positions.
    """
    columns = {kmer: i for i, kmer in enumerate(canonical_kmers(k))}
    counts = np.zeros(len(columns), dtype=np.int64)
    valid = set(ALPHABET)
    for sequence in sequences:
        for start in range(len(sequence) - k + 1):
            kmer = sequence[start : start + k]
            if not valid.issuperset(kmer):
                continue
            counts[columns[min(kmer, reverse_complement(kmer))]] += 1
    return counts


def from_genome(path: Path, k: int = K) -> np.ndarray:
    """Count canonical k-mers over every record of a genome FASTA."""
    return count((sequence for _, sequence in read_fasta(path)), k)

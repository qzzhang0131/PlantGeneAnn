"""Indexed FASTA access and bounded reads for consecutive inference windows."""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import pyfaidx

from .runtime import prepare_cached_fasta_index_path

logger = logging.getLogger("PlantGeneAnn.src.sequence_extractor")
WINDOWS_PER_READ = 64


class FastaManager:
    """Manage FASTA file access using pyfaidx for efficient random access."""

    def __init__(self, fasta_file: str, cache_path: Optional[str] = None):
        if not os.path.exists(fasta_file):
            raise FileNotFoundError(f"FASTA file not found: {fasta_file}")

        self.fasta_file = os.path.abspath(fasta_file)
        self._temporary_cache: Optional[tempfile.TemporaryDirectory] = None
        if cache_path is None:
            # Preserve the small public helper's backwards-compatible call
            # signature without ever falling back to an input-adjacent .fai.
            self._temporary_cache = tempfile.TemporaryDirectory(
                prefix="plantgeneann_faidx_"
            )
            cache_path = self._temporary_cache.name
        self.index_file = prepare_cached_fasta_index_path(
            self.fasta_file,
            cache_path,
        )
        self._faidx: Optional[pyfaidx.Fasta] = None

    @property
    def faidx(self) -> pyfaidx.Fasta:
        """Lazy loading of FASTA index."""
        if self._faidx is None:
            try:
                self._faidx = pyfaidx.Fasta(
                    self.fasta_file,
                    indexname=self.index_file,
                    one_based_attributes=False,
                )
                logger.debug(
                    "Loaded FASTA index for %s from %s",
                    self.fasta_file,
                    self.index_file,
                )
            except Exception as e:
                self.close()
                raise IOError(f"Failed to load FASTA file {self.fasta_file}: {e}")
        return self._faidx

    def get_chromosomes(self, min_length: int = 0) -> List[Tuple[str, int]]:
        """Get length-qualified genomic records in FASTA order without loading sequences.

        Reads reference lengths directly from the ``.fai`` index, avoiding
        the memory cost of loading full genomic-record sequences.
        """
        chromosomes: List[Tuple[str, int]] = []
        for chrom_name in self.faidx.keys():
            chrom_length = self.faidx.faidx.index[chrom_name].rlen
            if chrom_length >= min_length:
                chromosomes.append((chrom_name, chrom_length))

        logger.debug("Found %d sequences in FASTA file", len(chromosomes))
        return chromosomes

    def get_sequence(self, chrom_name: str, start: int = 0, end: Optional[int] = None) -> str:
        """Get sequence for a genomic record or a region within it.

        Args:
            chrom_name: Genomic-record identifier (legacy parameter name).
            start: Start position (0-based).
            end: End position (0-based, exclusive).
        """
        if chrom_name not in self.faidx:
            raise ValueError(f"Chromosome {chrom_name} not found in FASTA file")

        try:
            if end is None:
                end = self.faidx.faidx.index[chrom_name].rlen

            sequence = str(self.faidx[chrom_name][start:end])
            return sequence.upper()

        except Exception as e:
            raise IOError(f"Failed to get sequence for {chrom_name}[{start}:{end}]: {e}")

    def close(self):
        """Close the FASTA index."""
        if self._faidx is not None:
            self._faidx.close()
            self._faidx = None
        if self._temporary_cache is not None:
            self._temporary_cache.cleanup()
            self._temporary_cache = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_valid_chromosomes(
    fasta_file: str,
    min_length: int = 1000000,
    cache_path: Optional[str] = None,
) -> List[str]:
    """Get all length-qualified genomic-record IDs from a FASTA file.

    Record names do not influence inference eligibility. This deliberately
    includes primary chromosomes, scaffolds, unplaced contigs, alternate loci,
    haplotypes, and random records when their sequence length is sufficient.
    """
    with FastaManager(fasta_file, cache_path=cache_path) as fasta:
        return [name for name, _ in fasta.get_chromosomes(min_length)]


@dataclass(frozen=True)
class WindowBlock:
    chrom_id: str
    chrom_length: int
    chrom_index: int
    first_chrom_window: int
    first_global_window: int
    center_starts: Tuple[int, ...]
    sequence_start: int
    sequence: str


def iter_window_blocks(fasta, chrom_sequence_info, config) -> Iterator[WindowBlock]:
    """Read up to 64 consecutive windows from one record and one output chunk."""
    center = config.center_length
    flank = config.flank_length
    global_index = 0
    for chrom_index, (chrom_id, (length, num_windows)) in enumerate(chrom_sequence_info.items()):
        last_start = max(0, length - center)
        first = 0
        while first < num_windows:
            remaining_in_chunk = config.chunk_size - global_index % config.chunk_size
            size = min(WINDOWS_PER_READ, num_windows - first, remaining_in_chunk)
            # The final center is right-aligned. For records shorter than a
            # center it starts at zero and the writer later clips its end.
            starts = tuple(min(i * center, last_start) for i in range(first, first + size))
            start = max(0, starts[0] - flank)
            end = min(length, starts[-1] + center + flank)
            sequence = fasta.get_sequence(chrom_id, start, end)
            if len(sequence) != end - start:
                raise ValueError(f"Unexpected sequence length for {chrom_id}[{start}:{end}].")
            yield WindowBlock(
                chrom_id=chrom_id,
                chrom_length=length,
                chrom_index=chrom_index,
                first_chrom_window=first,
                first_global_window=global_index,
                center_starts=starts,
                sequence_start=start,
                sequence=sequence,
            )
            first += size
            global_index += size

"""Encode inference windows and write chunks consumable by Dataset.load_from_disk."""

import hashlib
import inspect
import logging
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
from datasets import Dataset
from datasets.utils.logging import disable_progress_bar
from tqdm import tqdm
from transformers import AutoTokenizer

from .constants import WINDOW_METADATA_SCHEMA
from .sequence_extractor import FastaManager, iter_window_blocks

logger = logging.getLogger("PlantGeneAnn.src.sequence_tokenizer")

# All three released PlantGeneAnn v2 checkpoints ship this character tokenizer.
# An edited/custom tokenizer still runs directly on the same in-memory windows.
_CADUCEUS_SOURCE_SHA256 = "78b34ea78052916f435760bdfbb840676b0364fdda22c6e844885495411eb200"


def _byte_table(tokenizer):
    if type(tokenizer).__name__ != "CaduceusTokenizer" or getattr(tokenizer, "do_lower_case", False):
        return None
    source_path = inspect.getsourcefile(type(tokenizer))
    if not source_path:
        return None
    try:
        source = Path(source_path).read_text(encoding="utf-8-sig")
    except OSError:
        return None
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != _CADUCEUS_SOURCE_SHA256:
        return None
    # Added tokens can match across bases. Only bracket-prefixed tokens are
    # safe here; blocks containing a bracket use the actual tokenizer below.
    if any(
        not token.startswith("[") or not 0 <= index <= 255
        for token, index in tokenizer.get_added_vocab().items()
    ):
        return None
    if tokenizer("ACGTNRY")["input_ids"] != [0, 7, 8, 9, 10, 11, 6, 6, 1]:
        return None
    ids = {
        "unknown": int(tokenizer.unk_token_id),
        "cls": int(tokenizer.cls_token_id),
        "sep": int(tokenizer.sep_token_id),
    }
    ids.update({base: int(tokenizer.convert_tokens_to_ids(base)) for base in "ACGTN"})
    if any(value < 0 or value > 255 for value in ids.values()):
        return None
    table = bytearray([ids["unknown"]]) * 256
    for base in "ACGTN":
        table[ord(base)] = ids[base]
    return bytes(table)


def _encode_block(block, config, tokenizer, table):
    """Return one fixed-length row per window, with CLS and SEP included."""
    length = config.sequence_length
    sequence = block.sequence  # FastaManager already normalizes case.
    use_bytes = (
        table is not None and sequence.isascii()
        and "[" not in sequence and "\t" not in sequence
    )
    if use_bytes:
        encoded = np.frombuffer(sequence.encode("ascii").translate(table), dtype=np.uint8)
        ids = np.empty((len(block.center_starts), length + 2), dtype=np.uint8)
        ids[:, 0] = tokenizer.cls_token_id
        ids[:, -1] = tokenizer.sep_token_id
        n_id = table[ord("N")]
    else:
        windows = []

    for row, center_start in enumerate(block.center_starts):
        window_start = center_start - config.flank_length
        window_end = window_start + length
        left_pad = max(0, -window_start)
        right_pad = max(0, window_end - block.chrom_length)
        lo = window_start + left_pad - block.sequence_start
        hi = window_end - right_pad - block.sequence_start
        if use_bytes:
            bases = ids[row, 1:-1]
            bases[:left_pad] = n_id
            bases[left_pad:length - right_pad] = encoded[lo:hi]
            bases[length - right_pad:] = n_id
        else:
            # The original input formatter removed tabs before tokenization.
            windows.append("N" * left_pad + sequence[lo:hi].replace("\t", "") + "N" * right_pad)

    if use_bytes:
        return ids
    result = tokenizer(windows, padding="max_length", truncation=True, max_length=length + 2)
    return np.asarray(result["input_ids"], dtype=np.uint8 if table is not None else np.int64)


def _record_batch(block, config, ids):
    size, width = ids.shape
    first = block.first_global_window
    local = first % config.chunk_size
    starts = np.asarray(block.center_starts, dtype=np.int64)
    metadata = {
        "global_window_index": range(first, first + size),
        "chrom_id": [block.chrom_id] * size,
        "chrom_length": [block.chrom_length] * size,
        "chrom_index": [block.chrom_index] * size,
        "chrom_window_index": range(block.first_chrom_window, block.first_chrom_window + size),
        "center_start": starts,
        "center_end": starts + config.center_length,
        "chunk_id": [first // config.chunk_size + 1] * size,
        "chunk_local_index": range(local, local + size),
    }
    columns = [
        pa.array(metadata[name], type=pa.type_for_alias(dtype))
        for name, dtype in WINDOW_METADATA_SCHEMA
    ]
    names = [name for name, _ in WINDOW_METADATA_SCHEMA]
    columns.append(pa.FixedSizeListArray.from_arrays(pa.array(ids.reshape(-1)), width))
    return pa.RecordBatch.from_arrays(columns, names + ["input_ids"])


def _save_chunk(batches, cache_path, number):
    output = Path(cache_path) / f"chunk_{number}"
    # save_to_disk writes multiple files. Publish only a complete dataset,
    # including when recovering from an interrupted run in an explicit cache.
    with tempfile.TemporaryDirectory(prefix=f"chunk_{number}.", dir=cache_path) as staging:
        ready = Path(staging) / "dataset"
        Dataset(pa.Table.from_batches(batches)).save_to_disk(str(ready))
        if output.is_dir():
            shutil.rmtree(output)
        os.replace(ready, output)


def prepare_tokenized_chunks(config):
    """Build ordered HF chunks directly from indexed FASTA block reads."""
    disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_path, trust_remote_code=True, use_fast=True, local_files_only=True,
    )
    table = _byte_table(tokenizer)
    logger.info("Window encoding: %s", "DNA byte table" if table is not None else type(tokenizer).__name__)
    with FastaManager(config.input_fasta, cache_path=config.cache_path) as fasta:
        center = config.center_length
        manifest = {
            name: (length, (length + center - 1) // center)
            for name, length in fasta.get_chromosomes(config.min_chrom_length)
        }
        if not manifest:
            raise ValueError("No valid chromosomes found meeting the criteria")
        total_windows = sum(windows for _, windows in manifest.values())
        batches = []
        number = 0
        with tqdm(total=total_windows, desc="Preparing inference windows", unit="window") as progress:
            for block in iter_window_blocks(fasta, manifest, config):
                ids = _encode_block(block, config, tokenizer, table)
                batches.append(_record_batch(block, config, ids))
                end = block.first_global_window + len(block.center_starts)
                if end % config.chunk_size == 0 or end == total_windows:
                    number += 1
                    _save_chunk(batches, config.cache_path, number)
                    batches.clear()
                progress.update(len(block.center_starts))
    return manifest, number

from collections.abc import Iterable
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

DATASET_NAME = "SimpleStories/SimpleStories"
TRAIN_SPLIT = "train"
VAL_SPLIT = "test"
TEXT_FIELD = "story"
SPECIAL_TOKEN = "<|endoftext|>"

DEFAULT_DATA_DIR = Path("data")
DEFAULT_TOKENIZER_PATH = Path("tokenizer.json")
MANIFEST_FILENAME = "manifest.json"
UINT16_MAX = np.iinfo(np.uint16).max  # 65535


class Tokenizer:
    """Thin wrapper around a Hugging Face Byte-Level BPE tokenizer."""

    def __init__(self, tokenizer: HFTokenizer) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_TOKENIZER_PATH) -> "Tokenizer":
        return cls(HFTokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def eot_token_id(self) -> int:
        token_id = self._tokenizer.token_to_id(SPECIAL_TOKEN)
        if token_id is None:
            raise ValueError(f"Special token {SPECIAL_TOKEN!r} not found in vocabulary.")
        return token_id

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [enc.ids for enc in self._tokenizer.encode_batch(texts)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def train_tokenizer(
    texts: Iterable[str],
    save_path: str | Path = DEFAULT_TOKENIZER_PATH,
    vocab_size: int = 8192,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer from an iterable of stories and save to JSON."""
    save_path = Path(save_path)

    hf_tokenizer = HFTokenizer(BPE())
    hf_tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    hf_tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[SPECIAL_TOKEN],
        initial_alphabet=ByteLevel.alphabet(),
    )
    # Strip any literal delimiter occurrence so BPE merges aren't spent on it;
    # special_tokens registers SPECIAL_TOKEN at ID 0.
    hf_tokenizer.train_from_iterator(
        (part for text in texts for part in text.split(SPECIAL_TOKEN) if part),
        trainer=trainer,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    hf_tokenizer.save(str(save_path))
    return Tokenizer(hf_tokenizer)


def load_tokenizer(path: str | Path = DEFAULT_TOKENIZER_PATH) -> Tokenizer:
    """Load a saved Byte-Level BPE tokenizer from JSON."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")
    return Tokenizer.from_file(path)


def _length_stats(lengths: list[int]) -> dict[str, int | float]:
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "min": int(arr.min()),
        "median": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


def write_shard_stream(
    stories: Iterable[str],
    tokenizer: Tokenizer,
    out_path: str | Path,
    *,
    max_tokens: int | None = None,
    max_stories: int | None = None,
    chunk_size: int = 4096,
    progress_label: str | None = None,
) -> dict[str, object]:
    """Stream-encode stories with trailing EOT IDs directly into a flat uint16 binary file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eot_id = tokenizer.eot_token_id
    vocab_max_id = tokenizer.vocab_size - 1
    if vocab_max_id >= UINT16_MAX:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds uint16 range (< {UINT16_MAX})."
        )

    total_tokens = 0
    num_stories = 0
    max_id = eot_id
    story_lengths: list[int] = []
    chunk: list[str] = []
    last_report = 0

    def flush(batch_stories: list[str], fh) -> bool:
        nonlocal total_tokens, num_stories, max_id, last_report
        encoded = tokenizer.encode_batch(batch_stories)
        stop = False

        flat_ids: list[int] = []
        for ids in encoded:
            story_len = len(ids) + 1
            if max_tokens is not None and total_tokens > 0 and total_tokens + story_len > max_tokens:
                stop = True
                break
            if ids:
                s_max = max(ids)
                if s_max > max_id:
                    max_id = s_max
            flat_ids.extend(ids)
            flat_ids.append(eot_id)
            story_lengths.append(story_len)
            total_tokens += story_len
            num_stories += 1
            if max_stories is not None and num_stories >= max_stories:
                stop = True
                break
            if max_tokens is not None and total_tokens >= max_tokens:
                stop = True
                break

        if max_id >= UINT16_MAX:
            raise ValueError(f"Max token ID ({max_id}) must be < {UINT16_MAX} for uint16 storage.")
        if flat_ids:
            np.asarray(flat_ids, dtype=np.uint16).tofile(fh)

        if progress_label and (total_tokens - last_report >= 25_000_000 or stop):
            print(
                f"  [{progress_label}] {total_tokens:,} tokens across {num_stories:,} stories",
                flush=True,
            )
            last_report = total_tokens
        return stop

    with out_path.open("wb") as fh:
        for raw_story in stories:
            text = raw_story.strip()
            if not text:
                continue
            chunk.append(text)
            if len(chunk) >= chunk_size:
                should_stop = flush(chunk, fh)
                chunk.clear()
                if should_stop:
                    break
        if chunk and not (
            (max_stories is not None and num_stories >= max_stories)
            or (max_tokens is not None and total_tokens >= max_tokens)
        ):
            flush(chunk, fh)

    if num_stories == 0 or total_tokens == 0:
        raise ValueError(f"No stories written to {out_path}.")

    return {
        "stories": num_stories,
        "tokens": total_tokens,
        "bytes": out_path.stat().st_size,
        "max_token_id": max_id,
        "token_length_stats": _length_stats(story_lengths),
    }


def load_manifest(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, object]:
    """Load dataset/tokenizer manifest written by prepare_data.py."""
    manifest_path = Path(data_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. Run prepare_data.py first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def open_shard(
    split: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> np.memmap:
    """Open train.bin or val.bin as a read-only uint16 memmap."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")

    bin_path = Path(data_dir) / f"{split}.bin"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Shard file not found: {bin_path}")
    return np.memmap(bin_path, dtype=np.uint16, mode="r")


def get_batch(
    source: str | np.memmap,
    batch_size: int,
    sequence_length: int,
    device: str | torch.device = "mps",
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random (x, y) batch of shape (B, T) from a split name or pre-opened memmap."""
    data = open_shard(source, data_dir) if isinstance(source, str) else source
    if len(data) <= sequence_length + 1:
        raise ValueError(
            f"Shard has {len(data)} tokens, need > sequence_length + 1 ({sequence_length + 1})."
        )

    starts = torch.randint(len(data) - sequence_length - 1, (batch_size,)).tolist()
    x = torch.stack(
        [torch.from_numpy(data[i : i + sequence_length].astype(np.int64)) for i in starts]
    )
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + sequence_length + 1].astype(np.int64)) for i in starts]
    )
    return x.to(device), y.to(device)

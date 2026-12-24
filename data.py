from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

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
    """Load dataset/tokenizer manifest written by data.py."""
    manifest_path = Path(data_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest_path}. Run `python data.py` first."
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


def iter_stories(split: str) -> Iterator[str]:
    """Stream stories from SimpleStories/SimpleStories for the requested split."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_NAME, split=split, streaming=True)
    for row in ds:
        text = row[TEXT_FIELD].strip()
        if text:
            yield text


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(
    vocab_size: int | None = None,
    tokenizer_stories: int = 150_000,
    target_train_tokens: int = 250_000_000,
    train_stories: int | None = None,
    val_stories: int = 10_000,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
    reuse_tokenizer: bool = False,
    skip_val: bool = False,
) -> dict[str, object]:
    """Train or reuse the Byte-Level BPE tokenizer and stream-encode uint16 shards."""
    from config import GPTConfig

    data_dir = Path(data_dir)
    tokenizer_path = Path(tokenizer_path)
    vocab_size = GPTConfig().vocab_size if vocab_size is None else vocab_size

    prev_manifest = load_manifest(data_dir) if (reuse_tokenizer or skip_val) else None

    if reuse_tokenizer:
        assert prev_manifest is not None
        tok = load_tokenizer(tokenizer_path)
        if tok.vocab_size != vocab_size:
            raise ValueError(
                f"Existing tokenizer vocab_size ({tok.vocab_size}) != requested ({vocab_size})."
            )
        current_sha = _sha256_file(tokenizer_path)
        prev_sha = str(prev_manifest["tokenizer"]["sha256"])
        if current_sha != prev_sha:
            raise ValueError(
                f"Tokenizer SHA-256 mismatch: {current_sha} != manifest {prev_sha}."
            )
        tokenizer_meta = dict(prev_manifest["tokenizer"])
        print(
            f"Reusing frozen tokenizer {tokenizer_path} "
            f"(vocab_size={tok.vocab_size}, sha256={current_sha[:12]}...)...",
            flush=True,
        )
    else:
        print(
            f"Streaming {tokenizer_stories:,} '{TRAIN_SPLIT}' stories from {DATASET_NAME} "
            f"to train Byte-Level BPE tokenizer (vocab_size={vocab_size})...",
            flush=True,
        )

        def tok_iter() -> Iterator[str]:
            for idx, text in enumerate(iter_stories(TRAIN_SPLIT)):
                yield text
                if idx + 1 >= tokenizer_stories:
                    break

        tok = train_tokenizer(
            tok_iter(),
            save_path=tokenizer_path,
            vocab_size=vocab_size,
        )
        tokenizer_meta = {
            "type": "byte_level_bpe",
            "path": str(tokenizer_path),
            "sha256": _sha256_file(tokenizer_path),
            "vocab_size": tok.vocab_size,
            "special_token": SPECIAL_TOKEN,
            "eot_token_id": tok.eot_token_id,
            "trained_on_split": TRAIN_SPLIT,
            "trained_num_stories": tokenizer_stories,
        }

    sample_text = f'One sunny morning, Maya found a key.{SPECIAL_TOKEN}\n"Look!" she said.'
    assert tok.decode(tok.encode(sample_text)) == sample_text, "Tokenizer round-trip failed."
    assert tok.encode(SPECIAL_TOKEN) == [tok.eot_token_id], "Special token check failed."
    vocab_leaks = [
        k
        for k in tok._tokenizer.get_vocab()
        if k != SPECIAL_TOKEN and ("endoftext" in k or "<|" in k or "|>" in k)
    ]
    assert not vocab_leaks, f"Unexpected special-token subword leakage: {vocab_leaks}"

    train_bin = data_dir / "train.bin"
    train_tmp = data_dir / "train.bin.tmp"
    val_bin = data_dir / "val.bin"

    print(
        f"Stream-encoding '{TRAIN_SPLIT}' split into {train_bin} "
        f"(target_train_tokens={target_train_tokens:,}, train_stories={train_stories})...",
        flush=True,
    )
    train_stats = write_shard_stream(
        iter_stories(TRAIN_SPLIT),
        tokenizer=tok,
        out_path=train_tmp,
        max_tokens=target_train_tokens,
        max_stories=train_stories,
        progress_label="train",
    )
    os.replace(train_tmp, train_bin)

    if skip_val:
        assert prev_manifest is not None
        if not val_bin.is_file():
            raise FileNotFoundError(f"--skip-val requires existing {val_bin}")
        prev_shards = prev_manifest["shards"]
        val_stats = {
            "stories": prev_shards["val_stories"],
            "tokens": prev_shards["val_tokens"],
            "bytes": prev_shards["val_bytes"],
            "max_token_id": prev_shards["max_token_id"],
            "token_length_stats": prev_shards["val_token_length_stats"],
        }
        requested_val_stories = prev_manifest["dataset"]["requested_val_stories"]
        print(
            f"Keeping existing val shard {val_bin} untouched "
            f"({val_stats['tokens']:,} tokens, {val_stats['stories']:,} stories).",
            flush=True,
        )
    else:
        val_tmp = data_dir / "val.bin.tmp"
        print(
            f"Stream-encoding '{VAL_SPLIT}' split into {val_bin} (val_stories={val_stories:,})...",
            flush=True,
        )
        val_stats = write_shard_stream(
            iter_stories(VAL_SPLIT),
            tokenizer=tok,
            out_path=val_tmp,
            max_stories=val_stories,
            progress_label="val",
        )
        os.replace(val_tmp, val_bin)
        requested_val_stories = val_stories

    max_token_id = max(int(train_stats["max_token_id"]), int(val_stats["max_token_id"]))
    assert max_token_id <= tok.vocab_size - 1, (
        f"max_token_id ({max_token_id}) exceeds vocab_size - 1 ({tok.vocab_size - 1})"
    )

    manifest: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": DATASET_NAME,
            "train_split": TRAIN_SPLIT,
            "val_split": VAL_SPLIT,
            "text_field": TEXT_FIELD,
            "target_train_tokens": target_train_tokens,
            "requested_train_stories": train_stories,
            "requested_val_stories": requested_val_stories,
        },
        "tokenizer": tokenizer_meta,
        "shards": {
            "dtype": "uint16",
            "train_path": str(train_bin),
            "val_path": str(val_bin),
            "train_bytes": train_stats["bytes"],
            "val_bytes": val_stats["bytes"],
            "train_stories": train_stats["stories"],
            "val_stories": val_stats["stories"],
            "train_tokens": train_stats["tokens"],
            "val_tokens": val_stats["tokens"],
            "max_token_id": max_token_id,
            "train_token_length_stats": train_stats["token_length_stats"],
            "val_token_length_stats": val_stats["token_length_stats"],
        },
    }

    manifest_path = data_dir / MANIFEST_FILENAME
    manifest_tmp = data_dir / f"{MANIFEST_FILENAME}.tmp"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)

    print(
        f"Done -> train: {train_stats['tokens']:,} tokens ({train_stats['stories']:,} stories, "
        f"{train_stats['bytes'] / (1024 * 1024):.1f} MB), "
        f"val: {val_stats['tokens']:,} tokens ({val_stats['stories']:,} stories, "
        f"{val_stats['bytes'] / (1024 * 1024):.1f} MB), "
        f"vocab_size={tok.vocab_size}, max_token_id={max_token_id}",
        flush=True,
    )
    print(f"Train token lengths (incl. EOT): {train_stats['token_length_stats']}", flush=True)
    print(f"Val token lengths (incl. EOT):   {val_stats['token_length_stats']}", flush=True)
    print(f"Saved manifest: {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Train (or reuse) a Byte-Level BPE tokenizer on SimpleStories/SimpleStories "
            "and stream-encode uint16 train.bin / val.bin shards."
        )
    )
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--tokenizer-stories", type=int, default=150_000)
    parser.add_argument("--target-train-tokens", type=int, default=250_000_000)
    parser.add_argument("--train-stories", type=int, default=None)
    parser.add_argument("--val-stories", type=int, default=10_000)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--reuse-tokenizer", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    args = parser.parse_args()

    prepare_data(
        vocab_size=args.vocab_size,
        tokenizer_stories=args.tokenizer_stories,
        target_train_tokens=args.target_train_tokens,
        train_stories=args.train_stories,
        val_stories=args.val_stories,
        data_dir=args.data_dir,
        tokenizer_path=args.tokenizer_path,
        reuse_tokenizer=args.reuse_tokenizer,
        skip_val=args.skip_val,
    )
    # Flush stdout cleanly and exit immediately to avoid HF streaming thread hang on teardown.
    sys.stdout.flush()
    os._exit(0)

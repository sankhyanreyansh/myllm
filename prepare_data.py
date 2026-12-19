import argparse
from collections.abc import Iterator
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

from datasets import load_dataset

from config import GPTConfig
from data import (
    DATASET_NAME,
    DEFAULT_DATA_DIR,
    DEFAULT_TOKENIZER_PATH,
    MANIFEST_FILENAME,
    SPECIAL_TOKEN,
    TEXT_FIELD,
    TRAIN_SPLIT,
    VAL_SPLIT,
    train_tokenizer,
    write_shard_stream,
)


def iter_stories(split: str) -> Iterator[str]:
    """Stream stories from SimpleStories/SimpleStories for the requested split."""
    ds = load_dataset(DATASET_NAME, split=split, streaming=True)
    for row in ds:
        text = row[TEXT_FIELD].strip()
        if text:
            yield text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a Byte-Level BPE tokenizer on SimpleStories/SimpleStories train split "
            "and stream-encode uint16 train.bin / val.bin shards."
        )
    )
    parser.add_argument("--vocab-size", type=int, default=GPTConfig().vocab_size)
    parser.add_argument("--tokenizer-stories", type=int, default=150_000)
    parser.add_argument("--target-train-tokens", type=int, default=250_000_000)
    parser.add_argument("--train-stories", type=int, default=None)
    parser.add_argument("--val-stories", type=int, default=10_000)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    args = parser.parse_args()

    print(
        f"Streaming {args.tokenizer_stories:,} '{TRAIN_SPLIT}' stories from {DATASET_NAME} "
        f"to train Byte-Level BPE tokenizer (vocab_size={args.vocab_size})...",
        flush=True,
    )

    def tok_iter() -> Iterator[str]:
        for idx, text in enumerate(iter_stories(TRAIN_SPLIT)):
            yield text
            if idx + 1 >= args.tokenizer_stories:
                break

    tok = train_tokenizer(
        tok_iter(),
        save_path=args.tokenizer_path,
        vocab_size=args.vocab_size,
    )

    sample_text = f'One sunny morning, Maya found a key.{SPECIAL_TOKEN}\n"Look!" she said.'
    assert tok.decode(tok.encode(sample_text)) == sample_text, "Tokenizer round-trip failed."
    assert tok.encode(SPECIAL_TOKEN) == [tok.eot_token_id], "Special token check failed."
    vocab_leaks = [
        k
        for k in tok._tokenizer.get_vocab()
        if k != SPECIAL_TOKEN and ("endoftext" in k or "<|" in k or "|>" in k)
    ]
    assert not vocab_leaks, f"Unexpected special-token subword leakage: {vocab_leaks}"

    train_bin = args.data_dir / "train.bin"
    val_bin = args.data_dir / "val.bin"

    print(
        f"Stream-encoding '{TRAIN_SPLIT}' split into {train_bin} "
        f"(target_train_tokens={args.target_train_tokens:,}, train_stories={args.train_stories})...",
        flush=True,
    )
    train_stats = write_shard_stream(
        iter_stories(TRAIN_SPLIT),
        tokenizer=tok,
        out_path=train_bin,
        max_tokens=args.target_train_tokens,
        max_stories=args.train_stories,
        progress_label="train",
    )

    print(
        f"Stream-encoding '{VAL_SPLIT}' split into {val_bin} (val_stories={args.val_stories:,})...",
        flush=True,
    )
    val_stats = write_shard_stream(
        iter_stories(VAL_SPLIT),
        tokenizer=tok,
        out_path=val_bin,
        max_stories=args.val_stories,
        progress_label="val",
    )

    max_token_id = max(int(train_stats["max_token_id"]), int(val_stats["max_token_id"]))
    assert max_token_id <= tok.vocab_size - 1, (
        f"max_token_id ({max_token_id}) exceeds vocab_size - 1 ({tok.vocab_size - 1})"
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": DATASET_NAME,
            "train_split": TRAIN_SPLIT,
            "val_split": VAL_SPLIT,
            "text_field": TEXT_FIELD,
            "target_train_tokens": args.target_train_tokens,
            "requested_train_stories": args.train_stories,
            "requested_val_stories": args.val_stories,
        },
        "tokenizer": {
            "type": "byte_level_bpe",
            "path": str(args.tokenizer_path),
            "sha256": sha256_file(args.tokenizer_path),
            "vocab_size": tok.vocab_size,
            "special_token": SPECIAL_TOKEN,
            "eot_token_id": tok.eot_token_id,
            "trained_on_split": TRAIN_SPLIT,
            "trained_num_stories": args.tokenizer_stories,
        },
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

    manifest_path = args.data_dir / MANIFEST_FILENAME
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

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
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

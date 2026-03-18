"""Sanity-check VoxPopuli loading (audio + transcript).

Usage:
  python scripts/sanity_check_voxpopuli.py --config config/config.yaml
"""

import argparse
from pathlib import Path
import sys

import yaml
import torch
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import speech_collate_fn, VoxPopuliDataset, VoxPopuliConfig  # noqa: E402


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/config.yaml")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-batches", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(args.config)
    vp = cfg.get("data", {}).get("voxpopuli", {}) or {}

    ds = VoxPopuliDataset(
        VoxPopuliConfig(
            language=vp.get("language", "en"),
            split="validation",
            streaming=bool(vp.get("streaming", True)),
            limit=int(vp.get("dev_subset_size", 200)),
            target_sample_rate=int(cfg.get("data", {}).get("sample_rate", 16000)),
        )
    )

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=speech_collate_fn)

    print(f"Dataset size: {len(ds)}")
    for i, batch in enumerate(dl):
        if i >= args.num_batches:
            break
        audios = batch["audio"]
        texts = batch["text"]
        ids = batch.get("id")

        lengths = [int(a.shape[0]) for a in audios]
        print(f"\nBatch {i}:")
        print(f"  audio_lengths: {lengths}")
        print(f"  min/max audio len: {min(lengths)}/{max(lengths)} samples")
        print(f"  first_text_chars: {len(texts[0])}")
        print(f"  first_text_preview: {texts[0][:160]!r}")

        # Basic assertions
        assert all(l > 0 for l in lengths), "Found empty audio."
        assert all(isinstance(t, str) and t.strip() for t in texts), "Found empty transcript."
        assert all(isinstance(a, torch.Tensor) and a.dtype == torch.float32 for a in audios), "Audio dtype mismatch."


if __name__ == "__main__":
    main()


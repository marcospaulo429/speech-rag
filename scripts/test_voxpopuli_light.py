"""Lightweight VoxPopuli dataset test (no model loading).

Validates:
- dataset loading (audio + transcript) matches HF schema expectations
- batch padding + attention_mask matrices can be built consistently
- audio statistics (min/max/mean, duration) look sane

It reuses the same config flags as training (`config/config.yaml`).
Dataset reference: https://huggingface.co/datasets/facebook/voxpopuli
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import yaml
import torch
from torch.utils.data import DataLoader

# Add repo root to path (so `import src...` works)
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import VoxPopuliDataset, VoxPopuliConfig, speech_collate_fn  # noqa: E402


def load_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_padding_matrices(
    audios: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (padded_audio, attention_mask, lengths)."""
    lengths = torch.tensor([int(a.shape[0]) for a in audios], dtype=torch.long)
    t_max = int(lengths.max().item()) if lengths.numel() else 0

    padded = torch.zeros((len(audios), t_max), dtype=torch.float32)
    mask = torch.zeros((len(audios), t_max), dtype=torch.long)

    for i, a in enumerate(audios):
        l = int(a.shape[0])
        if l == 0:
            continue
        padded[i, :l] = a
        mask[i, :l] = 1

    return padded, mask, lengths


def summarize_audio(a: torch.Tensor, sample_rate: int) -> Dict[str, float]:
    a = a.detach().cpu()
    return {
        "samples": float(a.shape[0]),
        "seconds": float(a.shape[0] / sample_rate),
        "min": float(a.min().item()),
        "max": float(a.max().item()),
        "mean": float(a.mean().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/config.yaml")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-batches", type=int, default=2)
    ap.add_argument("--split", type=str, default=None, help="Override HF split (default: validation)")
    ap.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save a snapshot (.pt) with padded_audio/mask/texts/ids",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {}) or {}

    if (data_cfg.get("dataset") or "").lower() != "voxpopuli":
        raise SystemExit(
            "Este script é para VoxPopuli. No config, defina `data.dataset: \"voxpopuli\"`."
        )

    vp = data_cfg.get("voxpopuli", {}) or {}
    sample_rate = int(data_cfg.get("sample_rate", 16000))

    use_full_splits = bool(vp.get("use_full_splits", False))

    # Default split selection:
    # - smoke-test (use_full_splits=false): validation (dev)
    # - full mode (use_full_splits=true): train (still limited by dev_subset_size here)
    split = args.split or ("train" if use_full_splits else "validation")

    limit = vp.get("dev_subset_size", 200)
    streaming = bool(vp.get("streaming", True))
    language = vp.get("language", "en")

    ds = VoxPopuliDataset(
        VoxPopuliConfig(
            language=language,
            split=split,
            streaming=streaming,
            limit=int(limit) if limit is not None else 200,
            target_sample_rate=sample_rate,
        )
    )

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=speech_collate_fn)

    print("VoxPopuli lightweight test")
    print(
        f"  split={split} language={language} streaming={streaming} limit={limit} "
        f"use_full_splits={use_full_splits}"
    )
    print(f"  dataset_size={len(ds)} sample_rate={sample_rate}")

    last_snapshot: Optional[Dict] = None

    for bi, batch in enumerate(dl):
        if bi >= args.num_batches:
            break

        audios = batch["audio"]
        texts = batch["text"]
        ids = batch.get("id")

        # Validations: audio
        assert isinstance(audios, list) and audios, "Batch audio should be a non-empty list."
        assert all(isinstance(a, torch.Tensor) for a in audios), "Audio items must be torch.Tensors."
        assert all(a.dtype == torch.float32 for a in audios), "Expected float32 audio tensors."
        assert all(a.dim() == 1 for a in audios), "Expected 1D waveforms (samples,)."
        assert all(int(a.shape[0]) > 0 for a in audios), "Found empty audio."

        # Validations: text
        assert all(isinstance(t, str) and t.strip() for t in texts), "Found empty transcript."

        padded_audio, attention_mask, lengths = build_padding_matrices(audios)

        # Matrix consistency checks
        assert padded_audio.shape == attention_mask.shape, "padded_audio and attention_mask must match shape."
        assert padded_audio.shape[0] == len(audios), "Batch size mismatch."
        assert torch.all(attention_mask.sum(dim=1).cpu() == lengths.cpu()), "Mask sums must match lengths."

        print(f"\nBatch {bi}:")
        print(f"  B={len(audios)} T_max={padded_audio.shape[1]}")
        print(f"  lengths={lengths.tolist()}")
        print(f"  mask_sums={attention_mask.sum(dim=1).tolist()}")

        # Stats + preview (first item)
        s0 = summarize_audio(audios[0], sample_rate)
        print(
            "  audio0_stats="
            + f"samples={int(s0['samples'])} seconds={s0['seconds']:.2f} "
            + f"min={s0['min']:.4f} max={s0['max']:.4f} mean={s0['mean']:.4f}"
        )
        if ids and ids[0]:
            print(f"  id0={ids[0]}")
        print(f"  text0_chars={len(texts[0])}")
        print(f"  text0_preview={texts[0][:200]!r}")

        last_snapshot = {
            "ids": ids,
            "texts": texts,
            "lengths": lengths,
            "padded_audio": padded_audio,
            "attention_mask": attention_mask,
            "sample_rate": sample_rate,
            "split": split,
            "language": language,
        }

    if args.save:
        if last_snapshot is None:
            raise SystemExit("Nada para salvar: nenhum batch foi iterado.")
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(last_snapshot, out)
        print(f"\nSaved snapshot to: {out}")


if __name__ == "__main__":
    main()


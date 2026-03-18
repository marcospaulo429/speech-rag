"""Hugging Face VoxPopuli dataset loader.

This integrates `facebook/voxpopuli` into the training pipeline by returning:
- audio: 1D torch.FloatTensor waveform (not padded/truncated here)
- text: transcript string (raw_text fallback to normalized_text)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torchaudio
from torch.utils.data import Dataset

try:
    from datasets import load_dataset  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Missing dependency `datasets`. Install with `pip install datasets`."
    ) from e


@dataclass(frozen=True)
class VoxPopuliConfig:
    language: str = "en"  # HF config name for the dataset
    split: str = "validation"
    streaming: bool = True
    limit: Optional[int] = 200  # when set, takes only first N samples
    text_field_preference: str = "raw_then_normalized"  # future-proofing
    target_sample_rate: int = 16000


class VoxPopuliDataset(Dataset):
    """Thin wrapper around HF VoxPopuli with deterministic sampling."""

    def __init__(self, cfg: VoxPopuliConfig):
        self.cfg = cfg

        ds = load_dataset(
            "facebook/voxpopuli",
            cfg.language,
            split=cfg.split,
            streaming=cfg.streaming,
        )

        # Limit without downloading the whole dataset.
        if cfg.limit is not None:
            if cfg.streaming:
                ds = ds.take(cfg.limit)
            else:
                ds = ds.select(range(min(cfg.limit, len(ds))))

        self._streaming = cfg.streaming
        self._ds = ds

        # IterableDataset (streaming) doesn't support len/indexing.
        if cfg.streaming:
            self._cache = list(ds)  # small (limit) by design
        else:
            self._cache = None

    def __len__(self) -> int:
        if self._streaming:
            return len(self._cache)  # type: ignore[arg-type]
        return len(self._ds)

    def _get_example(self, idx: int) -> Dict[str, Any]:
        if self._streaming:
            return self._cache[idx]  # type: ignore[index]
        return self._ds[idx]

    def _pick_text(self, ex: Dict[str, Any]) -> str:
        raw = (ex.get("raw_text") or "").strip()
        norm = (ex.get("normalized_text") or "").strip()
        return raw if raw else norm

    def _to_target_sr(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.cfg.target_sample_rate:
            return waveform
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=self.cfg.target_sample_rate
        )
        return resampler(waveform)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self._get_example(idx)

        audio = ex["audio"]
        arr = audio["array"]
        sr = int(audio["sampling_rate"])

        waveform = torch.as_tensor(arr, dtype=torch.float32)
        if waveform.dim() != 1:
            waveform = waveform.view(-1)

        waveform = self._to_target_sr(waveform.unsqueeze(0), sr).squeeze(0)

        text = self._pick_text(ex)
        if not text:
            # Keep behavior explicit; empty transcripts are not useful for training
            raise ValueError(f"Empty transcript for audio_id={ex.get('audio_id')}")

        return {
            "id": ex.get("audio_id"),
            "audio": waveform,
            "text": text,
        }


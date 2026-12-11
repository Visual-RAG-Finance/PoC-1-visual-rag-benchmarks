"""Process RAM and GPU VRAM telemetry helpers."""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import psutil


def get_gpu_vram_mb() -> int | None:
    """Query used GPU VRAM in MiB via nvidia-smi, returning None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip()
        return int(first)
    except Exception:
        return None


def get_process_ram_mb() -> float:
    """Return current process RSS in MiB."""
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def sample_vram_during_call(
    fn: Callable[..., Any],
    *args: Any,
    interval_s: float = 0.5,
    **kwargs: Any,
) -> tuple[Any, int]:
    """Execute fn while polling active GPU VRAM in a daemon thread, returning (result, peak_mb)."""
    peak_box = [get_gpu_vram_mb() or 0]
    stop_event = threading.Event()

    def _poll() -> None:
        while not stop_event.wait(interval_s):
            vram = get_gpu_vram_mb()
            if vram is not None and vram > peak_box[0]:
                peak_box[0] = vram

    thread = threading.Thread(target=_poll, daemon=True)
    thread.start()
    try:
        result = fn(*args, **kwargs)
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
        end_vram = get_gpu_vram_mb()
        if end_vram is not None and end_vram > peak_box[0]:
            peak_box[0] = end_vram
    return result, peak_box[0]


@dataclass
class HardwareTracker:
    """Tracks peak process RAM and per-track GPU VRAM across a benchmark run."""

    peak_ram_mb: float = field(default_factory=get_process_ram_mb)
    peak_vram_mb: int = field(default_factory=lambda: get_gpu_vram_mb() or 0)
    peak_text_vram: int = 0
    peak_visual_vram: int = 0

    def sample(self) -> None:
        """Sample current RAM and VRAM, updating peaks."""
        self.peak_ram_mb = max(self.peak_ram_mb, get_process_ram_mb())
        vram = get_gpu_vram_mb()
        if vram is not None:
            self.peak_vram_mb = max(self.peak_vram_mb, vram)

    def record_track_vram(self, track: str, vram_mb: int) -> None:
        """Record peak VRAM observed for 'text' or 'visual' track and sample hardware."""
        if track == "text":
            self.peak_text_vram = max(self.peak_text_vram, vram_mb)
        elif track == "visual":
            self.peak_visual_vram = max(self.peak_visual_vram, vram_mb)
        self.peak_vram_mb = max(self.peak_vram_mb, vram_mb)
        self.sample()

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize hardware telemetry for summary.json."""
        return {
            "peak_vram_mb": self.peak_vram_mb,
            "peak_vram_by_track": {
                "text_mb": self.peak_text_vram,
                "visual_mb": self.peak_visual_vram,
            },
            "peak_ram_mb": self.peak_ram_mb,
        }

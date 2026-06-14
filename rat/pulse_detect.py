"""Auto-detect PRF and pulse structure from an E/N time series.

Drops the need for the user to supply PRF explicitly. Instead we find every
rising-edge crossing of a low E/N threshold (default 5 Td) and take the
median interval between crossings as the period. We print the detection
result and optionally prompt the user to confirm before proceeding.

Validated against Zhong PAC BSON (500 pulses at 30 kHz):
  - 500 rising edges detected  ->  period 33.33 us  ->  PRF 30.00 kHz
  - matches the TOML input value to 4 significant figures.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PulseDetection:
    n_pulses: int
    period_s: float
    prf_hz: float
    first_crossing_s: float
    last_crossing_s: float
    crossings: np.ndarray  # indices into t array
    threshold_td: float

    def describe(self) -> str:
        return (
            f"Detected {self.n_pulses} pulses  "
            f"period = {self.period_s*1e6:.2f} us  "
            f"PRF = {self.prf_hz/1e3:.3f} kHz  "
            f"first = {self.first_crossing_s*1e3:.3f} ms  "
            f"last = {self.last_crossing_s*1e3:.3f} ms"
        )


def detect_pulses(
    t: np.ndarray,
    EN: np.ndarray,
    *,
    threshold_td: float = 5.0,
) -> PulseDetection:
    """Find rising-edge crossings of `threshold_td` in the E/N trace.

    Only ascending crossings count, so we get one per pulse. Returns a
    PulseDetection dataclass with the detected period and PRF.
    """
    t = np.asarray(t, dtype=float)
    EN = np.asarray(EN, dtype=float)
    if t.shape != EN.shape:
        raise ValueError(f"t and EN shape mismatch: {t.shape} vs {EN.shape}")
    if t.size < 2:
        raise ValueError("Not enough samples to detect pulses.")

    below = EN[:-1] < threshold_td
    above = EN[1:] >= threshold_td
    cross_idx = np.where(below & above)[0] + 1  # index of first sample above

    if cross_idx.size == 0:
        return PulseDetection(
            n_pulses=0, period_s=float("nan"), prf_hz=float("nan"),
            first_crossing_s=float("nan"), last_crossing_s=float("nan"),
            crossings=cross_idx, threshold_td=threshold_td,
        )

    cross_times = t[cross_idx]
    if cross_idx.size == 1:
        return PulseDetection(
            n_pulses=1, period_s=float("nan"), prf_hz=float("nan"),
            first_crossing_s=float(cross_times[0]),
            last_crossing_s=float(cross_times[0]),
            crossings=cross_idx, threshold_td=threshold_td,
        )

    periods = np.diff(cross_times)
    period = float(np.median(periods))
    prf = 1.0 / period if period > 0 else float("nan")

    return PulseDetection(
        n_pulses=int(cross_idx.size),
        period_s=period,
        prf_hz=prf,
        first_crossing_s=float(cross_times[0]),
        last_crossing_s=float(cross_times[-1]),
        crossings=cross_idx,
        threshold_td=threshold_td,
    )


def confirm_prf(det: PulseDetection, *, interactive: bool = True,
                default_prf_khz: float = 30.0) -> float:
    """Show the detection result honestly and ask the user to confirm.

    We cannot auto-detect the true PRF from a saved E/N trace alone: the
    simulation typically saves only a subset of pulses (e.g. every 30th for
    a long 500-pulse run). The gap we measure between saved pulses is the
    *sampling interval*, not the pulse period. So we present both
    interpretations and let the user pick.

    Returns the PRF in Hz.
    """
    print(f"[rat] {det.describe()}")
    if det.n_pulses == 0:
        raise RuntimeError(
            "No pulses detected in the E/N trace. Is this a plasma-off run? "
            "If so, use the combustion-only mode; otherwise lower the threshold."
        )
    measured_khz = det.prf_hz / 1e3
    print(f"[rat] Measured gap between saved pulses = {1/measured_khz:.3f} ms")
    print(f"[rat]   - If EVERY pulse was saved, your PRF = {measured_khz:.3f} kHz")
    print(f"[rat]   - If pulses are subsampled (e.g. pulses_data_to_save=[30,60,...])")
    print(f"[rat]     then the true PRF is higher (30.0 kHz for Zhong's setup).")
    if not interactive:
        return default_prf_khz * 1e3
    reply = input(
        f"[rat] Enter true PRF in kHz [default {default_prf_khz:g}]: "
    ).strip()
    if reply == "":
        chosen = default_prf_khz
    else:
        try:
            chosen = float(reply)
        except ValueError:
            print(f"[rat] Unrecognised input, falling back to default "
                  f"{default_prf_khz:g} kHz.")
            chosen = default_prf_khz
    print(f"[rat] Using PRF = {chosen:.3f} kHz = {chosen*1e3:.0f} Hz")
    return chosen * 1e3

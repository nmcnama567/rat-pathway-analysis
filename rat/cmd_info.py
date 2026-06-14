"""`rat info` - quickly inspect a BSON without running the full pipeline.

Answers: "what's in this file?" - timestep count, time range, temperature
range, pulse structure, species list, and the auto-detected PRF.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from . import deps
from .pulse_detect import detect_pulses


def _bson_path_hint(path: str) -> str:
    size = os.path.getsize(path) / (1024 * 1024)
    return f"{path}  ({size:.1f} MiB)"


def run(args) -> int:
    deps.ensure_required()

    # Ensure the pipeline's BSON loader is importable.
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pipeline_dir = os.path.join(project_root, "pipeline")
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    from phase1_load.load_data import read_data_0D

    path = args.bson
    if not os.path.exists(path):
        print(f"[rat info] ERROR: BSON file not found: {path}")
        return 2

    print(f"[rat info] Reading {_bson_path_hint(path)}")
    DATA, LABELS, PD, LPD = read_data_0D(path, pulse_data=True)

    # Combustion-side summary
    t = DATA[:, 0]
    T = DATA[:, 1]
    spec_labels = [lbl for lbl in LABELS if lbl.startswith("X_")]

    print("\n=== Simulation summary ===")
    print(f"  timesteps         : {len(t):,}")
    print(f"  time range        : {t[0]:.6e} s  ->  {t[-1]:.6e} s  "
          f"({(t[-1]-t[0])*1e3:.2f} ms)")
    print(f"  temperature range : {T.min():.2f} K  ->  {T.max():.2f} K  "
          f"(dT = {T.max()-T.min():.2f} K)")
    print(f"  combustion species: {len(spec_labels)}")

    # Plasma-side summary
    if PD.size == 0:
        print("\n=== Plasma data ===")
        print("  (no plasma data - combustion-only simulation)")
    else:
        t_idx = LPD.index("t")
        EN_idx = LPD.index("EN")
        t_pl = PD[:, t_idx]
        EN = PD[:, EN_idx]

        reac_labels = [lbl for lbl in LPD if lbl.startswith("kn_")]
        spec_zd_labels = [lbl for lbl in LPD if lbl.startswith("n_")]

        print("\n=== Plasma data ===")
        print(f"  plasma timesteps  : {len(t_pl):,}")
        print(f"  plasma species    : {len(spec_zd_labels)}")
        print(f"  plasma reactions  : {len(reac_labels)}")
        print(f"  E/N range         : {EN.min():.3f} Td  ->  {EN.max():.3f} Td")

        det = detect_pulses(t_pl, EN, threshold_td=args.threshold_td)
        print("\n=== Pulse detection ===")
        if det.n_pulses == 0:
            print(f"  No pulses detected above E/N = {args.threshold_td} Td.")
            print(f"  Max E/N in trace = {EN.max():.3f} Td.")
            print(f"  -> this looks like a resistor / plasma-off run.")
        else:
            gap_ms = det.period_s * 1e3 if np.isfinite(det.period_s) else float("nan")
            print(f"  E/N threshold  : {args.threshold_td} Td")
            print(f"  edges found    : {det.n_pulses}  "
                  f"({det.first_crossing_s*1e3:.2f} ms -> "
                  f"{det.last_crossing_s*1e3:.2f} ms)")
            if np.isfinite(det.period_s):
                print(f"  edge spacing   : {gap_ms:.3f} ms (gap between saved pulses)")
                # Resolve PRF: explicit --prf wins, otherwise read from TOML
                if args.prf is not None:
                    print(f"  PRF (override) : {args.prf:.3f} kHz  (--prf flag)")
                else:
                    try:
                        from .toml_config import find_prf_hz
                        prf_hz = find_prf_hz(args.bson, verbose=False)
                        print(f"  PRF (TOML)     : {prf_hz/1e3:.3f} kHz  "
                              f"(from input TOML)")
                    except Exception as exc:
                        print(f"  PRF            : (not found; override with --prf)")
                        print(f"  TOML lookup    : {exc}".replace("\n", "\n                   "))

    # Short species preview
    print("\n=== Species (first 15) ===")
    preview = [lbl[2:] for lbl in spec_labels[:15]]
    print(f"  {', '.join(preview)}{' ...' if len(spec_labels) > 15 else ''}")

    print("\n[rat info] done.")
    return 0

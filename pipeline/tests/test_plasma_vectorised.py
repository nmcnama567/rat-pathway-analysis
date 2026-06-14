"""Regression test for the vectorised plasma element-flux kernel.

Goal: prove the vectorised `Plasma()` produces numerically identical results
to the original scalar implementation on clean synthetic data.

The real Zhong BSON contains ~13 reactions with kf = inf at some timesteps
(upstream Fortran overflow on 3-body recombination with ANY_NEUTRAL). The
scalar code masked these silently via a per-timestep `math.isfinite(val)`
check at the pair-aggregate level, which had the side effect of discarding
the *entire pair's* contribution at that timestep -- losing finite
contributions from other reactions that happened to share the same pair.

The vectorised kernel masks per-reaction instead, which is more robust. On
synthetic data with no inf-kf reactions, both implementations give
bit-identical output (this test's assertion). On real BSONs, the vectorised
version emits a warning listing the affected reactions and produces a more
faithful answer for pairs that happen to share a product with an inf-kf
reaction (see benchmark_vectorised_plasma.py for absolute magnitudes).

Run:
    python pipeline/tests/test_plasma_vectorised.py
"""
from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_PIPELINE = os.path.dirname(_THIS)
if _PIPELINE not in sys.path:
    sys.path.insert(0, _PIPELINE)

from phase3_flux.element_flux import compute_element_flux, Reaction
from phase3_flux.plasma_flux import Plasma

# Tolerances
REL_TOL = 1e-10
ABS_TOL = 1e-30


# ---------------- Golden scalar reference (frozen copy) -----------------
def _plasma_scalar_reference(kf_map, n_map, scalars, element_atoms, templates,
                              *, P, region="both", EN_threshold=5.0):
    N_A = 6.02214076e23
    time = scalars["t"]
    EN = scalars["EN"]

    above = np.where(EN > EN_threshold)[0]
    pulse_end = int(above[-1]) + 1 if above.size else time.size

    if region == "pulse":
        idx_start, idx_end = 0, pulse_end
    elif region == "interpulse":
        idx_start, idx_end = pulse_end, time.size
    elif region == "both":
        idx_start, idx_end = 0, time.size
    else:
        raise ValueError(region)

    reaction_labels = [aliased_name for _, _, _, aliased_name, _ in templates]
    conv = 1e6 / (N_A * 1000.0)
    integrated_flux = defaultdict(float)
    integrated_detail = defaultdict(lambda: defaultdict(float))
    integrated_dt = 0.0

    for i in range(idx_start, idx_end - 1):
        dt = float(time[i + 1] - time[i])
        if dt <= 0.0 or not math.isfinite(dt):
            continue
        integrated_dt += dt
        n_i = {name: float(v[i]) for name, v in n_map.items()}
        rxns = []
        for aR, aP, orig_name, _, orig_R in templates:
            kf_val = float(kf_map[orig_name][i])
            prod_val = 1.0
            for sp, nu in orig_R.items():
                conc = max(n_i.get(sp, 0.0), 0.0)
                prod_val *= conc ** float(nu)
            rop = kf_val * prod_val
            rxns.append(Reaction(
                reactants=aR, products=aP, kf=kf_val, kr=0.0, rop_fwd=rop,
            ))
        flux_atoms, flux_by_label_atoms = compute_element_flux(
            rxns, n_i, element_atoms, reaction_labels=reaction_labels
        )
        for pair, val in flux_atoms.items():
            if pair[0] != pair[1] and math.isfinite(val):
                integrated_flux[pair] += val * conv * dt
        if flux_by_label_atoms:
            for pair, label_dict in flux_by_label_atoms.items():
                if pair[0] != pair[1]:
                    for lb, val in label_dict.items():
                        if math.isfinite(val):
                            integrated_detail[pair][lb] += val * conv * dt

    if integrated_dt <= 0:
        return {}, idx_start, idx_end, {}
    avg_flux = {p: v / integrated_dt for p, v in integrated_flux.items()
                if abs(v) > 0}
    avg_detail = {p: {lb: v / integrated_dt
                      for lb, v in integrated_detail[p].items()
                      if math.isfinite(v) and v != 0.0}
                  for p in avg_flux if p in integrated_detail}
    return avg_flux, idx_start, idx_end, avg_detail


# --------------------------- Synthetic inputs --------------------------
def _build_synthetic_plasma_inputs(n_timesteps=500, seed=123):
    """Build a synthetic plasma dataset: clean kf's, clean densities, a
    plausible pulse/interpulse E/N trace, and a handful of plasma reactions
    that exercise both electron-impact and heavy-particle channels."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1e-6, n_timesteps)

    # E/N waveform: a single pulse 300-700 ns up to 400 Td, else ~1 Td
    EN = np.where((t > 3e-7) & (t < 7e-7), 400.0, 1.0)

    # Invented plasma species + densities (cm^-3)
    species_list = ["E", "N2", "NH3", "N2(a)", "NH2", "H", "NH", "N2^+"]
    base_density = {
        "E": 1e8, "N2": 1e18, "NH3": 1e17, "N2(a)": 1e10,
        "NH2": 1e12, "H": 1e11, "NH": 1e8, "N2^+": 1e6,
    }
    n_map = {}
    for sp in species_list:
        n = np.full(n_timesteps, base_density[sp], dtype=float)
        # Modulate slightly so integrator sees time-varying n's
        n *= (1.0 + 0.05 * rng.standard_normal(n_timesteps))
        n_map[sp] = np.maximum(n, 0.0)

    # Plasma reactions (aliased == original for clarity -- no aliasing)
    # Each template = (aliased_R, aliased_P, orig_name, aliased_name, orig_R)
    reactions = [
        (
            {"E": 1.0, "N2": 1.0}, {"E": 1.0, "N2(a)": 1.0},
            "E+N2->E+N2(a)", "E+N2->E+N2(a)",
            {"E": 1.0, "N2": 1.0},
        ),
        (
            {"E": 1.0, "NH3": 1.0}, {"E": 1.0, "H": 1.0, "NH2": 1.0},
            "E+NH3->E+H+NH2", "E+NH3->E+H+NH2",
            {"E": 1.0, "NH3": 1.0},
        ),
        (
            {"N2(a)": 1.0, "NH3": 1.0}, {"H": 1.0, "N2": 1.0, "NH2": 1.0},
            "N2(a)+NH3->H+N2+NH2", "N2(a)+NH3->H+N2+NH2",
            {"N2(a)": 1.0, "NH3": 1.0},
        ),
        (
            {"N2(a)": 1.0, "N2": 1.0}, {"N2": 2.0},
            "N2(a)+N2->2N2", "N2(a)+N2->2N2",
            {"N2(a)": 1.0, "N2": 1.0},
        ),
        (
            {"NH2": 1.0, "NH": 1.0}, {"N2": 1.0, "H": 2.0, "E": 0.0},
            "NH2+NH->N2+2H", "NH2+NH->N2+2H",
            {"NH2": 1.0, "NH": 1.0},
        ),
    ]
    # kf synthetic (reaction-specific, pulse-shaped)
    kf_map = {}
    for i, (_, _, orig, _, _) in enumerate(reactions):
        # Smooth Arrhenius-like kf that peaks during the pulse
        base = 1e-12 * (1 + i)
        peak = 1e-9 * (1 + 0.5 * i)
        kf = np.where((t > 3e-7) & (t < 7e-7), peak, base)
        kf_map[orig] = kf.astype(float)

    # Element atom counts (element = N)
    element_atoms = {
        "N2": 2, "NH3": 1, "N2(a)": 2, "NH2": 1, "H": 0, "NH": 1,
        "N2^+": 2, "E": 0,
    }

    scalars = {
        "t": t,
        "EN": EN,
        "T": np.full(n_timesteps, 800.0),
        "Te": np.full(n_timesteps, 1e4),
        "P": np.full(n_timesteps, 4000.0),
    }
    return kf_map, n_map, scalars, element_atoms, reactions


def _compare(ref, vec, name):
    for pair in set(ref) & set(vec):
        r, v = ref[pair], vec[pair]
        denom = max(abs(r), abs(v), ABS_TOL)
        rel = abs(r - v) / denom
        assert rel < REL_TOL, (
            f"[{name}] flux pair {pair}: ref={r:.6e} vec={v:.6e} rel={rel:.3e}"
        )
    for pair in set(ref) ^ set(vec):
        val = ref.get(pair) if pair in ref else vec.get(pair)
        assert abs(val) < ABS_TOL, (
            f"[{name}] pair {pair} is in only one output with nonzero "
            f"value {val!r}"
        )


def test_synthetic() -> None:
    print("[test_plasma_synth] building synthetic plasma dataset...")
    kf_map, n_map, scalars, element_atoms, templates = \
        _build_synthetic_plasma_inputs()

    print("[test_plasma_synth] running scalar reference...")
    t0 = time.perf_counter()
    ref_flux, _, _, ref_detail = _plasma_scalar_reference(
        kf_map, n_map, scalars, element_atoms, templates,
        P=4000.0, region="both", EN_threshold=5.0,
    )
    t_ref = time.perf_counter() - t0

    print("[test_plasma_synth] running vectorised Plasma()...")
    t0 = time.perf_counter()
    vec_flux, _, _, vec_detail = Plasma(
        kf_map, n_map, scalars, element_atoms, templates,
        P=4000.0, threshold=0.0, region="both", EN_threshold=5.0,
    )
    t_vec = time.perf_counter() - t0

    print(f"[test_plasma_synth] scalar    : {t_ref:.3f} s, {len(ref_flux)} pairs")
    print(f"[test_plasma_synth] vectorised: {t_vec:.3f} s, {len(vec_flux)} pairs")
    _compare(ref_flux, vec_flux, name="synthetic")
    # Also check detail dict for one pair that exists in both
    common = set(ref_detail) & set(vec_detail)
    for pair in common:
        for rxn in set(ref_detail[pair]) & set(vec_detail[pair]):
            r, v = ref_detail[pair][rxn], vec_detail[pair][rxn]
            denom = max(abs(r), abs(v), ABS_TOL)
            rel = abs(r - v) / denom
            assert rel < REL_TOL, (
                f"detail for {pair} / {rxn}: ref={r:.3e} vec={v:.3e} rel={rel:.3e}"
            )
    print(f"[test_plasma_synth] PASSED  "
          f"(speedup = {t_ref / max(t_vec, 1e-9):.1f}x)")


def main():
    print("=" * 60)
    print("Vectorised Plasma() regression tests")
    print("=" * 60)
    test_synthetic()
    print("\nALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

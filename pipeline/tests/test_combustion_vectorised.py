"""Regression test for the vectorised combustion element-flux kernel.

Goal: prove the new `Combustion()` produces identical fluxes to the old
scalar implementation on both synthetic and real simulation data.

Run:
    python -m pipeline.tests.test_combustion_vectorised

Or from the pipeline directory:
    python tests/test_combustion_vectorised.py

The test fails loudly (non-zero exit code, assertion errors) if any
numerical divergence is detected beyond a tight tolerance.
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from typing import Dict, Tuple

import numpy as np

# Make pipeline/ importable whether run as module or script
_THIS = os.path.dirname(os.path.abspath(__file__))
_PIPELINE = os.path.dirname(_THIS)
_ROOT = os.path.dirname(_PIPELINE)
if _PIPELINE not in sys.path:
    sys.path.insert(0, _PIPELINE)

import cantera as ct

from phase3_flux.element_flux import _element_flux_from_rop
from phase3_flux.combustion_flux import Combustion
from utils.species import count_element_atoms_single

# Tolerances
REL_TOL = 1e-10   # bit-identical arithmetic tolerance
ABS_TOL = 1e-30   # for species pairs where both are numerical zero


# ----------------------------------------------------------------
# Golden reference (scalar implementation, cut-and-paste from the
# original combustion_flux.Combustion before vectorisation)
# ----------------------------------------------------------------
def _combustion_reference_scalar(Data, LABELS, element, P, gas):
    """The original scalar implementation, preserved here as a reference
    against which the new vectorised Combustion() must match exactly."""
    t_win = Data[:, 0]
    T_win = Data[:, 1]
    X_win = Data[:, 3:]
    species_names_raw = [lab[2:] for lab in LABELS[3:]]
    gas_name_map = {name.lower(): name for name in gas.species_names}
    element_atoms = {sp: count_element_atoms_single(sp, element)
                     for sp in gas.species_names}
    ct_reactions = gas.reactions()
    rxn_equations = [r.equation for r in ct_reactions]
    integrated_flux = defaultdict(float)
    integrated_detail = defaultdict(lambda: defaultdict(float))
    integrated_dt = 0.0

    for i in range(len(t_win) - 1):
        dt = float(t_win[i + 1] - t_win[i])
        if dt <= 0:
            continue
        X_i = np.array(X_win[i, :], dtype=float)
        X_i = np.nan_to_num(X_i, nan=0.0, posinf=0.0, neginf=0.0)
        X_i[X_i < 0] = 0.0
        s = X_i.sum()
        if s <= 0:
            continue
        X_i /= s
        comp_dict = {}
        for name_raw, x in zip(species_names_raw, X_i):
            key = name_raw.lower()
            if key in gas_name_map:
                comp_dict[gas_name_map[key]] = float(x)
        gas.TPX = float(T_win[i]), P, comp_dict
        rop = gas.net_rates_of_progress
        for r_idx, rxn in enumerate(ct_reactions):
            rate = float(rop[r_idx])
            if rate >= 0:
                src_side, dst_side = rxn.reactants, rxn.products
            else:
                src_side, dst_side = rxn.products, rxn.reactants
                rate = -rate
            edge_flux = _element_flux_from_rop(
                src_side, dst_side, rate, element_atoms)
            for pair, val in edge_flux.items():
                integrated_flux[pair] += val * dt
                integrated_detail[pair][rxn_equations[r_idx]] += val * dt
        integrated_dt += dt

    if integrated_dt <= 0:
        return {}, {}
    avg_flux = {k: v / integrated_dt for k, v in integrated_flux.items()
                if k[0] != k[1] and abs(v) > 0}
    avg_detail = {}
    for pair in avg_flux:
        if pair in integrated_detail:
            avg_detail[pair] = {
                lb: v / integrated_dt
                for lb, v in integrated_detail[pair].items()
                if v != 0.0
            }
    return avg_flux, avg_detail


def _compare_flux_dicts(ref: Dict[Tuple[str, str], float],
                        vec: Dict[Tuple[str, str], float],
                        *, name: str) -> None:
    """Assert that two flux dicts agree to within REL_TOL."""
    # Allow extra keys in vec as long as they are numerical zero
    extra_vec = set(vec) - set(ref)
    for pair in extra_vec:
        assert abs(vec[pair]) < ABS_TOL, (
            f"[{name}] vectorised reports nonzero {vec[pair]:.3e} for {pair} "
            f"which is absent from reference")
    missing_vec = set(ref) - set(vec)
    for pair in missing_vec:
        assert abs(ref[pair]) < ABS_TOL, (
            f"[{name}] reference reports nonzero {ref[pair]:.3e} for {pair} "
            f"which is missing from vectorised")
    # Common pairs -- require tight agreement
    for pair in set(ref) & set(vec):
        r, v = ref[pair], vec[pair]
        denom = max(abs(r), abs(v), ABS_TOL)
        rel = abs(r - v) / denom
        assert rel < REL_TOL, (
            f"[{name}] flux pair {pair}: ref={r:.6e} vec={v:.6e} "
            f"rel_dev={rel:.3e} > {REL_TOL:.0e}")


def _compare_detail_dicts(ref: Dict, vec: Dict, *, name: str) -> None:
    """Compare the per-reaction detail dicts. Same tolerance as flux dicts."""
    for pair in set(ref) & set(vec):
        for rxn in set(ref[pair]) & set(vec[pair]):
            r, v = ref[pair][rxn], vec[pair][rxn]
            denom = max(abs(r), abs(v), ABS_TOL)
            rel = abs(r - v) / denom
            assert rel < REL_TOL, (
                f"[{name}] detail for {pair} reaction {rxn!r}: "
                f"ref={r:.3e} vec={v:.3e} rel_dev={rel:.3e}")


def _build_synthetic_data(gas, n_timesteps: int = 200, *, seed: int = 42):
    """Build a synthetic (Data, LABELS) pair that exercises many reactions.

    Produces a time series that sweeps T from 300 K up to 2000 K (so enough
    Arrhenius reactions light up to stress-test the kernel), with a random
    but normalised composition.
    """
    rng = np.random.default_rng(seed)
    spec_names = gas.species_names
    n_spec = len(spec_names)

    T_arr = np.linspace(300.0, 2000.0, n_timesteps)
    t_arr = np.linspace(0.0, 1e-3, n_timesteps)

    # Seed composition with NH3/O2/N2 as the main species and a sprinkle
    # of radicals so reactions actually fire.
    X = np.zeros((n_timesteps, n_spec))
    for j in range(n_timesteps):
        x = np.zeros(n_spec)
        for sp, mole in [("N2", 0.7), ("O2", 0.15), ("NH3", 0.12)]:
            if sp in spec_names:
                x[spec_names.index(sp)] = mole
        for sp in ("OH", "NH2", "H", "O", "NO", "HNO"):
            if sp in spec_names:
                x[spec_names.index(sp)] = rng.uniform(1e-8, 1e-4)
        x = np.maximum(x, 0.0)
        x /= x.sum()
        X[j, :] = x

    P_arr = np.full(n_timesteps, 4000.0)
    Data = np.column_stack([t_arr, T_arr, P_arr, X])
    LABELS = ["t", "T", "P_avg_inst"] + [f"X_{sp.lower()}" for sp in spec_names]
    return Data, LABELS


def test_synthetic() -> None:
    """Compare the vectorised Combustion() against the scalar reference on
    synthetic data. 200 timesteps is enough to exercise the algebra."""
    print("[test_synthetic] building synthetic dataset...")
    mech_file = os.path.join(_ROOT, "data", "Zhong2023-nh3-corr.yaml")
    gas_ref = ct.Solution(mech_file)
    gas_vec = ct.Solution(mech_file)
    Data, LABELS = _build_synthetic_data(gas_ref, n_timesteps=200)

    print("[test_synthetic] running scalar reference...")
    t0 = time.perf_counter()
    ref_flux, ref_detail = _combustion_reference_scalar(
        Data, LABELS, element="N", P=4000.0, gas=gas_ref)
    t_ref = time.perf_counter() - t0

    print("[test_synthetic] running vectorised Combustion()...")
    t0 = time.perf_counter()
    vec_flux, vec_detail = Combustion(
        idx_start=0,
        idx_end=Data.shape[0],
        threshold=0.0,
        element="N",
        Data=Data,
        LABELS=LABELS,
        flow_type="NetFlow",
        P=4000.0,
        comb_element_atoms=None,
        gas=gas_vec,
    )
    t_vec = time.perf_counter() - t0

    print(f"[test_synthetic] scalar    : {t_ref:.3f} s, {len(ref_flux)} pairs")
    print(f"[test_synthetic] vectorised: {t_vec:.3f} s, {len(vec_flux)} pairs")
    _compare_flux_dicts(ref_flux, vec_flux, name="synthetic")
    _compare_detail_dicts(ref_detail, vec_detail, name="synthetic")
    print(f"[test_synthetic] PASSED  (speedup = {t_ref/max(t_vec, 1e-9):.1f}x)")


def test_real_pulse() -> None:
    """Compare the vectorised Combustion() against the scalar reference on
    one real pulse from the Zhong BSON. Optional -- skips if the BSON is
    not present on disk (e.g. in a fresh checkout before data is staged)."""
    bson_path = os.path.join(_ROOT, "data", "result_a02_b17_c04.bson")
    if not os.path.exists(bson_path):
        print(f"[test_real_pulse] SKIP  ({bson_path} not present)")
        return
    print(f"[test_real_pulse] loading BSON...")
    from phase1_load.load_data import read_data_0D
    from phase1_load.pulse_detection import pulse_numbers, time_search
    from phase2_timeslice import align_combustion_data

    DATA, LABELS, PD, LPD = read_data_0D(bson_path, pulse_data=True)
    t_idx = LPD.index("t"); EN_idx = LPD.index("EN")
    pn = pulse_numbers(PD[:, t_idx], PD[:, EN_idx], 1/30e3, 5.0)
    pn = time_search(pn, PD[:, 0], DATA[:, 0])
    row = 0
    pl_s = int(pn[row, 1]); pl_e = int(pn[row, 2]) + 1
    c_s = int(pn[row, 3]); c_e = int(pn[row, 4]) + 1
    DATA_aligned, _ = align_combustion_data(
        PD[pl_s:pl_e, :], LPD, DATA[c_s:c_e, :], LABELS)

    mech_file = os.path.join(_ROOT, "data", "Zhong2023-nh3-corr.yaml")
    gas_ref = ct.Solution(mech_file)
    gas_vec = ct.Solution(mech_file)
    mech_species_lower = {s.lower() for s in gas_ref.species_names}
    keep = [i for i, lbl in enumerate(LABELS)
            if (not lbl.startswith("X_")) or (lbl[2:].lower() in mech_species_lower)]
    keep_labels = [LABELS[i] for i in keep]
    Data_sub = DATA_aligned[:, keep]

    print(f"[test_real_pulse] {Data_sub.shape[0]} timesteps")
    print(f"[test_real_pulse] running scalar reference...")
    t0 = time.perf_counter()
    ref_flux, ref_detail = _combustion_reference_scalar(
        Data_sub, keep_labels, element="N", P=4000.0, gas=gas_ref)
    t_ref = time.perf_counter() - t0

    print(f"[test_real_pulse] running vectorised Combustion()...")
    t0 = time.perf_counter()
    vec_flux, vec_detail = Combustion(
        idx_start=0,
        idx_end=Data_sub.shape[0],
        threshold=0.0,
        element="N",
        Data=Data_sub,
        LABELS=keep_labels,
        flow_type="NetFlow",
        P=4000.0,
        comb_element_atoms=None,
        gas=gas_vec,
    )
    t_vec = time.perf_counter() - t0

    print(f"[test_real_pulse] scalar    : {t_ref:.3f} s, {len(ref_flux)} pairs")
    print(f"[test_real_pulse] vectorised: {t_vec:.3f} s, {len(vec_flux)} pairs")
    _compare_flux_dicts(ref_flux, vec_flux, name="real_pulse")
    _compare_detail_dicts(ref_detail, vec_detail, name="real_pulse")
    print(f"[test_real_pulse] PASSED  (speedup = {t_ref/max(t_vec, 1e-9):.1f}x)")


def main() -> int:
    print("=" * 60)
    print("Vectorised Combustion() regression tests")
    print("=" * 60)
    test_synthetic()
    test_real_pulse()
    print("")
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

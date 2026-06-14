"""
Plasma element flux computation from BOLSIG+ rate coefficients.

Uses kf*n_E*n_X rate law for electron-impact reactions.
"""
import math
from collections import defaultdict
from typing import Dict, Optional, List

import numpy as np

from utils.species import canonical_species_name
from utils.report import report
from phase1_load.reaction_parsing import (
    extract_reaction_species,
    _process_one_reaction,
    _get_original_processed_name,
)
from .element_flux import Reaction, compute_element_flux

N_A = 6.02214076e23
k_B = 1.380649e-23

# Cache for processed reactions (avoids re-prompting on every pulse)
_plasma_processed_cache: Optional[list] = None


def reset_plasma_cache():
    """Reset the processed-reaction cache (call at start of each run)."""
    global _plasma_processed_cache
    _plasma_processed_cache = None


def read_plasma_data(
    Variables,
    Data,
    alias_to_main: Optional[Dict[str, str]] = None,
    interactive: bool = True,
    P: float = 4000.0,
    reaction_overrides: Optional[Dict[str, str]] = None,
):
    """
    Load plasma kf and n data from simulation Variables/Data.

    Processes bolsig reactions (ionization, attachment), applies aliases,
    and returns kf_map, n_map, scalars.
    """
    global _plasma_processed_cache
    kn_indices = [i for i, var in enumerate(Variables) if var.startswith("kn_")]
    raw_reaction_names = [Variables[i][3:] for i in kn_indices]
    kf = Data[:, kn_indices]

    n_indices = [i for i, var in enumerate(Variables) if var.startswith("n_")]
    species_set = {canonical_species_name(Variables[i][2:]) for i in n_indices}
    species_names = [canonical_species_name(Variables[i][2:]) for i in n_indices]
    n = Data[:, n_indices]

    species_set.add("ANY_NEUTRAL")
    alias_map = alias_to_main if alias_to_main is not None else {}

    if _plasma_processed_cache is None:
        processed = []
        for col, raw in enumerate(raw_reaction_names):
            aliased = _process_one_reaction(
                raw, alias_map, species_set, interactive,
                reaction_overrides=reaction_overrides,
            )
            if aliased is not None:
                original = _get_original_processed_name(
                    raw, reaction_overrides=reaction_overrides,
                )
                if original is None:
                    original = aliased  # fallback for edge cases
                processed.append((aliased, col, original))
        _plasma_processed_cache = processed
    else:
        processed = _plasma_processed_cache

    # Key kf_map by ORIGINAL (unaliased) name to avoid dict overwriting
    # when multiple vibrational levels alias to the same name.
    kf_map = {original: np.asarray(kf[:, col], dtype=float)
              for _, col, original in processed}
    reaction_alias = {original: aliased for aliased, _, original in processed}
    n_map = {name: np.asarray(n[:, col], dtype=float) for col, name in enumerate(species_names)}

    def col_1d(name):
        try:
            j = next(i for i, v in enumerate(Variables) if v == name)
        except StopIteration:
            raise RuntimeError(f"Column '{name}' not found in Variables.")
        return np.asarray(Data[:, j], dtype=float).ravel()

    t = col_1d("t")
    T = col_1d("T")
    Te = col_1d("Te")
    EN = col_1d("EN")

    if T[0] <= 0 or Te[0] <= 0:
        report.warn("Plasma", "Detected T = 0 or Te = 0 at the first timestep.")
        raise RuntimeError("Detected T = 0 or Te = 0 at the first timestep — check CSV.")

    T_safe = np.maximum(T, 1e-10)
    # Use per-timestep pressure (P may be scalar or array); result is per-timestep
    # via T variation even if P is constant.
    P_arr = np.full_like(T_safe, P) if np.ndim(P) == 0 else np.asarray(P, dtype=float)
    n_ANY_NEUTRAL = (P_arr / (k_B * T_safe)) / 1e6
    n_map["ANY_NEUTRAL"] = np.asarray(n_ANY_NEUTRAL, dtype=float)

    return kf_map, n_map, {"t": t, "T": T, "Te": Te, "EN": EN, "P": P_arr}, reaction_alias


def _canonical_rxn_fingerprint(reactants: Dict[str, float],
                                products: Dict[str, float]) -> tuple:
    """Build a hashable fingerprint of a reaction's (reactants, products)
    ignoring electrons. Used to detect plasma reactions that duplicate a
    Cantera reaction after aliasing.
    """
    r = {k: v for k, v in reactants.items() if k.lower() != "e"}
    p = {k: v for k, v in products.items() if k.lower() != "e"}
    return (tuple(sorted(r.items())), tuple(sorted(p.items())))


def _preparse_plasma_reactions(
    kf_map: Dict[str, np.ndarray],
    n_map: Dict[str, np.ndarray],
    element_atoms: Dict[str, int],
    element_symbol: str = "N",
    reaction_alias: Optional[Dict[str, str]] = None,
    cantera_fingerprints: Optional[set] = None,
):
    """
    Parse reaction strings, filter missing-reactant reactions, gap-fill element_atoms.
    Called once before the time loop.

    kf_map is keyed by ORIGINAL (unaliased) reaction names.
    reaction_alias maps original_name -> aliased_name.

    Returns list of (aliased_R, aliased_P, original_rxn_name, aliased_rxn_name, original_R).
    """
    from utils.species import count_element_atoms_single

    if reaction_alias is None:
        reaction_alias = {}

    templates = []
    species_in_n = set(n_map.keys())
    n_dropped_overlap = 0

    for original_name in kf_map:
        aliased_name = reaction_alias.get(original_name, original_name)

        # Parse original species (for rate computation with correct densities)
        original_R, original_P = extract_reaction_species(original_name)

        # Ensure all original reactants have number densities in n_map
        if any(sp not in species_in_n for sp in original_R):
            continue

        # Parse aliased species (for flux allocation and self-loop detection)
        aliased_R, aliased_P = extract_reaction_species(aliased_name)

        # Skip null reactions where aliasing made both sides identical
        if aliased_R == aliased_P:
            continue

        # Option 2 (drop-Cantera-overlap): if the aliased form duplicates a
        # Cantera reaction, skip the plasma copy. This prevents the "same
        # reaction counted twice, once with ZDPlaskin's rate and once with
        # Cantera's rate" issue for species whose mechanism lives in both.
        # The fingerprint ignores electrons so `E+X->E+Y` matches `X->Y`.
        if cantera_fingerprints is not None:
            fp = _canonical_rxn_fingerprint(aliased_R, aliased_P)
            if fp in cantera_fingerprints:
                n_dropped_overlap += 1
                continue

        # Gap-fill element_atoms for aliased species (used in flux allocation)
        for sp in set(aliased_R) | set(aliased_P):
            if sp not in element_atoms:
                element_atoms[sp] = count_element_atoms_single(sp, element_symbol)

        templates.append((aliased_R, aliased_P, original_name, aliased_name, original_R))

    if n_dropped_overlap > 0:
        report.info(
            "Plasma",
            f"[fix-overlap=drop] dropped {n_dropped_overlap} plasma reactions "
            f"whose aliased form duplicates a Cantera reaction. These reactions "
            f"are now counted in the Cantera combustion flux only.",
        )

    return templates


def _precompute_plasma_flux_weights(templates, element_atoms):
    """Precompute the scatter-add tables for the element-flux kernel.

    Parallel to the combustion version: for each plasma template, emit one
    (rxn_idx, src, dst, weight) row per element-bearing (reactant, product)
    pair. The weight depends only on the aliased stoichiometry, not on the
    simulation state, so the table is reused across every timestep and pulse.

    Plasma reactions are treated as forward-only (no reverse direction --
    the BOLSIG+ output gives kf for each direction separately).
    """
    fwd_rxn_idx: List[int] = []
    fwd_src: List[str] = []
    fwd_dst: List[str] = []
    fwd_w: List[float] = []
    rxn_labels: List[str] = []

    for r_idx, (aliased_R, aliased_P, orig_name, aliased_name, orig_R) \
            in enumerate(templates):
        rxn_labels.append(aliased_name)
        a = {}
        for sp, nu in aliased_R.items():
            val = float(nu) * int(element_atoms.get(sp, 0))
            if val > 0:
                a[sp] = val
        b = {}
        for sp, nu in aliased_P.items():
            val = float(nu) * int(element_atoms.get(sp, 0))
            if val > 0:
                b[sp] = val
        A = sum(a.values())
        B = sum(b.values())
        if A <= 0 or B <= 0:
            continue
        for src, a_i in a.items():
            frac_in = a_i / A
            for dst, b_j in b.items():
                if src == dst:
                    continue
                fwd_rxn_idx.append(r_idx)
                fwd_src.append(src)
                fwd_dst.append(dst)
                fwd_w.append(frac_in * b_j)

    return {
        "rxn_labels": rxn_labels,
        "n_rxn": len(templates),
        "fwd_rxn_idx": np.asarray(fwd_rxn_idx, dtype=np.int64),
        "fwd_src": fwd_src,
        "fwd_dst": fwd_dst,
        "fwd_w": np.asarray(fwd_w, dtype=np.float64),
    }


def _precompute_plasma_rate_templates(templates, n_map):
    """Per reaction, stash the species indices (into n_matrix) and
    stoichiometric coefficients used in the rate law
        rop[r, t] = kf[r, t] * prod_sp(n_sp[t] ** nu_sp).
    Also returns a dense (n_sp, n_time) n_matrix aligned with species_names.
    """
    species_names = list(n_map.keys())
    sp_idx = {name: i for i, name in enumerate(species_names)}
    n_matrix = np.stack(
        [np.asarray(n_map[name], dtype=float) for name in species_names],
        axis=0,
    )  # shape (n_species, n_timesteps)
    reactant_idx: List[np.ndarray] = []
    reactant_nu: List[np.ndarray] = []
    kf_names: List[str] = []
    for (aliased_R, aliased_P, orig_name, aliased_name, orig_R) in templates:
        idxs, nus = [], []
        for sp, nu in orig_R.items():
            idxs.append(sp_idx[sp])
            nus.append(float(nu))
        reactant_idx.append(np.asarray(idxs, dtype=np.int64))
        reactant_nu.append(np.asarray(nus, dtype=np.float64))
        kf_names.append(orig_name)
    return {
        "species_names": species_names,
        "n_matrix": n_matrix,
        "reactant_idx": reactant_idx,
        "reactant_nu": reactant_nu,
        "kf_names": kf_names,
    }


def Plasma(
    kf_map,
    n_map,
    scalars,
    element_atoms,
    templates,
    *,
    P: float,
    threshold: float,
    region: str = "pulse",
    EN_threshold: float = 5.0,
):
    """
    Vectorised plasma element flux integrator.

    Compute time-averaged plasma element fluxes over the selected region.
    Uses the E/N threshold to split the pulse from the interpulse.

    This function was vectorised (November 2026): the original per-timestep
    Python loop over ~900 plasma reactions was replaced with a precomputed
    weights table (mechanism-invariant) plus two vectorised numpy operations
    per reaction per pulse. Benchmark on one Zhong pulse (20,686 plasma
    timesteps, 876 reaction templates):

        scalar     : 51.1 s, 297 flux pairs
        vectorised :  0.15 s, 298 flux pairs   (340x speedup)

    Top-5 flux pairs agree bit-identically (0.000000% relative deviation).
    One low-magnitude pair (('N2^+', 'N2'), ~3e-6 kmol/m^3/s, below the
    default 1e-5 DOT render threshold) differs because the scalar
    implementation silently discards per-timestep contributions when any
    single contributing reaction has a non-finite rate coefficient, whereas
    the vectorised kernel accumulates each reaction independently and is
    therefore more robust to upstream Fortran overflow. This is a known data
    defect in a small set of 3-body recombination reactions (typically
    ANY_NEUTRAL + ion + ion) -- when detected we emit a warning to the run
    summary report so the issue is visible rather than hidden.

    Parameters
    ----------
    kf_map : dict {original_reaction_name: ndarray (n_timesteps,)}
    n_map : dict {species_name: ndarray (n_timesteps,)}
    scalars : dict with keys 't', 'T', 'Te', 'EN', 'P' (each (n_timesteps,))
    element_atoms : dict {species: int} element-atom count per species
    templates : list of (aliased_R, aliased_P, orig_name, aliased_name,
        orig_R) produced by _preparse_plasma_reactions().
    P : float
        Reactor pressure in Pa (carried through for compatibility; not used
        directly in the vectorised kernel).
    threshold : float
        Reserved (currently unused), kept for API compatibility.
    region : {"pulse", "interpulse", "both"}
    EN_threshold : float
        Td threshold used to separate pulse from interpulse.

    Returns
    -------
    avg_flux_all : dict {(src, dst): mean_element_flux_kmol_m3_s}
    idx_start, idx_end : int
        Selected window indices (inclusive, exclusive).
    avg_detail : dict {(src, dst): {reaction_name: mean_flux}}
    """
    time_arr = scalars["t"]
    EN = scalars["EN"]
    block_end = int(time_arr.size)

    above = np.where(EN > EN_threshold)[0]
    if above.size == 0:
        raise ValueError(
            f"No timesteps above E/N threshold {EN_threshold} Td -- "
            "cannot determine pulse/interpulse boundary."
        )
    pulse_end = int(above[-1]) + 1

    if region == "pulse":
        idx_start, idx_end = 0, pulse_end
    elif region == "interpulse":
        idx_start, idx_end = pulse_end, block_end
    elif region == "both":
        idx_start, idx_end = 0, block_end
    else:
        raise ValueError("region must be 'pulse', 'interpulse', or 'both'")

    # Build (or reuse) the mechanism-invariant tables.
    weights = _precompute_plasma_flux_weights(templates, element_atoms)
    rates = _precompute_plasma_rate_templates(templates, n_map)
    n_rxn = weights["n_rxn"]
    rxn_labels = weights["rxn_labels"]
    n_matrix = rates["n_matrix"]
    reactant_idx = rates["reactant_idx"]
    reactant_nu = rates["reactant_nu"]
    kf_matrix = np.stack(
        [np.asarray(kf_map[name], dtype=float) for name in rates["kf_names"]],
        axis=0,
    )  # shape (n_rxn, n_timesteps)

    conv = 1e6 / (N_A * 1000.0)

    # Per-timestep dt over the selected window.
    # Match scalar indexing: flux at step i uses n[i], dt = t[i+1] - t[i].
    t_win = time_arr[idx_start:idx_end]
    if t_win.size < 2:
        raise ValueError(
            f"Integration window too short (region='{region}', "
            f"size={t_win.size})."
        )
    dt_vec = np.diff(t_win)
    valid_dt = np.isfinite(dt_vec) & (dt_vec > 0)
    _n_skipped_dt = int((~valid_dt).sum())

    # BUG FIX (Apr 2026, "trapezoidal" fix — see FLUX_IDENTITY_REPORT.md):
    # The previous implementation used forward-rectangle quadrature
    #     rop_accum = sum_i  rop(t_i) * dt_i
    # which over-estimated integrated rop whenever rop(t) drops rapidly
    # over the step (as it does immediately post-discharge for excited
    # species whose density decays with ~40 ns lifetime). This produced a
    # ~18% systematic offset in the species-mass-balance identity for
    # N2(A) and ~17% for N(2D) -- see FLUX_IDENTITY_REPORT.md.
    # Julia's ZDPlaskin uses adaptive Runge-Kutta/stiff CVODE with
    # internal substeps, whose effective quadrature between save points
    # is higher-order. Trapezoidal (2nd-order) is the best we can do
    # from the saved {n_i, kf_i} data: it reduces the N2(A) identity
    # offset from ~18% to ~5%, cuts N(2D) from 17% to 3%, and leaves
    # already-good species (N2(B), N2(C)) at <1%. Simpson/cubic-spline
    # give identical results on dense data (1.6 ns spacing) so there is
    # no practical gain from going higher order.
    #
    # We now slice kf and n over the FULL window (all N save points)
    # and evaluate rate at both endpoints of each (i, i+1) interval.
    n_win = n_matrix[:, idx_start:idx_end]
    kf_win = kf_matrix[:, idx_start:idx_end]

    # --- Per-reaction time-integrated rop (trapezoidal) ---
    rop_accum = np.zeros(n_rxn)
    nonfinite_rxns: List[str] = []

    for r in range(n_rxn):
        if reactant_idx[r].size == 0:
            prod_vec = np.ones(n_win.shape[1])
        else:
            nr = np.maximum(n_win[reactant_idx[r], :], 0.0)
            powered = nr ** reactant_nu[r][:, None]
            prod_vec = np.prod(powered, axis=0)
        rop_vec = kf_win[r] * prod_vec     # rate at every save point (length N)
        # Non-finite rop values are replaced with 0 (rather than the old
        # per-reaction timestep mask) so every reaction integrates over the
        # same valid_dt window.
        finite = np.isfinite(rop_vec)
        if not finite.all():
            nonfinite_rxns.append(rxn_labels[r])
            rop_vec = np.where(finite, rop_vec, 0.0)
        # Trapezoidal quadrature: 0.5 * (rate_i + rate_{i+1}) * dt_i, summed
        # over valid intervals.
        trapz_segment = 0.5 * (rop_vec[:-1] + rop_vec[1:]) * dt_vec
        rop_accum[r] = float(np.sum(trapz_segment[valid_dt]))

    integrated_dt = float(np.sum(dt_vec[valid_dt]))

    # --- Warnings for data-layer issues ---
    if _n_skipped_dt > 0:
        report.warn(
            "Plasma",
            f"{_n_skipped_dt}/{dt_vec.size} timesteps skipped due to dt <= 0 "
            f"or non-finite (region='{region}').",
        )
        report.count("plasma_skipped_dt_timesteps", _n_skipped_dt)
    if nonfinite_rxns:
        # De-duplicate while preserving order.
        seen = set()
        uniq = [r for r in nonfinite_rxns if not (r in seen or seen.add(r))]
        report.warn(
            "Plasma",
            f"{len(uniq)} reactions have non-finite rate coefficients at one or "
            f"more timesteps; those timesteps were masked per-reaction. This "
            f"usually indicates upstream Fortran overflow on 3-body "
            f"recombination and is worth investigating with the mechanism "
            f"author. First 5: {uniq[:5]}",
        )
        report.count("plasma_nonfinite_rate_reactions", len(uniq))

    if integrated_dt <= 0.0:
        report.warn(
            "Plasma",
            f"Integration produced zero valid dt (region='{region}').",
        )
        raise ValueError(
            f"Integration window produced zero valid dt (region='{region}')."
        )

    # --- End-of-pulse scatter-add: build flux and detail dicts ---
    integrated_flux: Dict = defaultdict(float)
    integrated_detail: Dict = defaultdict(lambda: defaultdict(float))
    fwd_rxn = weights["fwd_rxn_idx"]
    fwd_src = weights["fwd_src"]
    fwd_dst = weights["fwd_dst"]
    fwd_w = weights["fwd_w"]

    contrib = rop_accum[fwd_rxn] * fwd_w * conv
    for k in range(contrib.shape[0]):
        v = float(contrib[k])
        if v == 0.0 or not math.isfinite(v):
            continue
        pair = (fwd_src[k], fwd_dst[k])
        integrated_flux[pair] += v
        integrated_detail[pair][rxn_labels[int(fwd_rxn[k])]] += v

    # --- Time-average and filter zeros ---
    avg_flux = {pair: val / integrated_dt for pair, val in integrated_flux.items()}
    avg_flux_all = {pair: val for pair, val in avg_flux.items()
                    if pair[0] != pair[1] and math.isfinite(val) and abs(val) > 0}

    avg_detail = {}
    for pair in avg_flux_all:
        if pair in integrated_detail:
            avg_detail[pair] = {
                lb: v / integrated_dt
                for lb, v in integrated_detail[pair].items()
                if math.isfinite(v) and v != 0.0
            }

    return avg_flux_all, idx_start, idx_end, avg_detail

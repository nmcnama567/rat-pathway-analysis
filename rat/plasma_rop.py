"""Compute plasma-side rate-of-production contributions at a single BSON
timestep, using exactly the same reaction strings and kf/n data that the
ZDPlaskin simulation wrote into the output BSON.

The ROP for a plasma reaction `A + B -> C + D` at a single instant is
    rop_r = kf_r(T, Te) * [A] * [B]     (number density / second, cm^-3 s^-1)
where kf_r is the Bolsig+-derived rate coefficient stored in the BSON as
the kn_<reaction_name> column and [A], [B] are the plasma species number
densities stored as n_<species> columns.

The species-specific rate is nu_net[species] * rop_r, where nu_net is the
net stoichiometric coefficient (products - reactants) for that species in
that reaction. Converting to kmol/m^3/s uses the same `conv = 1e6 / (N_A *
1000)` factor that pipeline/phase3_flux/plasma_flux.py uses so the numbers
are directly comparable with the combustion-side ROP computed by Cantera.

We reuse the existing reaction-string parser (pipeline/phase1_load/
reaction_parsing.py) so that species aliasing, ionisation charge
conservation, and the handling of "(+M)" third-body entries all match the
pipeline's pathway integration exactly. The only difference is that we
evaluate at ONE timestep rather than integrating over a pulse window.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


N_A = 6.02214076e23       # Avogadro
k_B = 1.380649e-23        # Boltzmann [J/K]
CONV_CM3_TO_KMOL_M3 = 1e6 / (N_A * 1000.0)   # same factor used in plasma_flux.py


@dataclass
class PlasmaSnapshot:
    """Everything needed to compute plasma ROP at one timestep."""
    T: float                                                  # K
    P: float                                                  # Pa
    kf_at_t: Dict[str, float]                                 # original -> kf value at this t
    n_at_t: Dict[str, float]                                  # species -> number density (cm^-3)
    templates: List[Tuple] = field(default_factory=list)      # from _preparse_plasma_reactions
    # Each template: (aliased_reactants, aliased_products, orig_name, aliased_name, orig_reactants)


def _ensure_pipeline_on_path() -> None:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pipeline_dir = os.path.join(project_root, "pipeline")
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)


def build_plasma_snapshot(
    PD: np.ndarray,
    LPD: List[str],
    target_t: float,
    T_at_target: float,
    P: float,
    *,
    interactive: bool = False,
) -> Optional[PlasmaSnapshot]:
    """Extract kf and n at the plasma-side timestep closest to target_t.

    Returns None if there's no plasma data (combustion-only BSON)."""
    if PD.size == 0:
        return None
    _ensure_pipeline_on_path()
    from phase1_load.reaction_parsing import (
        _process_one_reaction, _get_original_processed_name,
    )
    from phase3_flux.plasma_flux import _preparse_plasma_reactions
    from utils.species import canonical_species_name, count_element_atoms_single

    # --- find closest PD index to target_t ---
    t_idx = LPD.index("t")
    t_plasma = PD[:, t_idx]
    idx = int(np.searchsorted(t_plasma, target_t))
    idx = min(max(idx, 0), PD.shape[0] - 1)

    # --- pull kn_* and n_* values at this index ---
    # Use the PROCESSED reaction name (from _get_original_processed_name) as
    # the dict key so it matches what _preparse_plasma_reactions emits as
    # template[2] ("orig_name"). The raw BSON column name is e.g.
    # "bolsig:NH3->NH3(V2)" but the processed form is "E+NH3->E+NH3(v2)".
    kn_cols = [(i, LPD[i][3:]) for i, lbl in enumerate(LPD) if lbl.startswith("kn_")]
    n_cols = [(i, canonical_species_name(LPD[i][2:])) for i, lbl in enumerate(LPD)
              if lbl.startswith("n_")]
    kf_at_t: Dict[str, float] = {}
    for col, raw_name in kn_cols:
        kf_val = float(PD[idx, col])
        processed = _get_original_processed_name(raw_name, reaction_overrides={})
        key = processed if processed is not None else raw_name
        kf_at_t[key] = kf_val
    n_at_t: Dict[str, float] = {name: float(PD[idx, col]) for col, name in n_cols}

    # Derive ANY_NEUTRAL density from ideal gas at the combustion-side T.
    # (Matches pipeline/phase3_flux/plasma_flux.py read_plasma_data)
    T_safe = max(T_at_target, 1e-10)
    n_any_neutral = (P / (k_B * T_safe)) / 1e6   # cm^-3
    n_at_t["ANY_NEUTRAL"] = n_any_neutral

    # --- parse reactions (names, reactants, products, aliasing) ---
    species_set = set(n_at_t.keys())
    alias_map: Dict[str, str] = {}
    reaction_overrides: Dict[str, str] = {}

    processed = []
    for _col, raw_name in kn_cols:
        aliased = _process_one_reaction(
            raw_name, alias_map, species_set, interactive=interactive,
            reaction_overrides=reaction_overrides,
        )
        if aliased is None:
            continue
        original = _get_original_processed_name(raw_name, reaction_overrides=reaction_overrides)
        if original is None:
            original = aliased
        processed.append((aliased, original))

    reaction_alias = {orig: aliased for aliased, orig in processed}

    # _preparse_plasma_reactions expects kf_map as {original: ndarray}.  We
    # feed it a 1-element array; it only uses kf for book-keeping here.
    kf_map = {orig: np.asarray([kf_at_t.get(orig, 0.0)]) for _, orig in processed}
    n_map = {name: np.asarray([v]) for name, v in n_at_t.items()}

    # Build element_atoms for 'N' (only used by _preparse to gap-fill aliased
    # species; rat rop doesn't care about N-flux allocation, so the element
    # choice is cosmetic here).
    element_atoms = {sp: count_element_atoms_single(sp, "N") for sp in n_at_t}

    templates = _preparse_plasma_reactions(
        kf_map, n_map, element_atoms, "N", reaction_alias=reaction_alias,
    )

    return PlasmaSnapshot(
        T=T_at_target, P=P,
        kf_at_t=kf_at_t, n_at_t=n_at_t, templates=templates,
    )


def compute_plasma_signed_rop(
    snapshot: PlasmaSnapshot,
    species: str,
) -> List[Tuple[str, float]]:
    """Return [(reaction_equation, signed_rate_kmol_m3_s), ...] for every
    plasma reaction that either produces or consumes `species`.

    Signed rate uses `nu_net[species] * rop`:
      - positive  => reaction NET PRODUCES species
      - negative  => reaction NET CONSUMES species

    Output is ready to be merged with the Cantera combustion-side ROP list
    computed separately."""
    results: List[Tuple[str, float]] = []
    species_lower = species.lower()

    for (aliased_R, aliased_P, orig_name, aliased_name, orig_R) in snapshot.templates:
        # Stoichiometric change for target species (uses ALIASED stoichiometry
        # because that's what the pathway diagram uses; also what Cantera
        # species names match on).
        nu_r = 0.0
        nu_p = 0.0
        for sp, nu in aliased_R.items():
            if sp.lower() == species_lower:
                nu_r += float(nu)
        for sp, nu in aliased_P.items():
            if sp.lower() == species_lower:
                nu_p += float(nu)
        nu_net = nu_p - nu_r
        if nu_net == 0.0:
            continue  # species not involved in this reaction

        # rop = kf * product_over_reactants(n^nu)   (uses ORIGINAL reactants
        # because n_map is keyed by original unaliased names)
        kf = snapshot.kf_at_t.get(orig_name, 0.0)
        if not np.isfinite(kf) or kf == 0.0:
            continue
        prod = 1.0
        for sp, nu in orig_R.items():
            conc = max(snapshot.n_at_t.get(sp, 0.0), 0.0)
            prod *= conc ** float(nu)
        rop_cm3 = kf * prod                   # cm^-3 s^-1
        if not np.isfinite(rop_cm3) or rop_cm3 == 0.0:
            continue

        # Convert to kmol/m^3/s and apply stoichiometric factor
        signed_rate = nu_net * rop_cm3 * CONV_CM3_TO_KMOL_M3
        if signed_rate == 0.0:
            continue
        results.append((aliased_name, float(signed_rate)))

    return results

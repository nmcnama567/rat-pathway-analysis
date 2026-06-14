"""
PFA percentage breakdown per species, comparable to Zhong2023 Figures 3/5/8.

For each species with tracked-element atoms:
  - Total production = sum of all incoming fluxes
  - Total consumption = sum of all outgoing fluxes
  - Per-reaction percentage of production and consumption
"""
from typing import Dict, Tuple


def pfa_species_breakdown(
    combined_flux: Dict[Tuple[str, str], float],
    combined_detail: Dict[Tuple[str, str], Dict[str, float]],
    element_atoms: Dict[str, int],
    element_symbol: str = "N",
    top_n: int = 10,
    min_pct: float = 0.5,
) -> str:
    """
    Build a human-readable PFA breakdown string.

    For each species that carries tracked-element atoms, shows:
      Production:
        XX% from reaction A (source species S1)
      Consumption:
        XX% via reaction C (to species D1)

    Parameters
    ----------
    combined_flux : dict
        {(src, dst): flux_value} aggregate flux.
    combined_detail : dict
        {(src, dst): {reaction_label: flux}} per-reaction breakdown.
    element_atoms : dict
        {species: n_atoms} element atom counts.
    element_symbol : str
        Element being tracked (for display).
    top_n : int
        Number of top reactions to show per species.

    Returns
    -------
    str
        Formatted PFA breakdown text.
    """
    production = {}
    consumption = {}
    prod_detail = {}
    cons_detail = {}

    for (src, dst), flux in combined_flux.items():
        if src == dst:
            continue
        production[dst] = production.get(dst, 0.0) + abs(flux)
        consumption[src] = consumption.get(src, 0.0) + abs(flux)

    for (src, dst), rxn_dict in combined_detail.items():
        if src == dst:
            continue
        for rxn_label, flux in rxn_dict.items():
            key_prod = f"{rxn_label} (from {src})"
            prod_detail.setdefault(dst, {})
            prod_detail[dst][key_prod] = (
                prod_detail[dst].get(key_prod, 0.0) + abs(flux)
            )
            key_cons = f"{rxn_label} (to {dst})"
            cons_detail.setdefault(src, {})
            cons_detail[src][key_cons] = (
                cons_detail[src].get(key_cons, 0.0) + abs(flux)
            )

    all_species = sorted(
        set(production.keys()) | set(consumption.keys()),
        key=lambda s: -(production.get(s, 0) + consumption.get(s, 0)),
    )

    lines = [
        f"PFA Breakdown (element: {element_symbol})",
        "=" * 70,
    ]

    for sp in all_species:
        n_atoms = element_atoms.get(sp, 0)
        if n_atoms == 0:
            continue

        lines.append("")
        lines.append("=" * 70)
        lines.append(f"  {sp}  ({n_atoms} {element_symbol}-atom(s))")
        lines.append("=" * 70)

        total_prod = production.get(sp, 0.0)
        if total_prod > 0 and sp in prod_detail:
            lines.append(f"  PRODUCTION (total = {total_prod:.4e} kmol/m3/s):")
            sorted_p = sorted(prod_detail[sp].items(), key=lambda kv: -kv[1])
            for rxn, f in sorted_p[:top_n]:
                pct = 100.0 * f / total_prod
                if pct > min_pct:
                    lines.append(f"    {pct:5.1f}%  {rxn}")

        total_cons = consumption.get(sp, 0.0)
        if total_cons > 0 and sp in cons_detail:
            lines.append(f"  CONSUMPTION (total = {total_cons:.4e} kmol/m3/s):")
            sorted_c = sorted(cons_detail[sp].items(), key=lambda kv: -kv[1])
            for rxn, f in sorted_c[:top_n]:
                pct = 100.0 * f / total_cons
                if pct > min_pct:
                    lines.append(f"    {pct:5.1f}%  {rxn}")

    return "\n".join(lines)

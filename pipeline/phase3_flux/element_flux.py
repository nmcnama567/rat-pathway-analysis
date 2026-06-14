"""
Element flux computation from reaction stoichiometry and rate of progress.

Allocates element flux proportionally from reactants to products.
"""
from collections import defaultdict
from typing import List, Dict, Tuple, Optional



def _element_flux_from_rop(
    reactants: Dict[str, float],
    products: Dict[str, float],
    rop: float,
    element_atoms: Dict[str, int],
) -> Dict[Tuple[str, str], float]:
    """
    Given one reaction's stoichiometry and rate of progress, compute element flux
    between each (reactant, product) pair.
    """
    a = {}
    for sp, nu in reactants.items():
        val = float(nu) * int(element_atoms.get(sp, 0))
        if val > 0:
            a[sp] = val

    b = {}
    for sp, nu in products.items():
        val = float(nu) * int(element_atoms.get(sp, 0))
        if val > 0:
            b[sp] = val

    A = sum(a.values())
    B = sum(b.values())
    if A <= 0 or B <= 0:
        return {}

    result = {}
    for i, a_i in a.items():
        frac_in = a_i / A
        for j, b_j in b.items():
            F_ij = rop * frac_in * b_j
            result[(i, j)] = result.get((i, j), 0.0) + F_ij
    return result


class Reaction:
    """Reaction with reactants, products, and forward rate constant."""

    def __init__(
        self,
        reactants: Dict[str, float],
        products: Dict[str, float],
        kf: float,
        kr: Optional[float] = None,
        Keq: Optional[float] = None,
        net_rate: Optional[float] = None,
        rop_fwd: Optional[float] = None,
    ):
        self.reactants = dict(reactants)
        self.products = dict(products)
        self.kf = float(kf)
        self.kr = None if kr is None else float(kr)
        self.Keq = None if Keq is None else float(Keq)
        self.net_rate = None if net_rate is None else float(net_rate)
        self.rop_fwd = None if rop_fwd is None else float(rop_fwd)


def compute_element_flux(
    reactions: List[Reaction],
    n: Dict[str, float],
    element_atoms: Dict[str, int],
    *,
    require_nonnegative: bool = True,
    reaction_labels: Optional[List[str]] = None,
) -> Tuple[Dict[Tuple[str, str], float], Optional[Dict[Tuple[str, str], Dict[str, float]]]]:
    """
    Compute element flux from reactions using mass-action rate law.

    Ionization: E+NH3->NH3^+ + 2E uses k*n_E*n_NH3.
    Attachment: E+O2->O2^- uses k*n_E*n_O2.

    Returns (flux_total, flux_by_label).
    """
    flux = defaultdict(float)
    flux_by_label: Optional[Dict[Tuple[str, str], Dict[str, float]]] = (
        defaultdict(lambda: defaultdict(float)) if reaction_labels is not None else None
    )

    for rxn_idx, rxn in enumerate(reactions):
        rxn_label = reaction_labels[rxn_idx] if reaction_labels else None

        a = {}
        for sp, nu in rxn.reactants.items():
            atoms = int(element_atoms.get(sp, 0))
            val = float(nu) * atoms
            if val > 0:
                a[sp] = val

        b = {}
        for sp, nu in rxn.products.items():
            atoms = int(element_atoms.get(sp, 0))
            val = float(nu) * atoms
            if val > 0:
                b[sp] = val

        A = sum(a.values())
        if A <= 0:
            continue

        if rxn.rop_fwd is not None:
            rop = rxn.rop_fwd
        else:
            prod_val = 1.0
            for sp, nu in rxn.reactants.items():
                conc = n.get(sp, 0.0)
                if conc <= 0:
                    conc = 0.0
                prod_val *= conc ** float(nu)
            rop = rxn.kf * prod_val

        for i, a_i in a.items():
            frac_in = a_i / A
            for j, b_j in b.items():
                F_ij = rop * frac_in * b_j
                if require_nonnegative and F_ij < 0:
                    pass
                flux[(i, j)] += F_ij
                if flux_by_label is not None and rxn_label is not None:
                    flux_by_label[(i, j)][rxn_label] += F_ij

    if flux_by_label is not None:
        flux_by_label = {k: dict(v) for k, v in flux_by_label.items()}
    return dict(flux), flux_by_label

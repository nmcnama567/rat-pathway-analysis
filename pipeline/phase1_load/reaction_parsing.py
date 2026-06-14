"""
Reaction string parsing, alias replacement, charge balance, ionization/attachment handling.

Handles bolsig electron-impact reactions: ionization (E+X->Y^+ + 2E) and attachment (E+X->Y^-).
"""
import re
from collections import defaultdict
from typing import Dict, Tuple, Optional

from utils.species import canonical_species_name


def apply_alias_replacements(reaction_str: str, alias_to_main: Dict[str, str]) -> str:
    """Replace alias species with main species from grouped_species."""
    if not alias_to_main:
        return reaction_str
    reaction_str = re.sub(
        r"\(([^)]*)\)",
        lambda m: "(" + m.group(1).replace(",", ".") + ")",
        reaction_str
    )
    arrows = re.split(r"(<=>|=>|->|→|↔)", reaction_str)
    term_re = re.compile(
        r"^\s*(?:(\d+(?:\.\d+)?)\s*)?([A-Za-z][A-Za-z0-9\(\)\^\+\-\|\'\.\-_]*)\s*$"
    )
    parts = []
    for chunk in arrows:
        if re.match(r"<=>|=>|->|→|↔", chunk):
            parts.append(chunk)
            continue
        terms = chunk.split("+")
        new_terms = []
        for t in terms:
            t = t.strip()
            if not t:
                continue
            m = term_re.match(t)
            if not m:
                new_terms.append(t)
                continue
            sp = canonical_species_name(m.group(2))
            sp = alias_to_main.get(sp, sp)
            coeff = m.group(1)
            new_terms.append((f"{coeff}{sp}" if coeff else sp))
        parts.append("+".join(new_terms))
    return "".join(parts)


def get_species_charge(sp: str) -> int:
    """Charge of species: ^+ / + => +1, ^- / - => -1, E/e => -1, else 0."""
    if sp in ("E", "e"):
        return -1
    if "^+" in sp or (sp.endswith("+") and sp not in ("E", "e")):
        return 1
    if "^-" in sp or sp.endswith("-"):
        return -1
    return 0


def balance_charge(
    reactants: Dict[str, float],
    products: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Add electrons to balance charge. Returns (reactants, products)."""
    Q_react = sum(nu * get_species_charge(sp) for sp, nu in reactants.items())
    Q_prod = sum(nu * get_species_charge(sp) for sp, nu in products.items())
    delta = Q_react - Q_prod
    if delta == 0:
        return reactants, products
    r = dict(reactants)
    p = dict(products)
    if delta > 0:
        p["E"] = p.get("E", 0) + delta
    else:
        r["E"] = r.get("E", 0) + abs(delta)
    return r, p


def _rebuild_reaction_string(reactants: Dict[str, float], products: Dict[str, float]) -> str:
    """Format reactants and products as 'A+B->C+D' (coefficient only when != 1)."""
    def side_str(d: dict) -> str:
        parts = []
        for sp, nu in sorted(d.items()):
            nu = float(nu)
            if nu == 1:
                parts.append(sp)
            else:
                parts.append(f"{int(nu) if nu == int(nu) else nu}{sp}")
        return "+".join(parts)
    return f"{side_str(reactants)}->{side_str(products)}"


def _add_e_to_both_sides(reaction_str: str) -> str:
    """Add E to both reactant and product sides (for bolsig electron-impact)."""
    arrows = re.split(r"(<=>|=>|->|→|↔)", reaction_str)
    if len(arrows) < 2:
        return reaction_str
    left = arrows[0].strip()
    arrow = arrows[1] if len(arrows) > 1 else "->"
    right = arrows[2].strip() if len(arrows) > 2 else ""
    left = "E+" + left if left else "E"
    right = "E+" + right if right else "E"
    return left + arrow + right


def extract_reaction_species(reaction_string: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Extract reactants and products from a reaction string.

    Handles duplicate species, coefficients, fractional coefficients.
    Returns (reactants_dict, products_dict).
    """
    reaction_string = re.sub(
        r"\(([^)]*)\)",
        lambda m: "(" + m.group(1).replace(",", ".") + ")",
        reaction_string
    )
    arrows = r"<=>|=>|->|→|↔|="
    sides = re.split(arrows, reaction_string)

    term_re = re.compile(
        r"^\s*(?:(\d+(?:\.\d+)?)\s*)?([A-Za-z][A-Za-z0-9\(\)\^\+\-\|\'\.\-_]*)\s*$"
    )

    def parse_side(side: str):
        out = defaultdict(float)
        for term in side.split("+"):
            term = term.strip()
            if not term:
                continue
            m = term_re.match(term)
            if not m:
                continue
            coeff = float(m.group(1)) if m.group(1) else 1.0
            sp = canonical_species_name(m.group(2))
            out[sp] += coeff
        return dict(out)

    return parse_side(sides[0]), parse_side(sides[1])


def _get_original_processed_name(
    raw: str,
    reaction_overrides: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    Process a raw reaction: strip eV terms and bolsig prefix, add E for
    electron-impact, handle ionization/attachment and charge balance, but
    do NOT apply alias replacements.  Returns the reaction string with
    original species names, or None if parsing fails.
    """
    EV_pattern = re.compile(
        r"\+\s*[^+]*?_?EV\b|\(\s*[^)]*?EV\s*\)", re.IGNORECASE
    )
    bolsig_pattern = re.compile(r"^bolsig:\s*", re.IGNORECASE)

    # Apply override if available (dissociative excitation fix)
    if reaction_overrides and raw in reaction_overrides:
        cleaned = reaction_overrides[raw]
    else:
        is_bolsig = raw.lower().startswith("bolsig:")
        cleaned = EV_pattern.sub("", raw).strip()
        if is_bolsig:
            cleaned = bolsig_pattern.sub("", cleaned).strip()
            cleaned = _add_e_to_both_sides(cleaned)

    try:
        reactants, products = extract_reaction_species(cleaned)
    except Exception:
        return None
    if not reactants or not products:
        return None

    has_e_reactant = any(sp in ("E", "e") for sp in reactants)
    pos_ion = any(get_species_charge(p) > 0 for p in products)
    neg_ion = (
        any(get_species_charge(p) < 0 for p in products if p not in ("E", "e"))
        and not any(get_species_charge(p) > 0 for p in products)
    )
    if has_e_reactant:
        if pos_ion:
            products.pop("E", None)
            products.pop("e", None)
            products["E"] = 2
        elif neg_ion:
            products.pop("E", None)
            products.pop("e", None)
        else:
            reactants, products = balance_charge(reactants, products)
    else:
        reactants, products = balance_charge(reactants, products)

    return _rebuild_reaction_string(reactants, products)


def _process_one_reaction(
    raw: str,
    alias_to_main: Dict[str, str],
    species_set: set,
    interactive: bool,
    reaction_overrides: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    Process one reaction: strip, alias, ionization/attachment or charge balance, validate.

    Ionization: E+X -> Y^+ + 2E. Attachment: E+X -> Y^- (no E on product).
    Returns processed string or None (skip).
    """
    EV_pattern = re.compile(
        r"\+\s*[^+]*?_?EV\b|\(\s*[^)]*?EV\s*\)",
        re.IGNORECASE
    )
    bolsig_pattern = re.compile(r"^bolsig:\s*", re.IGNORECASE)

    # Apply override if available (dissociative excitation fix)
    used_override = bool(reaction_overrides and raw in reaction_overrides)
    if used_override:
        current = reaction_overrides[raw]
    else:
        current = raw
    while True:
        is_bolsig = current.lower().startswith("bolsig:")
        cleaned = EV_pattern.sub("", current).strip()
        if is_bolsig:
            cleaned = bolsig_pattern.sub("", cleaned).strip()
            cleaned = _add_e_to_both_sides(cleaned)
        cleaned = apply_alias_replacements(cleaned, alias_to_main)
        try:
            reactants, products = extract_reaction_species(cleaned)
        except Exception:
            reactants, products = {}, {}
        if not reactants and not products:
            if interactive:
                print(f"\n[UNCLASSIFIED] Could not process: {raw}")
                user = input("Could not process. Enter corrected reaction string (or 'skip' to exclude): ").strip()
                if user.lower() == "skip":
                    return None
                current = user
                continue
            return None
        # Ionization: E+X -> Y^+ + 2E; Attachment: E+X -> Y^- (no E on product)
        has_e_reactant = any(sp in ("E", "e") for sp in reactants)
        pos_ion = any(get_species_charge(p) > 0 for p in products)
        neg_ion = (
            any(get_species_charge(p) < 0 for p in products if p not in ("E", "e"))
            and not any(get_species_charge(p) > 0 for p in products)
        )
        if has_e_reactant:
            if pos_ion:
                products.pop("E", None)
                products.pop("e", None)
                products["E"] = 2
            elif neg_ion:
                products.pop("E", None)
                products.pop("e", None)
            else:
                reactants, products = balance_charge(reactants, products)
        else:
            reactants, products = balance_charge(reactants, products)
        cleaned = _rebuild_reaction_string(reactants, products)
        try:
            r2, p2 = extract_reaction_species(cleaned)
        except Exception:
            r2, p2 = {}, {}
        all_sp = set(r2.keys()) | set(p2.keys())
        # Override products come from .inp file — skip species_set validation
        # (they don't need n_ columns; rate uses original reactant densities)
        missing = [] if used_override else [s for s in all_sp if s not in species_set]
        if missing:
            if interactive:
                print(f"\n[UNCLASSIFIED] Could not process: {raw}")
                user = input("Could not process. Enter corrected reaction string (or 'skip' to exclude): ").strip()
                if user.lower() == "skip":
                    return None
                current = user
                continue
            return None
        return cleaned

"""
Species naming and element counting utilities.

Canonicalizes species names for consistent matching between reaction parsing,
n_* columns, and element counting. Provides element-atom counting for flux allocation.
"""
import re


def canonical_species_name(name: str) -> str:
    """
    Canonicalize species naming so reaction parsing, n_* columns, and element counting agree.

    Current convention:
    - Replace commas inside parentheses with '.'  e.g. O2(A,B,C) -> O2(A.B.C)
    - Lowercase content inside parentheses so N2(A3,V0-4) and N2(A3,v0-4) match
    - Trim whitespace
    - Normalize trailing '^' to '^+' (matches existing parser behavior)
    """
    s = str(name).strip()
    s = re.sub(
        r"\(([^)]*)\)",
        lambda m: "(" + m.group(1).replace(",", ".").lower() + ")",
        s
    )
    if s.endswith("^"):
        s = s + "+"
    return s


def count_element_atoms(species_names, element: str) -> dict:
    """
    Count atoms of `element` in each species name.

    Removes parentheses content and charge symbols before counting.
    Returns dict mapping species_name -> atom count.
    """
    element_atoms = {}
    el_regex = re.compile(rf"{element}(\d*)")
    for sp in species_names:
        if sp == "ANY_NEUTRAL":
            element_atoms[sp] = 0
            continue
        cleaned = re.sub(r"\([^)]*\)", "", sp)  # Remove parentheses content
        cleaned = re.sub(r"\^?[+-]", "", cleaned)  # Remove charge symbols
        count = 0
        for match in el_regex.findall(cleaned):
            if match == "":
                count += 1
            else:
                count += int(match)
        element_atoms[sp] = count
    return element_atoms


def count_element_atoms_single(sp: str, element: str) -> int:
    """
    Count atoms of `element` in a single species name.

    Tolerant of excited-state annotations like N2(A), NH3(V2), charges, etc.
    Returns 0 for ANY_NEUTRAL (third-body placeholder).
    """
    sp = canonical_species_name(sp)
    if sp == "ANY_NEUTRAL":
        return 0
    cleaned = re.sub(r"\([^)]*\)", "", sp)
    cleaned = re.sub(r"\^?[+-]", "", cleaned)
    el_regex = re.compile(rf"{element}(\d*)")
    count = 0
    for match in el_regex.findall(cleaned):
        if match == "":
            count += 1
        else:
            count += int(match)
    return int(count)

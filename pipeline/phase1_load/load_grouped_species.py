"""
Load grouped species alias mappings from grouped_species.txt
and reaction overrides from reaction_overrides.txt.

Each row: main_species alias1 alias2 ...
Used to map bolsig reaction species to canonical names.
"""
import os
from typing import Dict

from utils.species import canonical_species_name


def load_grouped_species(filepath: str) -> Dict[str, str]:
    """
    Load grouped_species.txt.

    Returns
    -------
    alias_to_main : Dict[alias_canonical, main_canonical]
    """
    alias_to_main = {}
    if not os.path.exists(filepath):
        return alias_to_main
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            if len(tokens) < 2:
                continue
            main = canonical_species_name(tokens[0])
            for alias in tokens[1:]:
                alias_canon = canonical_species_name(alias)
                alias_to_main[alias_canon] = main
    return alias_to_main


def load_reaction_overrides(filepath: str) -> Dict[str, str]:
    """
    Load reaction_overrides.txt.

    Maps BSON kn_ column suffixes (BOLSIG labels) to the correct reaction
    string when the BOLSIG label does not reflect the true products
    (e.g. dissociative excitation).

    Format: ``bolsig:NH3=>NH3(E2)<TAB>E+NH3->E+NH+H2``

    Returns
    -------
    overrides : Dict[raw_key, reaction_string]
    """
    overrides: Dict[str, str] = {}
    if not os.path.exists(filepath):
        return overrides
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            key = parts[0].strip()
            value = parts[1].strip()
            overrides[key] = value
    return overrides

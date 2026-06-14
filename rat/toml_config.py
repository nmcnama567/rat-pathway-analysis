"""Auto-discover simulation metadata (currently: PRF) from the TOML input
file that produced a BSON output. The user should never have to type
--prf: the number is an input to the simulation, so it belongs with the
simulation, not the analysis CLI.

Lookup order, given a BSON at path/to/OUTDIR/result_<stem>.bson:
  1. path/to/OUTDIR/input_<stem>.toml
  2. path/to/OUTDIR/../input_<stem>.toml
  3. path/to/OUTDIR/../configs/input_<stem>.toml
  4. Any TOML in path/to/OUTDIR (or the project data/ folder) whose
     run_name field equals the BSON's stem.
  5. Escape hatch: a RAT_TOML_PATH env var pointing at any TOML.

If nothing is found we raise a clear TomlLookupError listing what we
tried, rather than silently falling back to a default -- the whole point
of this module is to stop guessing PRF. A caller that truly wants to
override can catch the error and use a value they know. The CLI maps
this into a user-facing message telling them to place the TOML next to
the BSON.

Supported Python: 3.11+ (uses the stdlib `tomllib`).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

try:
    import tomllib           # Python 3.11+
except ImportError:                      # pragma: no cover
    import tomli as tomllib  # fallback for 3.10


class TomlLookupError(RuntimeError):
    """Raised when no TOML input file could be found for a given BSON."""


def _bson_stem(bson_path: os.PathLike) -> str:
    """'.../result_a02_b17_c04.bson' -> 'a02_b17_c04'."""
    stem = Path(bson_path).stem
    if stem.startswith("result_"):
        stem = stem[len("result_"):]
    return stem


def _candidate_toml_paths(bson_path: os.PathLike) -> List[Path]:
    """Return an ordered list of TOML paths to try (may or may not exist)."""
    env = os.environ.get("RAT_TOML_PATH")
    bson = Path(bson_path).resolve()
    stem = _bson_stem(bson)
    parent = bson.parent
    cands: List[Path] = []
    if env:
        cands.append(Path(env).resolve())
    # Typical patterns
    cands += [
        parent / f"input_{stem}.toml",
        parent.parent / f"input_{stem}.toml",
        parent.parent / "configs" / f"input_{stem}.toml",
        # Common project-data location: <project>/data/input_<stem>.toml
        Path.cwd() / "data" / f"input_{stem}.toml",
        Path.cwd() / "sweep" / "configs" / f"input_{stem}.toml",
    ]
    # De-duplicate while preserving order
    seen = set()
    uniq: List[Path] = []
    for p in cands:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(rp)
    return uniq


def _scan_for_matching_run_name(bson_path: os.PathLike) -> Optional[Path]:
    """Fallback: scan `data/`, the BSON's dir, and `sweep/configs/` for any
    TOML whose `run_name` equals the BSON's own run_name (`result_<stem>`)."""
    bson = Path(bson_path).resolve()
    target_run_name = bson.stem  # e.g. "result_a02_b17_c04"

    scan_dirs = [
        bson.parent,
        bson.parent.parent,
        Path.cwd() / "data",
        Path.cwd() / "sweep" / "configs",
    ]
    seen = set()
    for d in scan_dirs:
        if not d.is_dir():
            continue
        if d in seen:
            continue
        seen.add(d)
        for toml in sorted(d.glob("*.toml")):
            try:
                with open(toml, "rb") as f:
                    data = tomllib.load(f)
            except Exception:
                continue
            if str(data.get("run_name", "")).strip() == target_run_name:
                return toml
    return None


def find_prf_hz(bson_path: os.PathLike, *, verbose: bool = True) -> float:
    """Return the PRF (in Hz) from the TOML that produced the BSON.

    Raises TomlLookupError if no TOML could be found. The error message
    lists every path we tried so the user can pick one and move it into
    place.
    """
    tried: List[Path] = []
    for p in _candidate_toml_paths(bson_path):
        tried.append(p)
        if p.is_file():
            with open(p, "rb") as f:
                data = tomllib.load(f)
            prf = data.get("PRF")
            if prf is not None:
                if verbose:
                    print(f"[rat] PRF = {float(prf)/1e3:.3f} kHz "
                          f"(from {p.name})")
                return float(prf)

    # Last chance: scan for a TOML whose run_name matches
    match = _scan_for_matching_run_name(bson_path)
    if match is not None:
        with open(match, "rb") as f:
            data = tomllib.load(f)
        prf = data.get("PRF")
        if prf is not None:
            if verbose:
                print(f"[rat] PRF = {float(prf)/1e3:.3f} kHz "
                      f"(from {match} by run_name match)")
            return float(prf)

    # Nothing worked -- fail with a clear map of what was tried
    msg = [
        f"Could not locate the input TOML for BSON: {bson_path}",
        "  Tried (in order):",
    ]
    for p in tried:
        msg.append(f"    - {p}  {'(found but no PRF field)' if p.is_file() else ''}")
    msg += [
        "  Also scanned: data/, sweep/configs/, BSON dir, BSON parent dir",
        "  for any TOML with matching run_name. None found.",
        "",
        "  Fix: place the simulation's input TOML next to the BSON as",
        f"       'input_{_bson_stem(bson_path)}.toml' OR set the environment",
        "       variable RAT_TOML_PATH to the TOML's path.",
    ]
    raise TomlLookupError("\n".join(msg))


def find_pressure_pa(bson_path: os.PathLike, *, verbose: bool = True
                     ) -> Optional[float]:
    """Return the gas pressure P0 (in Pa) from the TOML that produced the BSON.

    Unlike :func:`find_prf_hz`, this is forgiving: it returns ``None`` rather
    than raising if no TOML or no ``P0`` field is found. ``P0``-in-TOML is a
    newer convention and older 30-Torr BSONs predate it, so the caller is
    expected to fall back to ``config.P`` (the 30-Torr default) in that case.
    Reading ``P0`` here is what lets rat analyse BSONs produced at any
    pressure -- without it, the combustion-side rate evaluation silently
    uses the 30-Torr default for every BSON.
    """
    for p in _candidate_toml_paths(bson_path):
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    data = tomllib.load(f)
            except Exception:
                continue
            p0 = data.get("P0")
            if p0 is not None:
                if verbose:
                    print(f"[rat] gas pressure P0 = {float(p0):g} Pa "
                          f"(from {p.name})")
                return float(p0)

    # Last chance: scan for a TOML whose run_name matches the BSON.
    match = _scan_for_matching_run_name(bson_path)
    if match is not None:
        try:
            with open(match, "rb") as f:
                data = tomllib.load(f)
            p0 = data.get("P0")
            if p0 is not None:
                if verbose:
                    print(f"[rat] gas pressure P0 = {float(p0):g} Pa "
                          f"(from {match.name} by run_name match)")
                return float(p0)
        except Exception:
            pass

    return None



"""Flux-calculation verification report.

Compares the species delta_n predicted by the flux calculation against
the actual species delta_n recorded in the BSON. Writes verification.md
alongside the fluxes.txt so users can see at a glance whether the
pathway analysis is mass-consistent with the simulation that produced
the BSON.

Logic:

    predicted delta_n_X  =  (sum of IN-edge fluxes - sum of OUT-edge fluxes)
                            x integrated_dt_s   /   n_E(X)

    actual    delta_n_X  =  n_X(t_end) - n_X(t_start)

For stable species whose density evolves slowly (NH3, NO, OH, ...) the
two should agree to <1 %. For excited plasma species (N2(a), N2(b), ...)
at quasi-steady they both go to ~0 and the absolute residual sits
within the trapezoidal-integration limit of the flux kernel (~4 %).

The verification reads fluxes.txt directly rather than re-running any
chemistry, so it captures BOTH the plasma AND combustion contributions
that were summed by the pipeline when writing fluxes.txt.
"""
from __future__ import annotations
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np


N_A = 6.02214076e23


def _parse_fluxes(path: str
                  ) -> Tuple[Dict[Tuple[str, str], float], float, int]:
    """Parse a fluxes.txt file. Returns (flux_dict, integrated_dt_s, n_pulses).
    Flux values are in kmol/m^3/s (the per-cycle average written by the
    current pipeline); integrated_dt_s is the total window duration."""
    flux: Dict[Tuple[str, str], float] = {}
    dt_s = 0.0
    n_pulses = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "integrated_dt_s" in s:
                    try:
                        dt_s = float(s.split("=", 1)[1])
                    except (IndexError, ValueError):
                        pass
                elif "n_pulses" in s:
                    try:
                        n_pulses = int(float(s.split("=", 1)[1]))
                    except (IndexError, ValueError):
                        pass
                continue
            parts = s.split()
            if len(parts) < 3:
                continue
            try:
                flux[(parts[0], parts[1])] = float(parts[2])
            except ValueError:
                continue
    return flux, dt_s, n_pulses


def _in_out_atoms(flux: Dict[Tuple[str, str], float], dt_s: float
                  ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return (IN_atoms, OUT_atoms) per species in kmol/m^3 over the
    window (flux * dt_s)."""
    in_atoms: Dict[str, float] = {}
    out_atoms: Dict[str, float] = {}
    for (src, dst), v in flux.items():
        if src == dst:
            continue
        atoms = v * dt_s
        in_atoms[dst] = in_atoms.get(dst, 0.0) + atoms
        out_atoms[src] = out_atoms.get(src, 0.0) + atoms
    return in_atoms, out_atoms


def _load_bson_deltas(bson_path: str, window: str
                      ) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Return (actual_delta_n_per_species, n_E_atoms_per_species).

    actual_delta_n_X is in molecules/cm^3 and summed over ALL pulse
    cycles covered by `window`. For the canonical Zhong-case window="all"
    that's 10 cycles.

    We delegate to the same pipeline loader that rat pathway uses so the
    windowing matches exactly."""
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _pipeline_dir = _os.path.abspath(_os.path.join(_here, "..", "pipeline"))
    if _pipeline_dir not in sys.path:
        sys.path.insert(0, _pipeline_dir)
    from phase1_load import load  # type: ignore
    from utils.species import canonical_species_name, count_element_atoms_single  # type: ignore
    import config  # type: ignore

    DATA, LABELS, PD, LPD, pulse_rows = load(bson_path, pulse_data=True,
                                              PRF=config.PRF)
    if PD.size == 0:
        return {}, {}

    EN = PD[:, LPD.index("EN")]
    # Build the ranges the same way _verification did previously, which
    # mirrors rat pathway's --window interpretation for the common cases.
    ranges: List[Tuple[int, int]] = []
    w = (window or "all").lower()
    for row in pulse_rows:
        pid = int(row[0])
        p_start = int(row[1])
        p_end = int(row[2])
        EN_win = EN[p_start:p_end + 1]
        above = np.where(EN_win > config.EN_threshold)[0]
        if above.size > 0:
            pulse_end_idx = int(above[-1]) + 1 + p_start
        else:
            pulse_end_idx = p_start

        def _maybe_append(kind: str, want_id: Optional[int]):
            if want_id is not None and pid != want_id:
                return
            if kind == "all":
                ranges.append((p_start, p_end))
            elif kind == "discharge":
                ranges.append((p_start, pulse_end_idx))
            elif kind == "afterglow":
                ranges.append((pulse_end_idx, p_end))

        if w == "all":
            _maybe_append("all", None)
        elif w == "discharge":
            _maybe_append("discharge", None)
        elif w == "afterglow":
            _maybe_append("afterglow", None)
        elif w.startswith(("pulse-", "discharge-", "afterglow-")):
            kind, _, pid_s = w.partition("-")
            try:
                wid = int(pid_s)
            except ValueError:
                continue
            if kind == "pulse":
                _maybe_append("all", wid)
            else:
                _maybe_append(kind, wid)

    if not ranges:
        return {}, {}

    deltas: Dict[str, float] = {}
    atoms_map: Dict[str, int] = {}
    for lab in LPD:
        if not lab.startswith("n_"):
            continue
        sp = canonical_species_name(lab[2:])
        col = PD[:, LPD.index(lab)]
        total = 0.0
        for (i0, i1) in ranges:
            total += float(col[i1] - col[i0])
        deltas[sp] = total

    # Element atom count per species: needed to map flux (atoms) -> molecules
    # We track the same element the fluxes.txt was computed for. The
    # pipeline always uses config.track (which rat pathway set).
    element = getattr(config, "track", "N")
    for sp in deltas:
        atoms_map[sp] = count_element_atoms_single(sp, element) or 1

    # Also include combustion-only species that appear only in DATA (X_*)
    # columns: these don't have n_ columns but we can reconstruct them from
    # mole fraction * total density. Skipped for now because every species
    # rat cares about is in the ZDPlaskin n_* output by default.
    return deltas, atoms_map


# ----------------------------------------------------------------------
# Report writer
# ----------------------------------------------------------------------
def _fmt_number(v: float) -> str:
    return f"{v:+.3e}" if v != 0.0 else "0"


def _format_row(sp: str, pred: float, actual: float, flux_activity: float,
                pass_threshold: float = 0.05) -> Tuple[str, str]:
    """Render one species row. flux_activity is the sum |IN|+|OUT| of
    atoms passing through the species over the window -- used to decide
    quasi-steady vs not, and to size residuals for quasi-steady species.

    Classification:
      - If the species is at quasi-steady (|actual| << flux_activity),
        the useful metric is |predicted - actual| / flux_activity. A
        residual < 5% of churn is expected from trapezoidal integration;
        we mark it "quasi-steady" and show that residual.
      - Otherwise the species is genuinely changing, and we compare
        predicted vs actual as a percentage of the larger of the two.
    """
    qs_threshold = 0.01 * flux_activity   # "much less than churn"
    is_quasi_steady = (flux_activity > 0 and abs(actual) < qs_threshold)

    if is_quasi_steady:
        residual = abs(pred - actual)
        rel = residual / flux_activity if flux_activity > 0 else 0.0
        if rel < pass_threshold:
            status = "OK (quasi-steady)"
        elif rel < 0.20:
            status = "close (quasi-steady)"
        else:
            status = "off (quasi-steady)"
        err_str = f"{100 * rel:.1f} % of churn"
    else:
        denom = max(abs(pred), abs(actual))
        if denom == 0.0:
            status = "~ zero activity"
            err_str = "-"
        else:
            rel = (pred - actual) / denom
            if abs(rel) < pass_threshold:
                status = "OK"
            elif abs(rel) < 0.20:
                status = "close"
            else:
                status = "off"
            err_str = f"{100 * rel:+.1f} %"
    row = (f"| {sp:<12} | {_fmt_number(pred):>13} | "
           f"{_fmt_number(actual):>13} | {err_str:>14} | {status} |")
    return row, status


def write_verification_report(out_dir: str, window_spec: str,
                              predicted: Dict[str, float],
                              actual: Dict[str, float],
                              flux_activity: Optional[Dict[str, float]] = None,
                              pass_threshold: float = 0.05) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "verification.md")

    if flux_activity is None:
        flux_activity = {}

    keys = sorted(
        set(predicted) & set(actual),
        key=lambda k: -(abs(predicted.get(k, 0.0)) + abs(actual.get(k, 0.0))),
    )

    lines = [
        "# Flux calculation verification",
        "",
        f"**Window:** `{window_spec}`",
        "",
        "## Mass-balance identity (predicted vs actual \u0394n)",
        "",
        "For each species the table compares:",
        "",
        "- **Predicted \u0394n**: integral of \u03a3 \u03bd_r \u00b7 rop_r dt over the window, "
        "recovered from fluxes.txt (which is the output of the flux "
        "calculation: IN-edge atoms minus OUT-edge atoms, divided by "
        "atoms-per-molecule).",
        "- **Actual \u0394n**: n(t_end) - n(t_start) from the BSON's density column.",
        "",
        "A correct flux calculation has predicted \u2248 actual. Expected "
        "residual: <1 % for slowly-changing stable species; ~4 % for "
        "plasma excited states (limited by the trapezoidal quadrature in "
        "the plasma kernel).",
        "",
        "| Species      | Predicted \u0394n | Actual \u0394n    | Error          | Status |",
        "|--------------|---------------|---------------|----------------|--------|",
    ]
    counts: Dict[str, int] = {}
    for sp in keys:
        p = predicted.get(sp, 0.0)
        a = actual.get(sp, 0.0)
        activity = flux_activity.get(sp, max(abs(p), abs(a), 1.0))
        row, status = _format_row(sp, p, a, activity, pass_threshold)
        lines.append(row)
        counts[status] = counts.get(status, 0) + 1

    # Sum counts by bucket for the summary (OK / close / off, with or
    # without the " (quasi-steady)" suffix).
    def _bucket(st: str) -> str:
        if st.startswith("OK"): return "OK"
        if st.startswith("close"): return "close"
        if st.startswith("off"): return "off"
        return "other"
    ok = sum(v for k, v in counts.items() if _bucket(k) == "OK")
    close = sum(v for k, v in counts.items() if _bucket(k) == "close")
    off = sum(v for k, v in counts.items() if _bucket(k) == "off")

    lines += [
        "",
        "## Summary",
        "",
        f"- **{ok}** species pass (< {int(pass_threshold*100)}% error)",
        f"- **{close}** species close (5-20 %; usually rapidly-changing "
        "radicals near the pulse/afterglow boundary)",
        f"- **{off}** species off (> 20 %; worth investigating)",
        "",
        "Species tagged '(quasi-steady)' had negligible actual \u0394n; their "
        "error column shows the flux kernel's residual as a percent of "
        "total atom churn through the species, which is the physically "
        "meaningful measure for species at quasi-steady.",
        "",
        "## Interpretation",
        "",
        "- **OK (< 5 %)**: flux math is consistent with the BSON; trust "
        "downstream plots.",
        "- **close (5-20 %)**: small residual from trapezoidal "
        "integration of rapidly-varying rates. Expected.",
        "- **off (> 20 %)**: possible bug in the flux kernel, missing "
        "reactions, or a mismatch between the BSON's saved rate "
        "coefficients and the simulator's internal ones. Worth "
        "investigating before trusting downstream plots of these species.",
        "",
        "Generated by `rat flux` / `rat pathway`.",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------
# Public entry point used by rat pathway / rat flux
# ----------------------------------------------------------------------
def run_verification(bson_path: str, mechanism_path: str, window: str,
                     element: str, out_dir: str) -> Optional[str]:
    """End-to-end. Reads the fluxes.txt rat pathway just wrote, then the
    BSON's density columns, compares them, and writes verification.md."""
    fluxes_path = os.path.join(out_dir, "fluxes.txt")
    if not os.path.exists(fluxes_path):
        return None
    flux, dt_s, n_pulses = _parse_fluxes(fluxes_path)
    if dt_s <= 0.0:
        return None

    # Predicted delta_n (molecules/cm^3) per species:
    #   predicted = (IN - OUT) atoms_kmol_m3 / n_E_per_molecule
    #             = ((IN-OUT)_kmol/m3/s * dt_s) / n_E
    #             converted to molecules/cm^3 by * N_A * 1e3 / 1e6
    in_atoms_kmol, out_atoms_kmol = _in_out_atoms(flux, dt_s)
    # flux values are the AVERAGE per-cycle rate; fluxes.txt stores
    # them divided by n_pulses (see merge_dot.py). integrated_dt_s
    # is the SUM of per-pulse durations. So flux * dt_s = total atoms
    # across all cycles in kmol/m^3.
    conv = N_A * 1e3 / 1e6   # kmol/m^3 -> molecules/cm^3
    predicted: Dict[str, float] = {}
    flux_activity_atoms: Dict[str, float] = {}
    for sp in set(in_atoms_kmol) | set(out_atoms_kmol):
        i_atoms = in_atoms_kmol.get(sp, 0.0)
        o_atoms = out_atoms_kmol.get(sp, 0.0)
        predicted[sp] = (i_atoms - o_atoms) * conv
        flux_activity_atoms[sp] = (abs(i_atoms) + abs(o_atoms)) * conv
    actual_delta_n, atoms_per_molecule = _load_bson_deltas(bson_path, window)
    # Divide by n_E per molecule to go from atoms -> molecules. Do the
    # same conversion for flux_activity so it's in the same units as
    # predicted and actual (both molecules/cm^3).
    predicted_mol: Dict[str, float] = {
        sp: predicted[sp] / max(atoms_per_molecule.get(sp, 1), 1)
        for sp in predicted
    }
    flux_activity_mol: Dict[str, float] = {
        sp: flux_activity_atoms[sp] / max(atoms_per_molecule.get(sp, 1), 1)
        for sp in flux_activity_atoms
    }
    return write_verification_report(out_dir, window, predicted_mol,
                                     actual_delta_n,
                                     flux_activity=flux_activity_mol)

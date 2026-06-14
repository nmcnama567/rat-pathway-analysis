"""`rat rop` - Ranked-bar rate-of-production breakdown for one species.

Answers: "which reactions produce and consume species X at time t?"

Input: a BSON file (we extract T, X, P at the requested time) OR a state CSV
(already extracted). Cantera evaluates the net rates of progress at the
requested (T, P, X) state and we display the top-N producers and consumers
as ranked bar charts - both in the terminal (ASCII) and as a PNG/PDF.

Output:
  - ASCII ranked-bar printed to the terminal
  - <output_dir>/rop_<species>_<time>.png   (matplotlib bar chart)
  - <output_dir>/rop_<species>_<time>_table.csv  (all reactions, ranked)

Validated against hand-computed Arrhenius rates for the Zhong mechanism:
agreement to <0.01% for NH2+NO <=> N2+H2O at phi=0.816, T=351.62 K.
"""
from __future__ import annotations

import csv
import os
import sys
from typing import List, Tuple

import numpy as np

from . import deps


# ---------------------------------------------------------------
# State loader
# ---------------------------------------------------------------
def _load_state_from_bson(bson_path: str, time_point: str,
                          custom_time: float,
                          *,
                          pulse_number: int = None,
                          prf_khz: float = 30.0,
                          return_plasma: bool = False,
                          P_pa: float = 4000.0):
    """Return (T, X_dict[, PlasmaSnapshot]) at the requested time point from
    a BSON file. If return_plasma=True we also extract the plasma side of
    the BSON (kn_ and n_ columns at the target time) and return a
    PlasmaSnapshot ready for plasma-ROP computation.

    If `pulse_number` is given, it takes priority over `time_point` and
    picks the timestep closest to t = pulse_number / (prf_khz * 1e3).
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pipeline_dir = os.path.join(project_root, "pipeline")
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    from phase1_load.load_data import read_data_0D

    DATA, LABELS, PD, LPD = read_data_0D(bson_path, pulse_data=True)
    t = DATA[:, 0]
    T = DATA[:, 1]
    spec_cols = {lbl[2:].lower(): i for i, lbl in enumerate(LABELS)
                 if lbl.startswith("X_")}

    # --- pulse-number path (overrides time_point) ---
    if pulse_number is not None:
        if prf_khz <= 0:
            raise ValueError("--prf must be positive when using --pulse-number")
        if PD.size == 0:
            raise RuntimeError(
                "--pulse-number requires plasma data in the BSON; this one "
                "has none (combustion-only or resistor run). Use --time-point "
                "t0/sim_end/custom instead."
            )
        # Use the pipeline's canonical pulse_numbers() to match what
        # `rat pathway` and the scalar pipeline would see. The BSON stores
        # one rising edge per saved pulse; this routine assigns each a
        # pulse ID using the user-supplied PRF.
        from phase1_load.pulse_detection import pulse_numbers, time_search
        t_pl_idx = LPD.index("t")
        EN_idx = LPD.index("EN")
        prf_hz = prf_khz * 1e3
        pn = pulse_numbers(PD[:, t_pl_idx], PD[:, EN_idx], 1.0 / prf_hz, 5.0)
        pn = time_search(pn, PD[:, 0], t)
        saved_ids = pn[:, 0].astype(int).tolist()

        if pulse_number not in saved_ids:
            raise RuntimeError(
                f"Pulse #{pulse_number} not saved in this BSON at "
                f"PRF = {prf_khz:g} kHz. Available saved pulses: "
                f"{saved_ids}. Pick one of those, adjust --prf, or use "
                f"--time-point custom --time <seconds>."
            )
        row = saved_ids.index(pulse_number)
        # comb_end_idx is column 4; the end of that pulse's aligned window
        # on the combustion-side time axis. This is "just after pulse N's
        # discharge + interpulse cycle completes".
        idx = int(pn[row, 4])
        idx = min(max(idx, 0), len(t) - 1)
        print(f"[rat rop] Pulse #{pulse_number} at PRF = {prf_khz:g} kHz  "
              f"(available: {saved_ids[0]}..{saved_ids[-1]} step "
              f"~{saved_ids[1]-saved_ids[0] if len(saved_ids)>1 else '?'})")
    # --- time_point paths (default behaviour) ---
    elif time_point == "t0":
        idx = 0
    elif time_point == "sim_end":
        idx = len(t) - 1
    elif time_point == "pulse_window_end":
        # "Just after the last saved pulse fires" - use the last rising edge
        # plus one period so we land just after the discharge ends.
        if PD.size > 0:
            from .pulse_detect import detect_pulses
            t_idx = LPD.index("t")
            EN_idx = LPD.index("EN")
            det = detect_pulses(PD[:, t_idx], PD[:, EN_idx])
            if det.n_pulses > 0 and np.isfinite(det.period_s):
                t_target = det.last_crossing_s + det.period_s
                # Don't go past the end of the saved data
                t_target = min(t_target, t[-1])
                idx = int(np.searchsorted(t, t_target))
                idx = min(max(idx, 0), len(t) - 1)
            else:
                idx = len(t) // 2
        else:
            idx = len(t) // 2
    elif time_point == "custom":
        if custom_time is None:
            raise ValueError("--time is required when --time-point=custom")
        idx = int(np.searchsorted(t, custom_time))
        idx = min(max(idx, 0), len(t) - 1)
    else:
        raise ValueError(f"Unknown time_point: {time_point}")

    T_val = float(T[idx])
    X = {sp: float(DATA[idx, col]) for sp, col in spec_cols.items()}
    print(f"[rat rop] Using state at t = {t[idx]:.6e} s  (index {idx}/{len(t)-1})  "
          f"T = {T_val:.3f} K")

    if return_plasma:
        from .plasma_rop import build_plasma_snapshot
        snapshot = build_plasma_snapshot(
            PD, LPD, target_t=float(t[idx]), T_at_target=T_val, P=P_pa,
        )
        if snapshot is None:
            print("[rat rop] No plasma data in BSON; plasma ROP bands omitted.")
        else:
            print(f"[rat rop] Plasma snapshot: {len(snapshot.templates)} plasma "
                  f"reactions at t = {t[idx]:.3e} s.")
        return T_val, X, snapshot
    return T_val, X


def _load_state_from_csv(csv_path: str, time_point: str) -> Tuple[float, dict]:
    """Return (T, X_dict) at the requested time_point from a state CSV."""
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    col = {h: i for i, h in enumerate(hdr)}
    match = [r for r in rows[1:] if r[col["time_point"]] == time_point]
    if not match:
        raise RuntimeError(f"time_point={time_point!r} not in {csv_path}")
    r = match[0]
    T_val = float(r[col["T_K"]])
    X = {h[2:].lower(): float(r[col[h]]) for h in hdr if h.startswith("X_")}
    print(f"[rat rop] Using state from {os.path.basename(csv_path)} at "
          f"t = {float(r[col['t_s']]):.6e} s   T = {T_val:.3f} K")
    return T_val, X


# ---------------------------------------------------------------
# Cantera ROP
# ---------------------------------------------------------------
def _compute_signed_rop(gas, T: float, P: float, X_dict: dict,
                        species: str) -> Tuple[List[Tuple[str, float]],
                                              List[Tuple[str, float]]]:
    """Compute signed net production rates for `species` from every reaction.
    Returns (producers_sorted, consumers_sorted) where each is a list of
    (reaction_equation, signed_rate) sorted by magnitude, largest first.
    """
    # Map our X dict onto the gas species order (case-insensitive)
    X_arr = np.zeros(gas.n_species)
    for i, sp in enumerate(gas.species_names):
        X_arr[i] = X_dict.get(sp.lower(), 0.0)
    s = X_arr.sum()
    if s > 0:
        X_arr /= s
    gas.TPX = T, P, X_arr

    k_idx = gas.species_index(species)
    nu_net = (gas.product_stoich_coeffs[k_idx, :]
              - gas.reactant_stoich_coeffs[k_idx, :])
    q = gas.net_rates_of_progress
    signed = nu_net * q  # kmol/m3/s, one per reaction

    labels = [gas.reaction(i).equation for i in range(gas.n_reactions)]
    producers, consumers = [], []
    for lbl, val in zip(labels, signed):
        if val > 0:
            producers.append((lbl, float(val)))
        elif val < 0:
            consumers.append((lbl, float(val)))
    producers.sort(key=lambda kv: -kv[1])
    consumers.sort(key=lambda kv: kv[1])  # most negative first
    return producers, consumers


# ---------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------
def _ascii_bar(value: float, total: float, width: int = 30) -> str:
    if total <= 0:
        return ""
    n = int(round(width * abs(value) / total))
    return "#" * n


def _print_ascii_report(species: str, producers, consumers, top_n: int) -> None:
    total_p = sum(v for _, v in producers)
    total_c = sum(-v for _, v in consumers)
    net = total_p - total_c

    def fmt_side(title, entries, total, sign):
        print(f"\n{title}  (total = {total:.3e} kmol/m3/s)")
        if not entries:
            print("  (no reactions)")
            return
        name_w = min(56, max(len(lbl) for lbl, _ in entries[:top_n]) + 2)
        for lbl, v in entries[:top_n]:
            pct = 100.0 * abs(v) / total if total > 0 else 0.0
            bar = _ascii_bar(abs(v), total)
            print(f"  {sign}{abs(v):.3e}  {pct:5.1f}%  {bar:<30}  {lbl:<{name_w}}")
        if len(entries) > top_n:
            rest = sum(abs(v) for _, v in entries[top_n:])
            pct_rest = 100.0 * rest / total if total > 0 else 0.0
            print(f"  {sign}{rest:.3e}  {pct_rest:5.1f}%  {'(others)':<30}  "
                  f"({len(entries)-top_n} more reactions)")

    print("=" * 80)
    print(f"Rate-of-Production breakdown: {species}")
    print("=" * 80)
    fmt_side("PRODUCTION", producers, total_p, "+")
    fmt_side("CONSUMPTION", consumers, total_c, "-")
    print(f"\nNet d[{species}]/dt = {net:+.3e} kmol/m3/s  "
          f"(= production - consumption)")
    print("=" * 80)


def _save_table(producers, consumers, species: str, out_path: str) -> None:
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["side", "signed_rate_kmol_m3_s", "pct_of_side_total", "reaction"])
        total_p = sum(v for _, v in producers)
        total_c = sum(-v for _, v in consumers)
        for lbl, v in producers:
            pct = 100.0 * v / total_p if total_p > 0 else 0.0
            w.writerow(["production", f"{v:.6e}", f"{pct:.3f}", lbl])
        for lbl, v in consumers:
            pct = 100.0 * -v / total_c if total_c > 0 else 0.0
            w.writerow(["consumption", f"{v:.6e}", f"{pct:.3f}", lbl])


def _save_figure(producers, consumers, species: str, out_path: str, top_n: int,
                 T: float) -> None:
    import matplotlib.pyplot as plt

    total_p = sum(v for _, v in producers) or 1.0
    total_c = sum(-v for _, v in consumers) or 1.0
    p_top = producers[:top_n]
    c_top = consumers[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, 0.35 * max(top_n, 5) + 1.0)))
    ax_p, ax_c = axes

    if p_top:
        labels_p = [lbl for lbl, _ in p_top][::-1]
        values_p = [100.0 * v / total_p for _, v in p_top][::-1]
        ax_p.barh(labels_p, values_p, color="#2ca02c")
    ax_p.set_title(f"{species} production\n(total = {total_p:.2e} kmol/m3/s)",
                   fontsize=11)
    ax_p.set_xlabel("% of total production")
    ax_p.grid(axis="x", alpha=0.3)

    if c_top:
        labels_c = [lbl for lbl, _ in c_top][::-1]
        values_c = [100.0 * -v / total_c for _, v in c_top][::-1]
        ax_c.barh(labels_c, values_c, color="#d62728")
    ax_c.set_title(f"{species} consumption\n(total = {total_c:.2e} kmol/m3/s)",
                   fontsize=11)
    ax_c.set_xlabel("% of total consumption")
    ax_c.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Rate-of-Production of {species}  (T = {T:.2f} K)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    pdf_path = os.path.splitext(out_path)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def run(args) -> int:
    deps.ensure_required()
    import cantera as ct

    if not args.bson and not args.state_csv:
        print("[rat rop] ERROR: specify either --bson or --state-csv")
        return 2
    if args.bson and args.state_csv:
        print("[rat rop] ERROR: specify only one of --bson / --state-csv")
        return 2

    # Validate --pulse-number: only makes sense with --bson, and mutually
    # exclusive with --time-point custom (both would compete to set the time).
    if args.pulse_number is not None:
        if args.state_csv:
            print("[rat rop] ERROR: --pulse-number is only valid with --bson "
                  "(state CSVs are discrete snapshots with fixed time-point "
                  "labels - use --time-point instead).")
            return 2
        if args.time_point == "custom":
            print("[rat rop] ERROR: --pulse-number and --time-point custom "
                  "both set the target time; pick one.")
            return 2
        if args.pulse_number <= 0:
            print("[rat rop] ERROR: --pulse-number must be a positive integer.")
            return 2

    # Resolve PRF: explicit --prf override wins; otherwise read from TOML
    # next to the BSON. Only relevant when using --bson.
    prf_khz_resolved = args.prf
    if args.bson and prf_khz_resolved is None:
        try:
            from .toml_config import find_prf_hz
            prf_khz_resolved = find_prf_hz(args.bson) / 1e3
        except Exception as exc:
            if args.pulse_number is not None:
                # --pulse-number needs PRF; fail loudly with the lookup error
                print(f"[rat rop] ERROR: --pulse-number needs PRF but no TOML "
                      f"was found next to the BSON.\n{exc}")
                return 2
            # else not strictly required; fall back silently to 30 kHz
            prf_khz_resolved = 30.0

    # Load state (and plasma snapshot when using BSON)
    plasma_snapshot = None
    try:
        if args.bson:
            T, X, plasma_snapshot = _load_state_from_bson(
                args.bson, args.time_point, args.time,
                pulse_number=args.pulse_number,
                prf_khz=prf_khz_resolved,
                return_plasma=True,
                P_pa=args.pressure,
            )
        else:
            T, X = _load_state_from_csv(args.state_csv, args.time_point)
    except Exception as e:
        print(f"[rat rop] ERROR loading state: {e}")
        return 2

    gas = ct.Solution(args.mechanism)
    if args.species not in gas.species_names:
        close = [s for s in gas.species_names if s.lower() == args.species.lower()]
        if close:
            print(f"[rat rop] Note: using mechanism's case for species: {close[0]}")
            args.species = close[0]
        else:
            print(f"[rat rop] ERROR: species {args.species!r} not in mechanism.")
            return 2

    print(f"[rat rop] Mechanism: {args.mechanism}   "
          f"n_species = {gas.n_species}, n_reactions = {gas.n_reactions}")

    # --- combustion-side ROP (Cantera YAML mechanism) ---
    comb_prod, comb_cons = _compute_signed_rop(gas, T, args.pressure, X, args.species)

    # --- plasma-side ROP (from BSON kn_* and n_* columns at same t), merged ---
    producers = list(comb_prod)
    consumers = list(comb_cons)
    if plasma_snapshot is not None:
        from .plasma_rop import compute_plasma_signed_rop
        plasma_contribs = compute_plasma_signed_rop(plasma_snapshot, args.species)
        n_plasma_prod = 0
        n_plasma_cons = 0
        for rxn_name, val in plasma_contribs:
            # Tag plasma reactions so they're distinguishable in output
            tagged = f"{rxn_name}  [plasma]"
            if val > 0:
                producers.append((tagged, val))
                n_plasma_prod += 1
            elif val < 0:
                consumers.append((tagged, val))
                n_plasma_cons += 1
        producers.sort(key=lambda kv: -kv[1])
        consumers.sort(key=lambda kv: kv[1])
        print(f"[rat rop] Added {n_plasma_prod} plasma producer + "
              f"{n_plasma_cons} plasma consumer reactions for "
              f"{args.species}. Total bars: {len(producers)} prod / "
              f"{len(consumers)} cons.")
    elif args.state_csv:
        print("[rat rop] NOTE: state CSVs do not carry plasma-side data. "
              "This chart shows combustion-only ROP. Use --bson to include "
              "plasma reactions.")

    _print_ascii_report(args.species, producers, consumers, args.top_n)

    os.makedirs(args.output_dir, exist_ok=True)
    if args.pulse_number is not None:
        tag = f"pulse{args.pulse_number}"
    else:
        tag = args.time_point
    table_path = os.path.join(args.output_dir, f"rop_{args.species}_{tag}_table.csv")
    _save_table(producers, consumers, args.species, table_path)
    print(f"[rat rop] Full ranked table -> {table_path}")

    if not args.no_plot:
        png_path = os.path.join(args.output_dir, f"rop_{args.species}_{tag}.png")
        _save_figure(producers, consumers, args.species, png_path, args.top_n, T)
        print(f"[rat rop] Bar chart -> {png_path}")
        print(f"[rat rop] PDF       -> {os.path.splitext(png_path)[0]}.pdf")

    return 0

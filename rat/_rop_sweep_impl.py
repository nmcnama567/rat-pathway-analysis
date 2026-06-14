"""
plot_rop_vs_phi.py
==================
Build a stacked-area "Relative Rate of Production" chart for NO (and any other
species the user asks for) as a function of equivalence ratio phi, using the
20 state CSVs from the phi_sweep_v1 run as input.

Pipeline
--------
1. Load Zhong2023-nh3-corr.yaml via Cantera.
2. For each sweep CSV, set (T, P, X) at t_pw and read net_rates_of_progress.
3. For the target species S, compute per-reaction contribution
        contrib_r = nu(S, products, r) * q_r_net  (net production ROP, kmol/m3/s)
   i.e. the signed rate at which reaction r adds S to the mixture.
   Positive -> producer, negative -> consumer.
4. Normalise production side to [0, +1] (sum of positive contribs -> 1)
   and consumption side to [-1, 0] (sum of |negative contribs| -> 1), so the
   bands are bounded and comparable across phi.
5. Reactions whose |contrib| stays below `minor_cutoff` (1% by default) at every
   phi are pooled into Others_Prod / Others_Cons.
6. Render a stacked-area plot:
      - x-axis: phi (0.5..2.0)
      - left y-axis: relative ROP in [-1, +1]
      - right y-axis: absolute X(S) in ppm, black line overlay
      - legend on right: reactions coloured by tab20

Run:
    python sweep/plot_rop_vs_phi.py --species NO --time-point pulse_window_end
    python sweep/plot_rop_vs_phi.py --species NO --time-point sim_end

NOTE: This script READS sweep CSVs and the Cantera mechanism file. It never
writes to the BSONs or to the upstream source tree.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cantera as ct
import matplotlib.pyplot as plt
import numpy as np

SWEEP_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = os.path.join(SWEEP_DIR, "state_csv")
MECH_FILE = os.path.abspath(os.path.join(SWEEP_DIR, "..", "data", "Zhong2023-nh3-corr.yaml"))
OUT_DIR   = os.path.join(SWEEP_DIR, "rop_plots")

PHI_REGEX = re.compile(r"state_phi_(\d+)p(\d+)\.csv$")


# ------------------------------------------------------------------
# Sweep CSV loader
# ------------------------------------------------------------------
@dataclass
class SweepPoint:
    phi: float
    tag: str
    t: float
    T: float
    X: Dict[str, float]   # full 77-species mole-fraction dict


def parse_phi_from_name(path: str) -> float:
    m = PHI_REGEX.search(os.path.basename(path))
    if not m:
        return float("nan")
    a, b = m.group(1), m.group(2)
    return float(f"{a}.{b}")


def load_sweep_csv(path: str, time_point: str) -> SweepPoint | None:
    """Return a SweepPoint for the chosen time_point, or None if not present."""
    with open(path) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    col = {h: i for i, h in enumerate(header)}
    # Species columns start with X_
    spec_cols = [h for h in header if h.startswith("X_")]

    for row in rows[1:]:
        if row[col["time_point"]] == time_point:
            X = {h[2:].upper(): float(row[col[h]]) for h in spec_cols}
            # Cantera uses upper/lowercase as in the mechanism -- we look up by
            # case-insensitive key later, so normalise to uppercase here.
            return SweepPoint(
                phi=parse_phi_from_name(path),
                tag=os.path.basename(path).replace("state_phi_", "").replace(".csv", ""),
                t=float(row[col["t_s"]]),
                T=float(row[col["T_K"]]),
                X=X,
            )
    return None


def load_all_sweep(time_point: str) -> List[SweepPoint]:
    paths = sorted(glob.glob(os.path.join(STATE_DIR, "state_phi_*.csv")))
    pts = []
    for p in paths:
        sp = load_sweep_csv(p, time_point)
        if sp is not None:
            pts.append(sp)
    pts.sort(key=lambda s: s.phi)
    return pts


# ------------------------------------------------------------------
# Cantera ROP extraction
# ------------------------------------------------------------------
def build_gas() -> ct.Solution:
    gas = ct.Solution(MECH_FILE)
    return gas


def species_reorder(gas: ct.Solution, X_csv: Dict[str, float]) -> np.ndarray:
    """Map the 77 Csv species (uppercase keys) onto gas.species_names order."""
    # Build lookup that is case-insensitive.
    csv_norm = {k.lower(): v for k, v in X_csv.items()}
    X = np.zeros(gas.n_species)
    missing = []
    for i, sp in enumerate(gas.species_names):
        key = sp.lower()
        if key in csv_norm:
            X[i] = csv_norm[key]
        else:
            missing.append(sp)
    if missing:
        # These are species that exist in the mechanism but not in the CSV.
        # Expected: plasma-specific excited states, ions, electrons, etc.
        pass
    s = X.sum()
    if s > 0:
        X /= s
    return X


def per_reaction_rop_of_species(
    gas: ct.Solution,
    T: float,
    P: float,
    X: np.ndarray,
    species: str,
) -> np.ndarray:
    """Return an array (n_reactions,) with the signed net production ROP of
    `species` from each reaction: nu(species) * q_r_net, units kmol/m3/s.
    """
    gas.TPX = T, P, X
    k_idx = gas.species_index(species)
    # Net stoichiometric coefficient of species in each reaction = products - reactants
    nu_prod = gas.product_stoich_coeffs         # (n_species, n_reactions)
    nu_react = gas.reactant_stoich_coeffs
    nu_net = nu_prod[k_idx, :] - nu_react[k_idx, :]  # (n_reactions,)
    q = gas.net_rates_of_progress               # kmol/m3/s, (n_reactions,)
    return nu_net * q


# ------------------------------------------------------------------
# Build per-phi bands
# ------------------------------------------------------------------
def build_rop_matrix(
    gas: ct.Solution,
    pts: List[SweepPoint],
    species: str,
    P_pa: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Returns:
        phis           (n_phi,)
        contribs       (n_rxn, n_phi)  signed ROP kmol/m3/s
        X_species      (n_phi,)
        rxn_labels     list length n_rxn
    """
    n_phi = len(pts)
    n_rxn = gas.n_reactions
    contribs = np.zeros((n_rxn, n_phi))
    X_species = np.zeros(n_phi)
    phis = np.zeros(n_phi)

    for j, sp in enumerate(pts):
        X_arr = species_reorder(gas, sp.X)
        contribs[:, j] = per_reaction_rop_of_species(gas, sp.T, P_pa, X_arr, species)
        phis[j] = sp.phi
        k_idx = gas.species_index(species)
        X_species[j] = X_arr[k_idx]

    # Use gas.reaction_equation for human-readable labels; reaction() accessor
    # in modern Cantera returns a Reaction object with an `equation` property.
    rxn_labels = [gas.reaction(i).equation for i in range(n_rxn)]
    return phis, contribs, X_species, rxn_labels


def group_and_normalise(
    contribs: np.ndarray,
    rxn_labels: List[str],
    minor_cutoff: float = 0.01,
    mode: str = "relative",
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Split into producers / consumers, optionally normalise, group tiny
    contributions into Others_Prod / Others_Cons.

    Parameters
    ----------
    mode : {"relative", "absolute", "scaled"}
        "relative" (default): each side normalised so bands sum to +-1 per phi.
            Good for comparing reaction composition / "share of the pie".
        "absolute": raw flux in kmol/m3/s. Producer bands stack upward to
            total production, consumer bands stack downward to -|total
            consumption|. Good for visually comparing the MAGNITUDES of
            production vs consumption across phi.
        "scaled": each phi's stack is re-scaled so that the busiest phi has
            bars summing to +-1 (the peak), and other phis are proportionally
            shorter. Shows both (a) reaction composition at each phi AND
            (b) the relative activity level of each phi vs the most-active
            phi, all on a unit-less [-1, 1] axis. Good for seeing where
            chemistry is fast and where it's quiet at a glance.

    The classification of reactions as "keep" vs "Others" always uses the
    relative (fractional) share so the threshold (e.g. 1%) has a stable
    meaning regardless of mode.

    Returns
    -------
    prod_arr : (n_prod, n_phi)
        In relative mode: rows sum to +1 at every phi (or 0 if no production).
        In absolute mode: rows are raw positive fluxes in kmol/m3/s.
    cons_arr : (n_cons, n_phi)
        In relative mode: rows sum to -1 at every phi.
        In absolute mode: rows are NEGATIVE raw fluxes in kmol/m3/s (i.e.
        -|q|) so the stackplot draws them below zero.
    prod_labels, cons_labels : list[str]
    """
    if mode not in ("relative", "absolute", "scaled"):
        raise ValueError(
            f"mode must be 'relative', 'absolute', or 'scaled', got {mode!r}"
        )

    n_rxn, n_phi = contribs.shape

    pos = np.where(contribs > 0, contribs, 0.0)   # producers, kmol/m3/s
    neg = np.where(contribs < 0, -contribs, 0.0)  # |consumers|, kmol/m3/s

    total_prod = pos.sum(axis=0)                  # (n_phi,)
    total_cons = neg.sum(axis=0)                  # (n_phi,)

    with np.errstate(divide="ignore", invalid="ignore"):
        pos_frac = np.where(total_prod > 0, pos / total_prod, 0.0)
        cons_frac = np.where(total_cons > 0, neg / total_cons, 0.0)

    # "Keep vs Others" is always classified by fractional share so that the
    # 1% cutoff has a consistent meaning across modes and sweeps.
    max_share_p = pos_frac.max(axis=1)
    max_share_c = cons_frac.max(axis=1)

    keep_p = [i for i in range(n_rxn) if max_share_p[i] >= minor_cutoff and pos[i].sum() > 0]
    keep_c = [i for i in range(n_rxn) if max_share_c[i] >= minor_cutoff and neg[i].sum() > 0]
    others_p = [i for i in range(n_rxn) if i not in set(keep_p) and pos[i].sum() > 0]
    others_c = [i for i in range(n_rxn) if i not in set(keep_c) and neg[i].sum() > 0]

    # Sort kept reactions by mean fractional contribution (largest first -> drawn at bottom)
    keep_p.sort(key=lambda i: pos_frac[i].mean(), reverse=True)
    keep_c.sort(key=lambda i: cons_frac[i].mean(), reverse=True)

    # Choose the numeric source for each band
    others_lbl = f"Others (<{int(minor_cutoff*100)}% each, n={{n}})"
    if mode == "relative":
        prod_source = pos_frac
        cons_source = cons_frac
    elif mode == "scaled":
        # Peak-scaled: preserve composition per phi, but height per phi is
        # (this phi's total) / (max total across all phis). Busiest phi
        # reaches +/-1; quieter phis are proportionally shorter.
        peak_prod = float(total_prod.max()) if total_prod.size else 0.0
        peak_cons = float(total_cons.max()) if total_cons.size else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            prod_source = (pos / peak_prod) if peak_prod > 0 else pos_frac
            cons_source = (neg / peak_cons) if peak_cons > 0 else cons_frac
    else:  # absolute
        prod_source = pos
        cons_source = neg

    prod_rows = [prod_source[i] for i in keep_p]
    prod_labels = [rxn_labels[i] for i in keep_p]
    if others_p:
        prod_rows.append(prod_source[others_p].sum(axis=0))
        prod_labels.append(others_lbl.format(n=len(others_p)))

    # Consumers are stacked DOWNWARD, so we negate whatever the source is.
    cons_rows = [-cons_source[i] for i in keep_c]
    cons_labels = [rxn_labels[i] for i in keep_c]
    if others_c:
        cons_rows.append(-cons_source[others_c].sum(axis=0))
        cons_labels.append(others_lbl.format(n=len(others_c)))

    prod_arr = np.array(prod_rows) if prod_rows else np.zeros((0, n_phi))
    cons_arr = np.array(cons_rows) if cons_rows else np.zeros((0, n_phi))
    return prod_arr, cons_arr, prod_labels, cons_labels


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------
def plot_stacked(
    phis: np.ndarray,
    prod_arr: np.ndarray,
    cons_arr: np.ndarray,
    prod_labels: List[str],
    cons_labels: List[str],
    X_species: np.ndarray,
    species: str,
    time_point: str,
    out_path: str,
    mode: str = "relative",
    lean_label: str = "fuel-lean",
    rich_label: str = "fuel-rich",
):
    """Render the stacked-area chart. ``mode`` must match what was passed
    to ``group_and_normalise``. ``lean_label``/``rich_label`` control the
    text annotations at the left/right edges of the plot (e.g. set them
    to ``'fuel-lean (more O2)'`` / ``'fuel-rich (more CH4)'`` for a
    methane case)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })
    fig, ax = plt.subplots(figsize=(10.5, 6.0))

    n_p = prod_arr.shape[0]
    n_c = cons_arr.shape[0]
    cmap_p = plt.cm.tab20(np.linspace(0, 1, max(n_p, 1)))
    cmap_c = plt.cm.tab20b(np.linspace(0, 1, max(n_c, 1)))

    # Production: stackplot at positive side
    if n_p > 0:
        ax.stackplot(
            phis, prod_arr,
            colors=cmap_p, labels=prod_labels, alpha=0.92, baseline="zero",
        )
    if n_c > 0:
        ax.stackplot(
            phis, cons_arr,
            colors=cmap_c, labels=cons_labels, alpha=0.92, baseline="zero",
        )

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlim(phis.min(), phis.max())
    ax.set_xlabel(r"Equivalence ratio $\varphi$")

    if mode == "relative":
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel(
            f"Relative ROP of {species}  "
            r"(production $\uparrow$ / consumption $\downarrow$)"
        )
        ax.set_title(
            f"Relative rate of production of {species} vs $\\varphi$  "
            f"(Zhong2023-NH$_3$/O$_2$/N$_2$, 30 Torr, "
            f"{time_point.replace('_', ' ')})"
        )
    else:  # absolute
        # Auto-symmetric y-limits with a 5% margin around the observed range.
        # prod_arr rows are already positive; cons_arr rows are already
        # negative. Total stack height per side is the column sum.
        prod_total = prod_arr.sum(axis=0) if n_p > 0 else np.zeros_like(phis)
        cons_total = cons_arr.sum(axis=0) if n_c > 0 else np.zeros_like(phis)
        y_top = max(float(prod_total.max()), 0.0) if n_p > 0 else 0.0
        y_bot = min(float(cons_total.min()), 0.0) if n_c > 0 else 0.0
        y_abs = max(y_top, -y_bot)
        if y_abs == 0:
            y_abs = 1.0
        ax.set_ylim(-1.05 * y_abs, 1.05 * y_abs)
        ax.set_ylabel(
            f"ROP of {species}  [kmol/m$^3$/s]\n"
            r"(production $\uparrow$ / consumption $\downarrow$)"
        )
        ax.set_title(
            f"Absolute rate of production of {species} vs $\\varphi$  "
            f"(Zhong2023-NH$_3$/O$_2$/N$_2$, 30 Torr, "
            f"{time_point.replace('_', ' ')})"
        )
        # In absolute mode, also plot the total-production and total-
        # |consumption| lines and the net d[X]/dt line, so the magnitude
        # story is unambiguous.
        ax.plot(phis, prod_total, color="black", lw=1.2, ls="--",
                label="Total production (sum)")
        ax.plot(phis, cons_total, color="black", lw=1.2, ls=":",
                label="Total consumption (sum)")
        net = prod_total + cons_total  # cons_total already negative
        ax.plot(phis, net, color="#333333", lw=1.5, ls="-",
                label=r"Net d[" + species + r"]/dt")
    ax.grid(alpha=0.3, lw=0.6)

    # Lean/rich annotations placed near the bottom of the visible y range.
    # We don't know the user's fuel and oxidiser at plot time so we use
    # generic labels; users can override via the rop-sweep CLI's
    # --lean-label / --rich-label flags if they want fuel-specific text.
    y0, y1 = ax.get_ylim()
    y_txt = y0 + 0.03 * (y1 - y0)
    ax.text(phis.min() + 0.01, y_txt, lean_label,
            ha="left", va="bottom", fontsize=9, color="#555", style="italic")
    ax.text(phis.max() - 0.01, y_txt, rich_label,
            ha="right", va="bottom", fontsize=9, color="#555", style="italic")

    # Overlay X(species) in ppm
    ax2 = ax.twinx()
    ax2.plot(phis, X_species * 1e6, color="black", lw=1.8, marker="o", ms=4,
             label=f"X({species}) [ppm]")
    ax2.set_ylabel(f"X({species}) [ppm]", color="black")
    ax2.tick_params(axis="y", colors="black")
    ax2.set_ylim(bottom=0)

    # Legend
    handles_p, labels_p = ax.get_legend_handles_labels()
    handles_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(
        handles_p + handles_2, labels_p + labels_2,
        loc="center left", bbox_to_anchor=(1.12, 0.5),
        fontsize=7, frameon=False, ncol=1,
    )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    pdf_path = os.path.splitext(out_path)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wrote {out_path}")
    print(f"[OK] Wrote {pdf_path}")


def dump_table(
    phis: np.ndarray,
    contribs: np.ndarray,
    rxn_labels: List[str],
    species: str,
    out_path: str,
):
    """Write a CSV table of the signed ROP contribution of every reaction at
    every phi. Reactions whose max |contrib| is zero are skipped."""
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["reaction"] + [f"phi_{p:.3f}" for p in phis]
        w.writerow(header)
        for i, lbl in enumerate(rxn_labels):
            if np.max(np.abs(contribs[i])) == 0:
                continue
            w.writerow([lbl] + [f"{contribs[i, j]:.6e}" for j in range(len(phis))])
    print(f"[OK] Wrote {out_path}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="NO",
                    help="Target species for ROP chart (default: NO)")
    ap.add_argument("--time-point", default="pulse_window_end",
                    choices=["pulse_window_end", "sim_end", "t0"],
                    help="Time slice inside each CSV (default: pulse_window_end)")
    ap.add_argument("--pressure", type=float, default=4000.0,
                    help="Reactor pressure [Pa], default 30 Torr = 4000")
    ap.add_argument("--minor-cutoff", type=float, default=0.01,
                    help="Min share to keep a reaction as its own band (default 0.01 = 1%%)")
    args = ap.parse_args()

    pts = load_all_sweep(args.time_point)
    if not pts:
        raise SystemExit(f"No sweep CSV files with time_point={args.time_point!r}")
    print(f"[INFO] Loaded {len(pts)} sweep points  phi in [{pts[0].phi}, {pts[-1].phi}]")

    gas = build_gas()
    print(f"[INFO] Mechanism: {MECH_FILE}")
    print(f"[INFO] Cantera : {ct.__version__}   species={gas.n_species}  reactions={gas.n_reactions}")

    if args.species not in gas.species_names:
        raise SystemExit(f"Species {args.species!r} not in mechanism.")

    phis, contribs, X_species, rxn_labels = build_rop_matrix(
        gas, pts, args.species, args.pressure)
    print(f"[INFO] X({args.species}) range: "
          f"{X_species.min():.3e} .. {X_species.max():.3e}")

    prod_arr, cons_arr, prod_labels, cons_labels = group_and_normalise(
        contribs, rxn_labels, minor_cutoff=args.minor_cutoff)
    print(f"[INFO] Kept {len(prod_labels)} producer bands, "
          f"{len(cons_labels)} consumer bands")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_png = os.path.join(OUT_DIR, f"rop_{args.species}_{args.time_point}.png")
    plot_stacked(phis, prod_arr, cons_arr, prod_labels, cons_labels,
                 X_species, args.species, args.time_point, out_png)

    table_path = os.path.join(OUT_DIR, f"rop_{args.species}_{args.time_point}_table.csv")
    dump_table(phis, contribs, rxn_labels, args.species, table_path)


if __name__ == "__main__":
    main()

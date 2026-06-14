"""`rat rop-sweep` - Stacked-area ROP chart across a parameter sweep.

Answers: "how does the production/consumption balance of species X shift
across a sweep of a parameter (e.g. equivalence ratio phi)?"

Input: a directory of state CSVs, one per sweep point. CSV file names must
match state_<param>_<N>p<M>.csv where the number encodes the parameter value
(e.g. state_phi_0p816.csv = phi = 0.816).

Output: a stacked-area plot with per-reaction bands normalised to +-1, plus
an absolute-concentration line on a second y-axis.

Thin wrapper over sweep/plot_rop_vs_phi.py. The wrapped script has already
been validated (manual Arrhenius hand-check of top reactions, see
verification_report.tex section 3).
"""
from __future__ import annotations

import os
import sys

from . import deps


def run(args) -> int:
    deps.ensure_required()

    # Import the bundled plotter from inside the rat package. Moved here
    # from sweep/plot_rop_vs_phi.py so pip-installed rat works without
    # needing the sweep/ folder alongside it.
    from . import _rop_sweep_impl as prop

    prop.STATE_DIR = os.path.abspath(args.sweep_dir)
    prop.MECH_FILE = os.path.abspath(args.mechanism)
    prop.OUT_DIR = os.path.abspath(args.output_dir)

    pts = prop.load_all_sweep(args.time_point)
    if not pts:
        print(f"[rat rop-sweep] ERROR: no state_*.csv files found in {args.sweep_dir} "
              f"with time_point={args.time_point!r}")
        return 2
    print(f"[rat rop-sweep] Loaded {len(pts)} sweep points  "
          f"(phi {pts[0].phi:.3f} .. {pts[-1].phi:.3f})")

    gas = prop.build_gas()
    print(f"[rat rop-sweep] Mechanism: {prop.MECH_FILE}  "
          f"species={gas.n_species}  reactions={gas.n_reactions}")

    if args.species not in gas.species_names:
        print(f"[rat rop-sweep] ERROR: species {args.species!r} not in mechanism.")
        return 2

    phis, contribs, X_species, rxn_labels = prop.build_rop_matrix(
        gas, pts, args.species, args.pressure)

    prod_arr, cons_arr, prod_labels, cons_labels = prop.group_and_normalise(
        contribs, rxn_labels, minor_cutoff=args.minor_cutoff,
        mode=args.mode)

    print(f"[rat rop-sweep] mode = {args.mode!r}")
    print(f"[rat rop-sweep] {len(prod_labels)} producer bands, "
          f"{len(cons_labels)} consumer bands")
    print(f"[rat rop-sweep] X({args.species}) range: "
          f"{X_species.min():.3e} .. {X_species.max():.3e}")

    os.makedirs(prop.OUT_DIR, exist_ok=True)
    # Tag output filenames with the mode so every variant lands in a
    # distinct file. Default (relative) keeps no tag so existing scripts
    # don't break.
    mode_tag = {"relative": "", "scaled": "_scaled",
                "absolute": "_absolute"}.get(args.mode, f"_{args.mode}")
    png_path = os.path.join(
        prop.OUT_DIR,
        f"rop_{args.species}_{args.time_point}{mode_tag}.png")
    prop.plot_stacked(phis, prod_arr, cons_arr, prod_labels, cons_labels,
                      X_species, args.species, args.time_point, png_path,
                      mode=args.mode,
                      lean_label=args.lean_label,
                      rich_label=args.rich_label)
    table_path = os.path.join(
        prop.OUT_DIR,
        f"rop_{args.species}_{args.time_point}_table.csv")
    prop.dump_table(phis, contribs, rxn_labels, args.species, table_path)
    return 0

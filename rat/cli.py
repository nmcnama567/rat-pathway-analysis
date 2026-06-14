"""Command-line dispatcher for the rat tool.

Usage:
    python -m rat <subcommand> [options]

Subcommands:
    start             Interactive menu: explains what rat does and walks you
                      through generating every available plot. New users
                      should start here.
    info              Print a summary of a BSON simulation output (no heavy work).
    rop               Ranked production/consumption bar chart for one species.
    rop-sweep         Stacked-area ROP chart across a parameter sweep.
    pathway           Full pathway flux diagram (wraps the existing pipeline).
    pathway-compare   Overlay 2-4 pathway diagrams for side-by-side comparison.
    check             Verify that all dependencies are installed.

Every subcommand has its own --help.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from . import deps


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rat",
        description=(
            "rat - Reaction Analysis Tool for plasma-assisted combustion "
            "simulations. Answers one research question per subcommand."
        ),
    )
    p.add_argument("-V", "--version", action="version", version=f"rat {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<subcommand>")
    sub.required = True

    # --- start ---
    p_start = sub.add_parser("start",
        help="Interactive menu: walks you through every available plot. "
             "Run this first if you are new to rat.")
    p_start.set_defaults(func=_run_start)

    # --- check ---
    p_check = sub.add_parser("check", help="Check that dependencies are installed.")
    p_check.set_defaults(func=_run_check)

    # --- info ---
    p_info = sub.add_parser("info", help="Inspect a BSON file and print a summary.")
    p_info.add_argument("--bson", required=True, help="Path to simulation BSON file.")
    p_info.add_argument("--prf", type=float, default=None,
                        help=("OPTIONAL PRF override in kHz. By default rat "
                              "reads PRF from the simulation's input TOML "
                              "(input_<stem>.toml next to the BSON)."))
    p_info.add_argument("--threshold-td", type=float, default=5.0,
                        help="E/N threshold (Td) for pulse detection (default 5.0).")
    p_info.set_defaults(func=_run_info)

    # --- rop ---
    p_rop = sub.add_parser("rop",
        help="Ranked-bar ROP breakdown for a species at one time point.")
    p_rop.add_argument("--bson", help="Simulation BSON file.")
    p_rop.add_argument("--state-csv",
        help="Alternative to --bson: a state CSV (see rat info --dump-csv).")
    p_rop.add_argument("--mechanism", required=True,
        help="Cantera YAML mechanism file.")
    p_rop.add_argument("--species", required=True,
        help="Target species (e.g. NO, OH, NH2).")
    p_rop.add_argument("--time-point", default="pulse_window_end",
        choices=["t0", "pulse_window_end", "sim_end", "custom"],
        help="Which time point to evaluate ROP at (default: pulse_window_end).")
    p_rop.add_argument("--time", type=float,
        help="Custom time in seconds (only with --time-point custom).")
    p_rop.add_argument("--pulse-number", type=int, default=None,
        help=("Evaluate ROP just after pulse N fires. E.g. --pulse-number 30 "
              "picks the state at t = 30 / PRF (1.000 ms for Zhong). PRF is "
              "read automatically from the input TOML sitting next to the "
              "BSON. Only valid with --bson. Overrides --time-point."))
    p_rop.add_argument("--prf", type=float, default=None,
        help=("OPTIONAL override for PRF (in kHz). By default rat reads PRF "
              "from the simulation's input TOML (input_<stem>.toml next to "
              "the BSON). Use this flag only if that file is missing or you "
              "want to force a different value."))
    p_rop.add_argument("--pressure", type=float, required=True,
        help=("Reactor pressure in Pa. No default -- must be supplied "
              "explicitly because it controls Cantera's state. Common "
              "values: 4000 (30 Torr for low-pressure NPTD plasma), "
              "101325 (1 atm for gas-turbine combustion)."))
    p_rop.add_argument("--top-n", type=int, default=10,
        help="Show top-N reactions on each side (default 10).")
    p_rop.add_argument("--no-plot", action="store_true",
        help="Skip the matplotlib output, print ASCII bars only.")
    p_rop.add_argument("--output-dir", default="outputs/rop",
        help="Directory for saved figures and tables.")
    p_rop.set_defaults(func=_run_rop)

    # --- rop-sweep ---
    p_sw = sub.add_parser("rop-sweep",
        help="Stacked-area ROP chart across a parameter sweep.")
    p_sw.add_argument("--sweep-dir", required=True,
        help="Directory containing state_phi_*.csv files.")
    p_sw.add_argument("--mechanism", required=True,
        help="Cantera YAML mechanism file.")
    p_sw.add_argument("--species", required=True,
        help="Target species (e.g. NO).")
    p_sw.add_argument("--time-point", default="pulse_window_end",
        choices=["t0", "pulse_window_end", "sim_end"],
        help=("Time point within each sweep CSV (default: "
              "pulse_window_end = 16.67 ms for Zhong, the instant right "
              "after the last plasma pulse fires)."))
    p_sw.add_argument("--pressure", type=float, required=True,
        help=("Reactor pressure in Pa. Must be supplied explicitly. "
              "4000 Pa (= 30 Torr) for low-pressure NPTD plasma; "
              "101325 Pa (= 1 atm) for atmospheric combustion."))
    p_sw.add_argument("--minor-cutoff", type=float, default=0.01,
        help=("Minimum fractional share for a reaction to get its own band. "
              "Reactions below this at every phi are pooled into an 'Others' "
              "band (default: 0.01 = 1%%)."))
    p_sw.add_argument("--lean-label", default="fuel-lean",
        help=("Annotation text drawn at the left edge of the chart "
              "(low-phi side). Default 'fuel-lean'. Pass e.g. "
              "'fuel-lean (more O2)' for explicit fuel chemistry."))
    p_sw.add_argument("--rich-label", default="fuel-rich",
        help=("Annotation text drawn at the right edge of the chart "
              "(high-phi side). Default 'fuel-rich'. Pass e.g. "
              "'fuel-rich (more CH4)' for methane combustion."))
    p_sw.add_argument("--mode",
        choices=["relative", "absolute", "scaled"], default="relative",
        help=("Band scaling. `relative` (default): each side normalised so "
              "bands sum to +-1 per phi; good for seeing reaction composition "
              "(share of the pie). `absolute`: bands show raw flux in "
              "kmol/m3/s; good for comparing the MAGNITUDES of production vs "
              "consumption across phi. Absolute mode also plots total-"
              "production, total-consumption, and net d[X]/dt lines."))
    p_sw.add_argument("--output-dir", default="outputs/rop_sweep",
        help=("Directory for the output PNG/PDF figure and the per-reaction "
              "ROP table CSV (default: outputs/rop_sweep)."))
    p_sw.set_defaults(func=_run_rop_sweep)

    # --- flux ---
    p_fx = sub.add_parser("flux",
        help=("Compute species-to-species atom fluxes for a window. "
              "Writes fluxes.txt + PFA breakdown + verification.md. "
              "Does NOT draw a diagram -- use `rat pathway` for that, "
              "or feed fluxes.txt into `rat pathway-compare`."))
    p_fx.add_argument("--bson", required=True, help="Simulation BSON file.")
    p_fx.add_argument("--mechanism",
        help="Cantera YAML mechanism (defaults to the value in pipeline/config.py).")
    p_fx.add_argument("--element", required=True,
        help=("Element whose atoms the flux calculation follows through "
              "the reaction network. N for NOx/ammonia, C for "
              "hydrocarbons, H for hydrogen/water."))
    p_fx.add_argument("--window", default="all",
        help=("Portion of the simulation to integrate over. Values: "
              "all, discharge, afterglow, pulse-N, discharge-N, "
              "afterglow-N. Default: all."))
    p_fx.add_argument("--top-edges", type=int, default=20,
        help=("Upper bound on the number of edges written into fluxes.txt. "
              "Larger = keeps more minor channels; smaller = cleaner "
              "file. Default 20."))
    p_fx.add_argument("--output-dir", default="outputs/flux",
        help="Where to write fluxes.txt, pfa_breakdown_complete.txt, "
             "verification.md and the raw flux logs.")
    p_fx.add_argument("--prf", type=float, default=None,
        help="OPTIONAL PRF override in kHz. Defaults to TOML lookup.")
    p_fx.set_defaults(func=_run_flux)

    # --- pathway ---
    p_pw = sub.add_parser("pathway",
        help=("Full pathway flux diagram. Runs the flux calculation "
              "(same as `rat flux`) AND renders a Graphviz DOT+PNG+PDF "
              "network diagram on top."))
    p_pw.add_argument("--bson", required=True,
        help="Simulation BSON file.")
    p_pw.add_argument("--mechanism",
        help="Cantera YAML mechanism (defaults to the value in pipeline/config.py).")
    p_pw.add_argument("--element", required=True,
        help=("Element to track in the pathway flux analysis. Pick based on "
              "the fuel chemistry: N for ammonia/NOx work, C for "
              "hydrocarbon combustion, H for hydrogen/water chemistry. "
              "Required -- no default, because the choice is mechanism-"
              "specific."))
    p_pw.add_argument("--window", default=None,
        help=(
            "Which portion of the simulation to integrate over. One flag "
            "covers both the region (discharge vs afterglow) and the pulse "
            "selection. Valid forms:\n"
            "  all             entire simulation (every pulse + every afterglow)\n"
            "  discharge       all discharge windows combined (plasma-only chemistry)\n"
            "  afterglow       all afterglow windows combined (combustion-only)\n"
            "  pulse-N         one full cycle: pulse N's discharge + its afterglow\n"
            "  discharge-N     just pulse N's discharge window\n"
            "  afterglow-N     just pulse N's afterglow window\n"
            "N must match a pulse ID saved in the BSON (run `rat info --bson X.bson` "
            "to see which IDs are available). Default: all."))
    # Deprecated legacy flags - kept for backward compat; map to --window internally.
    p_pw.add_argument("--region", default=None,
        choices=["all", "pulse", "interpulse", "pulses", "interpulses"],
        help=argparse.SUPPRESS)
    p_pw.add_argument("--pulse-id", type=int, help=argparse.SUPPRESS)
    p_pw.add_argument("--top-edges", type=int, default=20,
        help=("Show only the top-N flux edges in the diagram (default 20). "
              "This replaces the raw flux threshold - edges are auto-sorted "
              "and the threshold is derived from the N-th largest."))
    p_pw.add_argument("--reactions-per-edge", type=int, default=3,
        help="Maximum reactions shown per edge label (default 3).")
    p_pw.add_argument("--net-edges", action="store_true",
        help=("Collapse each opposing species-pair into a single signed net "
              "edge in the diagram, matching Cantera's default NetFlowType "
              "view. Affects the diagram only; fluxes.txt is unchanged. Off "
              "by default, which keeps the round-trip edges that matter for "
              "plasma chemistry."))
    p_pw.add_argument("--flux-threshold", type=float, default=None,
        help=("Absolute flux cutoff (kmol/m^3/s) below which a diagram edge "
              "is not drawn. Overrides the config default (1e-5); lower it to "
              "include small-flux periphery edges (e.g. to match Cantera's "
              "1%%-of-maximum convention)."))
    p_pw.add_argument("--labels", choices=["full", "flux-only"], default="flux-only",
        help=("Edge label style. Default `flux-only` shows just the normalised "
              "flux number on each edge (clean, readable, good for slides). "
              "`full` adds the per-reaction percentage breakdown under each "
              "edge (useful when inspecting what reactions drive a "
              "particular edge but cluttered on busy diagrams)."))
    p_pw.add_argument("--output-dir", default="outputs/pfa",
        help="Where to write the DOT, PNG, PFA breakdown, and logs.")
    p_pw.add_argument("--prf", type=float, default=None,
        help=("OPTIONAL override for PRF (in kHz). By default rat reads PRF "
              "from the simulation's input TOML (input_<stem>.toml next to "
              "the BSON). Use this flag only if the TOML is missing or you "
              "need to force a different value."))
    # --auto-prf was a no-op alias kept for backward compat in v0.0.x;
    # silently accepted via argparse.SUPPRESS so existing scripts don't
    # break, but no longer advertised in --help.
    p_pw.add_argument("--auto-prf", action="store_true",
        help=argparse.SUPPRESS)
    p_pw.add_argument("--fix-overlap",
        choices=["none", "drop", "split"], default="none",
        help=("Workaround for the Cantera/ZDPlaskin reaction-overlap "
              "issue: about 45 reactions appear in both mechanisms when "
              "an aliased plasma reaction matches a Cantera reaction's "
              "reactants and products. The default (`none`) sums both "
              "rates, which can over-count by ~15%% for species "
              "appearing in both sides. `drop`: skip the plasma copy of "
              "duplicate reactions. `split`: assign plasma rates only to "
              "discharge timesteps and Cantera rates only to afterglow. "
              "See the handbook chapter 'Caveats' for details."))
    p_pw.set_defaults(func=_run_pathway)

    # --- pathway-compare ---
    p_pc = sub.add_parser("pathway-compare",
        help="Overlay 2-4 pathway diagrams for side-by-side comparison.")
    p_pc.add_argument("--run", action="append", required=True,
        help=("Specify one run as `label:path_to_fluxes.txt[:#hexcolor]`. "
              "Repeat for each simulation (2-4 total). Colour auto-cycles "
              "from matplotlib tab10 if omitted."))
    p_pc.add_argument("--top-n", type=int, default=15,
        help="Top-N edges to select from each run (default 15). Union of "
             "all runs' top-N edges is drawn.")
    p_pc.add_argument("--scale", choices=["per-run", "absolute"], default="per-run",
        help=("Label format. `per-run` (default): each run's fluxes "
              "normalised to its own max, labels in [0, 1]; best for "
              "structural comparison. `absolute`: raw flux values in "
              "scientific notation (kmol/m3/s); best for magnitude "
              "comparison across runs."))
    p_pc.add_argument("--integrate", action="store_true",
        help=("Show INTEGRATED atoms (kmol/m3) over each run's time window "
              "instead of per-second rate. Requires each fluxes.txt to "
              "carry an '# integrated_dt_s = ...' metadata header (written "
              "by current pipeline versions). In integrated mode, plasma-"
              "excited species should approach net-zero once the discharge "
              "reaches quasi-steady -- a direct physical sanity check."))
    p_pc.add_argument("--output-dir", default="outputs/pathway_compare",
        help="Where to write the combined DOT/PNG/PDF.")
    p_pc.add_argument("--plot-conc-time", action="store_true",
        help=("Also emit concentration-vs-time plots for every species "
              "appearing in the merged diagram, one panel per species, all "
              "runs overlaid (same colours as the diagram). Plasma species "
              "are shown as number density [cm^-3, log y]; combustion-only "
              "species as mole fraction. The source BSON is auto-discovered "
              "from the `# bson = ...` header written by the current "
              "pipeline; for older fluxes.txt files, extend --run with a "
              "4th field `label:fluxes.txt:#color:bson_path` to supply it "
              "explicitly."))
    p_pc.set_defaults(func=_run_pathway_compare)

    return p


def _run_start(args) -> int:
    from .cmd_start import run as run_start
    return run_start(args)


def _run_check(args) -> int:
    all_deps = deps.check_all()
    print("[rat] Dependency check")
    deps.print_report(all_deps)
    missing_req = deps.required_missing(all_deps)
    missing_opt = deps.optional_missing(all_deps)
    if missing_req:
        print(f"\n[rat] {len(missing_req)} required dependency(ies) missing.")
        return 2
    if missing_opt:
        print(f"\n[rat] All required deps OK; {len(missing_opt)} optional missing "
              f"(some recipes will be skipped).")
        return 0
    print("\n[rat] All dependencies OK.")
    return 0


def _run_info(args) -> int:
    from .cmd_info import run as run_info
    return run_info(args)


def _run_rop(args) -> int:
    from .cmd_rop import run as run_rop
    return run_rop(args)


def _run_rop_sweep(args) -> int:
    from .cmd_rop_sweep import run as run_rop_sweep
    return run_rop_sweep(args)


def _run_pathway(args) -> int:
    from .cmd_pathway import run as run_pathway
    return run_pathway(args)


def _run_flux(args) -> int:
    from .cmd_flux import run as run_flux
    return run_flux(args)


def _run_pathway_compare(args) -> int:
    from .cmd_pathway_compare import run as run_pathway_compare
    return run_pathway_compare(args)


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())

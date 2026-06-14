"""`rat pathway` - Run the full 4-phase pipeline and write a pathway diagram.

Answers: "which reactions dominate the production and consumption of each
species, integrated over the selected time window?"

This is a thin wrapper over pipeline/run.py. The work this module does:
  1. Parses CLI args (--bson, --region, --pulse-id, --top-edges, etc.).
  2. Monkey-patches the pipeline's config module attributes before any phase
     imports it, so the subcommand behaves like a first-class CLI option.
  3. Replaces the interactive pulse-selection stdin prompt with a
     deterministic row selector driven by --region and --pulse-id.
  4. Optionally auto-detects PRF from the E/N trace.
  5. Passes --top-edges through to merge_dot.Merge() via a shim.

The underlying pipeline (element-flux integration, DOT rendering, PFA
breakdown) is unchanged. Every result written by this wrapper can be
reproduced by running pipeline/run.py directly.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from . import deps


# ----------------------------------------------------------------
# Region -> (rows, region_string) translation
# ----------------------------------------------------------------
def parse_window_spec(window_spec: str,
                      region_legacy: str = None,
                      pulse_id_legacy: int = None):
    """Parse the new --window spec into (region, pulse_id) for the pipeline.

    Supported forms (case-insensitive):
        all                 -> ('all',         None)
        discharge           -> ('pulses',      None)
        afterglow           -> ('interpulses', None)
        pulse-<N>           -> ('all',         N)   (only that pulse's full cycle)
        discharge-<N>       -> ('pulse',       N)
        afterglow-<N>       -> ('interpulse',  N)

    If window_spec is None, fall back to legacy --region / --pulse-id flags
    (preserved so existing scripts keep working).

    Returns (internal_region_string, pulse_id_or_None) where
    internal_region_string is one of {all, pulses, interpulses, pulse,
    interpulse} as used by _select_rows_and_region below.
    """
    if window_spec is None:
        # Legacy path: use --region / --pulse-id as given
        if region_legacy is None:
            return "all", None
        return region_legacy, pulse_id_legacy

    w = window_spec.strip().lower()

    # Simple tokens
    simple = {
        "all":        ("all",         None),
        "discharge":  ("pulses",      None),
        "afterglow":  ("interpulses", None),
        "pulses":     ("pulses",      None),      # synonyms
        "interpulses":("interpulses", None),
    }
    if w in simple:
        return simple[w]

    # Typed-by-pulse forms like "discharge-30", "afterglow-150", "pulse-60"
    for prefix, internal in (
        ("discharge-", "pulse"),
        ("afterglow-", "interpulse"),
        ("pulse-",     "all"),      # full cycle of one pulse
        ("interpulse-","interpulse"),  # synonym for afterglow-N
    ):
        if w.startswith(prefix):
            try:
                pid = int(w[len(prefix):])
            except ValueError:
                raise ValueError(
                    f"--window {window_spec!r}: expected an integer after "
                    f"{prefix!r} (e.g. {prefix}150)."
                )
            if pid <= 0:
                raise ValueError(
                    f"--window {window_spec!r}: pulse number must be positive."
                )
            # Special case: pulse-N means "the single pulse N's full cycle".
            # The pipeline has no dedicated mode for this, so we use
            # region='all' on a single row (the row whose ID equals N).
            # The selector below handles the single-row case.
            return internal, pid

    raise ValueError(
        f"--window {window_spec!r} not recognised. Valid forms: "
        f"all, discharge, afterglow, pulse-N, discharge-N, afterglow-N."
    )


def _select_rows_and_region(region: str, pulse_id, pulse_nos: np.ndarray):
    """Map the CLI --region argument onto
       (row_indices, pipeline_region_string).
    """
    n = pulse_nos.shape[0]
    pulse_ids = pulse_nos[:, 0].astype(int)

    def _find_row(pid):
        matches = np.where(pulse_ids == int(pid))[0]
        if matches.size == 0:
            raise RuntimeError(
                f"Pulse id {pid} not found. Available: "
                f"{pulse_ids[0]}..{pulse_ids[-1]}"
            )
        return int(matches[0])

    if region == "all":
        if pulse_id is None:
            # All pulses, full cycle each
            return np.arange(n, dtype=int), "both"
        # Single pulse, full cycle (pulse-N) -> one row, region="both"
        return np.array([_find_row(pulse_id)], dtype=int), "both"
    if region == "pulses":
        return np.arange(n, dtype=int), "pulse"
    if region == "interpulses":
        return np.arange(n, dtype=int), "interpulse"
    if region == "pulse":
        if pulse_id is None:
            raise RuntimeError(
                "region='pulse' requires a pulse ID "
                "(use --window discharge-N or --region pulse --pulse-id N)."
            )
        return np.array([_find_row(pulse_id)], dtype=int), "pulse"
    if region == "interpulse":
        if pulse_id is None:
            raise RuntimeError(
                "region='interpulse' requires a pulse ID "
                "(use --window afterglow-N or --region interpulse --pulse-id N)."
            )
        return np.array([_find_row(pulse_id)], dtype=int), "interpulse"
    raise ValueError(f"Unrecognised region: {region}")


def run(args) -> int:
    deps.ensure_required()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pipeline_dir = os.path.join(project_root, "pipeline")
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)

    if not os.path.exists(args.bson):
        print(f"[rat pathway] ERROR: BSON file not found: {args.bson}")
        return 2

    # The pipeline's config.py reads sys.argv at import time for --input /
    # --output-dir overrides. Inject them before the import.
    output_dir = os.path.abspath(args.output_dir)
    sys.argv[1:] = [
        "--batch",
        "--input", os.path.abspath(args.bson),
        "--output-dir", output_dir,
    ]

    import config  # pipeline/config.py

    # Core overrides. These are attributes other phases read by name.
    config.track = args.element
    config.prod_pct_cutoff = 1.0  # controlled separately via reactions-per-edge
    # render_dot defaults to True for `rat pathway`, but `rat flux` sets
    # it False via args._skip_render so the diagram side is suppressed.
    config.render_dot = not getattr(args, "_skip_render", False)
    # Diagram-only net-flow collapse and an optional edge-drawing threshold
    # override (both leave fluxes.txt untouched).
    config.net_edges = bool(getattr(args, "net_edges", False))
    if getattr(args, "flux_threshold", None) is not None:
        config.flux_threshold = float(args.flux_threshold)
    if args.mechanism:
        config.CombMechanism = os.path.abspath(args.mechanism)

    # ---- PRF handling ----
    # Default: read from the input TOML sitting next to the BSON.
    # Optional --prf flag overrides that if the TOML is missing or the
    # user wants to force a different value.
    if args.prf is not None:
        config.PRF = float(args.prf) * 1e3
        print(f"[rat pathway] PRF override: {args.prf:g} kHz")
    else:
        try:
            from .toml_config import find_prf_hz
            config.PRF = find_prf_hz(args.bson)
        except Exception as exc:
            print(f"[rat pathway] ERROR: no TOML found for PRF. Either place "
                  f"input_<stem>.toml next to the BSON, or pass --prf <kHz>.\n"
                  f"{exc}")
            return 2

    # ---- Gas-pressure handling ----
    # config.P defaults to the 30-Torr Zhong value (4000 Pa). The
    # combustion-side kernel evaluates Cantera at (T, config.P, X), so an
    # uncorrected config.P silently evaluates every BSON at 30 Torr. Read
    # the real P0 from the same input TOML that supplied PRF. Forgiving:
    # falls back to the config default with a loud warning if the TOML has
    # no P0 field, so older 30-Torr BSONs keep working unchanged.
    try:
        from .toml_config import find_pressure_pa
        _p0 = find_pressure_pa(args.bson)
        if _p0 is not None:
            config.P = float(_p0)
            print(f"[rat pathway] gas pressure: {config.P:g} Pa "
                  f"(from input TOML)")
        else:
            print(f"[rat pathway] WARNING: no P0 field in the input TOML; "
                  f"using config default P = {config.P:g} Pa (30 Torr). If "
                  f"this BSON is not a 30-Torr run, the combustion-side "
                  f"rates will be evaluated at the wrong pressure.")
    except Exception as exc:
        print(f"[rat pathway] WARNING: could not read P0 from the input "
              f"TOML ({exc}); using config default P = {config.P:g} Pa.")

    if args.auto_prf:
        # Load the plasma data *once* here. We also need these arrays for pulse
        # row selection below, and we monkey-patch them into run.py later so the
        # pipeline doesn't reload the 1.6 GB file a second time (Win 1 fix).
        from phase1_load.load_data import read_data_0D
        from .pulse_detect import detect_pulses, confirm_prf
        print("[rat pathway] reading BSON (auto-prf prompt)...")
        DATA0, LABELS0, PD0, LPD0 = read_data_0D(args.bson, pulse_data=True)
        if PD0.size == 0:
            print("[rat pathway] auto-prf requested but BSON has no plasma data; "
                  f"using --prf value = {args.prf:g} kHz.")
        else:
            t_pl = PD0[:, LPD0.index("t")]
            EN   = PD0[:, LPD0.index("EN")]
            det = detect_pulses(t_pl, EN, threshold_td=config.EN_threshold)
            config.PRF = confirm_prf(det, interactive=True,
                                     default_prf_khz=args.prf)
        # keep DATA0/LABELS0/PD0/LPD0 alive; we reuse them below
    else:
        DATA0 = LABELS0 = PD0 = LPD0 = None

    # ---- Single BSON load (Win 1 fix: don't let the pipeline reload it) ----
    # If --auto-prf already read the file, reuse those arrays. Otherwise read
    # now, but only once. Then inject into run.py so its own load() is skipped.
    from phase1_load.load_data import read_data_0D as _read
    from phase1_load.pulse_detection import pulse_numbers, time_search

    if DATA0 is None:
        print("[rat pathway] reading BSON (single-pass)...")
        DATA0, LABELS0, PD0, LPD0 = _read(args.bson, pulse_data=True)

    # Compute pulse_nos here (same logic as phase1_load.load_data.load()) so we
    # can do row selection without re-entering the file loader.
    if PD0.size == 0:
        # Combustion-only: one synthetic pulse covering entire run.
        pulse_nos = np.array([[0, 0, 0, 0, len(DATA0) - 1]])
    else:
        t_idx = LPD0.index("t")
        EN_idx = LPD0.index("EN")
        pulse_nos = pulse_numbers(PD0[:, t_idx], PD0[:, EN_idx],
                                  1 / config.PRF, config.EN_threshold)
        pulse_nos = time_search(pulse_nos, PD0[:, 0], DATA0[:, 0])
    print(f"[rat pathway] found {pulse_nos.shape[0]} pulses "
          f"(using PRF = {config.PRF/1e3:.3f} kHz)")
    # Bind locally for row selection
    DATA, LABELS, PD, LPD = DATA0, LABELS0, PD0, LPD0
    # Translate --window (preferred) into the legacy (region, pulse_id) pair.
    # --region and --pulse-id are still accepted (hidden/deprecated) for
    # backward compat with scripts that used them.
    try:
        window_region, window_pulse_id = parse_window_spec(
            args.window, region_legacy=args.region, pulse_id_legacy=args.pulse_id,
        )
    except ValueError as e:
        print(f"[rat pathway] ERROR: {e}")
        return 2
    try:
        selected_rows, pipeline_region = _select_rows_and_region(
            window_region, window_pulse_id, pulse_nos
        )
    except RuntimeError as e:
        print(f"[rat pathway] ERROR: {e}")
        return 2
    config.region = pipeline_region
    window_label = args.window or f"{args.region} (legacy)"
    print(f"[rat pathway] --window {window_label}  "
          f"(internal region={pipeline_region!r}, "
          f"{len(selected_rows)} pulse window(s) selected)")
    # Forward the --fix-overlap flag into the pipeline config.
    config.fix_overlap = getattr(args, "fix_overlap", "none")
    if config.fix_overlap != "none":
        print(f"[rat pathway] --fix-overlap {config.fix_overlap} "
              f"(Cantera+ZDPlaskin reaction-overlap handling; "
              f"see handbook chapter 'Caveats')")

    # Build the patched Merge (honours --top-edges by injecting top_n).
    import phase4_output.merge_dot as md_mod
    _orig_merge = md_mod.Merge

    def _merge_with_top_n(*a, **kw):
        if args.top_edges and args.top_edges > 0:
            kw.setdefault("top_n", int(args.top_edges))
        # Switch off the per-reaction breakdown in edge labels when the user
        # asks for `--labels flux-only`. We forward `details=False` which is
        # already honoured by merge_dot.Merge via the `details` kwarg.
        if getattr(args, "labels", "full") == "flux-only":
            kw["details"] = False
        return _orig_merge(*a, **kw)

    md_mod.Merge = _merge_with_top_n

    # Invoke the existing pipeline main(). We have to patch BOTH:
    #   - run.select_pulse_number : run.py does `from phase1_load import
    #     select_pulse_number` at import time, so the module already holds a
    #     direct binding that is unaffected by patching phase1_load itself.
    #   - run.Merge : same story for `from phase4_output import Merge`.
    # Do the patches *after* importing run so we overwrite its bindings.
    import importlib
    import run as pipeline_run
    importlib.reload(pipeline_run)
    pipeline_run.select_pulse_number = (
        lambda _pulse_blocks: selected_rows
    )
    pipeline_run.Merge = _merge_with_top_n

    # Inject the preloaded BSON arrays so run.main() skips its own load().
    # This is the Win 1 fix: BSON is read exactly once per rat pathway call.
    pipeline_run.preloaded_DATA      = DATA
    pipeline_run.preloaded_LABELS    = LABELS
    pipeline_run.preloaded_PD        = PD
    pipeline_run.preloaded_LPD       = LPD
    pipeline_run.preloaded_pulse_nos = pulse_nos

    print(f"[rat pathway] output dir = {output_dir}")
    print(f"[rat pathway] mechanism  = {config.CombMechanism}")
    print(f"[rat pathway] element    = {config.track}")
    print(f"[rat pathway] top_edges  = {args.top_edges}")
    print(f"[rat pathway] running pipeline ...")
    pipeline_run.main()

    # Write the mass-balance verification report alongside fluxes.txt so
    # users can check predicted-vs-actual \u0394n at a glance.
    try:
        from ._verification import run_verification
        report_path = run_verification(
            bson_path=args.bson,
            mechanism_path=args.mechanism or config.CombMechanism,
            window=args.window or "all",
            element=args.element,
            out_dir=output_dir,
        )
        if report_path:
            print(f"[rat pathway] verification report: {report_path}")
    except Exception as e:
        # Verification is diagnostic only; don't let its failures block
        # the main result from being reported.
        print(f"[rat pathway] verification report skipped ({e})")

    print(f"[rat pathway] done. Results in {output_dir}")
    return 0

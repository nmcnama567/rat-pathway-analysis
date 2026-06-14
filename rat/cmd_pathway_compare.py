"""`rat pathway-compare` - overlay multiple simulations onto one pathway diagram.

Answers: "how does the pathway graph change as I vary <some parameter>?"

Takes 2-4 `fluxes.txt` files (one per simulation, produced by `rat pathway`
or equivalent), merges their top-N edges into one diagram with multi-line
colour-coded labels showing each simulation's flux on each edge, and
renders via Graphviz.

Key design choices:
  - NODES: union of all species that appear on any selected edge.
    Rendered once, so the layout is identical across every rerun.
  - EDGES: union of the top-N per simulation. An edge is included if it
    is in the top-N for ANY sim; we then show every sim's flux on it
    (including near-zero ones for sims where the edge is not prominent).
  - LABELS: normalised flux (0..1 scaled to each sim's own max) in that
    sim's colour, one line per sim. No reaction-equation clutter -- just
    species-to-species flux comparison.
  - PENWIDTH: proportional to the MAXIMUM normalised flux across sims,
    so visually prominent edges are the ones that are prominent somewhere.
  - LEGEND: header node with the sim name, scale (max flux in kmol/m^3/s),
    and colour key.

Usage (from CLI):
    rat pathway-compare \\
        --run lean:outputs/phi_0p500/fluxes.txt \\
        --run zhong:outputs/phi_0p816/fluxes.txt \\
        --run rich:outputs/phi_2p000/fluxes.txt \\
        --top-n 15 \\
        --output-dir outputs/pathway_compare

The --run flag takes `label:path[:#hexcolor]`. If colour is omitted, we
cycle through the tab10 palette automatically.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import deps


# matplotlib tab10 palette -- good defaults for up to 4 sims
DEFAULT_COLORS = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#ff7f0e",  # orange
]


@dataclass
class Run:
    label: str                                    # user-facing name
    color: str                                    # hex colour
    fluxes: Dict[Tuple[str, str], float] = field(default_factory=dict)
    scale: float = 0.0                            # max |flux| in the file
    top_edges: List[Tuple[str, str]] = field(default_factory=list)  # top-N
    integrated_dt_s: float = 0.0                  # integration window, if in header
    bson_path: Optional[str] = None               # source BSON (for --plot-conc-time)
    n_pulses: int = 0                             # pulses in window (0 = unknown / pre-fix file)


def _parse_run_spec(spec: str, default_color: str
                    ) -> Tuple[str, str, str, Optional[str]]:
    """Parse a --run spec.

    Syntax: ``label:path[:#hexcolor[:bson_path]]``

    Windows paths contain ``:`` after the drive letter, which collides with
    our separator. The simplest workaround: split from the LEFT for the
    first two fields, then treat the remainder as the optional
    colour+bson_path bundle.

    Returns (label, fluxes_path, color, bson_path_or_None). bson_path is
    only returned when the user supplies a 4-field spec; otherwise
    pathway-compare falls back to the ``# bson = ...`` metadata header in
    the fluxes file.
    """
    # On Windows, "C:\path\fluxes.txt" contains a colon we must not split
    # on. We rsplit from the RIGHT to pull out the trailing optional
    # pieces. Strategy: first identify the LABEL (everything up to the
    # first ':'), then scan the rest from the right.
    if ":" not in spec:
        raise ValueError(
            f"Bad --run spec {spec!r}; expected label:path[:#hexcolor[:bson]]"
        )
    label, rest = spec.split(":", 1)

    # Now `rest` is  path  OR  path:#color  OR  path:#color:bson
    # We can only tell colour apart from a path by the leading '#'. Walk
    # from the right looking for the colour token.
    # Try to peel off trailing bson path (must look like a readable file
    # ending in .bson) and then a colour (must start with '#').
    path = rest
    color = default_color
    bson_path: Optional[str] = None

    # Case 4-field: contains ":#" somewhere followed by another ":"
    if ":#" in rest:
        head, _, after_hash = rest.rpartition(":#")
        # after_hash is "<hex>[:bson_path]"
        if ":" in after_hash:
            hex_part, bson_part = after_hash.split(":", 1)
            path = head
            color = "#" + hex_part
            bson_path = bson_part or None
        else:
            path = head
            color = "#" + after_hash
    return label, path, color, bson_path


def _load_fluxes_file(path: str
                      ) -> Tuple[Dict[Tuple[str, str], float], float,
                                 Optional[str], int]:
    """Parse a ``fluxes.txt`` file (written by ``merge_dot.py``).

    Returns ``(flux_dict, integrated_dt_s, bson_path, n_pulses)``. The
    header fields are optional; older fluxes.txt files produce ``0.0``,
    ``None``, and ``0`` respectively. ``n_pulses=0`` is a signal that the
    file was written before the Apr-2026 N^2 fix and its --integrate
    numbers need manual division by the pulse count used in that run.
    """
    flux: Dict[Tuple[str, str], float] = {}
    integrated_dt_s = 0.0
    bson_path: Optional[str] = None
    n_pulses = 0
    with open(path) as f:
        for line in f:
            line_s = line.strip()
            if not line_s:
                continue
            if line_s.startswith("#"):
                if "integrated_dt_s" in line_s:
                    try:
                        integrated_dt_s = float(line_s.split("=", 1)[1].strip())
                    except (IndexError, ValueError):
                        pass
                elif "n_pulses" in line_s:
                    try:
                        n_pulses = int(float(line_s.split("=", 1)[1].strip()))
                    except (IndexError, ValueError):
                        pass
                elif line_s.lower().startswith("# bson"):
                    # Format: "# bson = C:\...\result_a02_b17_c04.bson"
                    try:
                        bson_path = line_s.split("=", 1)[1].strip() or None
                    except IndexError:
                        pass
                continue
            parts = line_s.split()
            if len(parts) < 3:
                continue
            src, dst = parts[0], parts[1]
            try:
                v = float(parts[2])
            except ValueError:
                continue
            flux[(src, dst)] = v
    return flux, integrated_dt_s, bson_path, n_pulses


def _select_top_edges(flux: Dict[Tuple[str, str], float], top_n: int
                      ) -> List[Tuple[str, str]]:
    ranked = sorted(flux.items(), key=lambda kv: -abs(kv[1]))
    return [pair for pair, _ in ranked[:top_n]]


def _render_dot(dot_path: str, fmt: str = "png") -> Optional[str]:
    dot_exe = shutil.which("dot")
    if dot_exe is None:
        print("[rat pathway-compare] Graphviz `dot` not found on PATH -- "
              "skipping render. Install with `winget install Graphviz.Graphviz` "
              "(Windows) or `brew install graphviz` (macOS).")
        return None
    out = os.path.splitext(dot_path)[0] + f".{fmt}"
    try:
        subprocess.run([dot_exe, f"-T{fmt}", dot_path, "-o", out],
                       check=True, capture_output=True, text=True, timeout=60)
        return out
    except subprocess.CalledProcessError as e:
        print(f"[rat pathway-compare] Graphviz render failed: {e.stderr}")
        return None


def _build_dot(runs: List[Run],
               top_n: int,
               output_path: str,
               *,
               scale_mode: str = "per-run",
               integrate: bool = False) -> None:
    """Write the combined DOT file.

    scale_mode:
        "per-run"  (default) - each run's fluxes normalised to its own max,
                   so labels are ratios in [0, 1]. Best for structural
                   comparison.
        "absolute" - labels show raw flux values in scientific notation.
                   Best for magnitude comparison, especially important for
                   plasma species that should integrate to near-zero at
                   quasi-steady.

    integrate: when True, multiply each run's per-second flux by that run's
        integrated_dt_s (read from fluxes.txt metadata) so labels represent
        INTEGRATED atoms (kmol/m^3) transferred over the window, rather
        than per-second rate. This is the right quantity for the
        physical-balance check: plasma-excited species should come very
        close to NET ZERO in the integrated view once the system is
        quasi-steady.
    """
    # --- Select which edges appear in the diagram ---
    edges_set: set = set()
    for r in runs:
        for pair in r.top_edges:
            edges_set.add(pair)

    # --- Species involved ---
    species: set = set()
    for src, dst in edges_set:
        species.add(src)
        species.add(dst)
    species_sorted = sorted(species)
    species_id = {sp: f"s{i}" for i, sp in enumerate(species_sorted)}

    # --- DOT header ---
    lines = [
        "digraph pathway_compare {",
        "  rankdir=LR;",
        "  bgcolor=\"white\";",
        '  graph [fontname="Helvetica", fontsize=12, pad=0.4, '
        'nodesep=0.35, ranksep=0.7];',
        '  node  [fontname="Helvetica", fontsize=13, shape=box, '
        'style="rounded,filled", fillcolor="#f5f5f5", color="#333333"];',
        '  edge  [fontname="Helvetica", fontsize=10, color="#888888"];',
        "",
    ]

    # --- Legend ---
    # Minimal columns per mode. The goal is to tell the reader:
    #  1. which colour means which simulation,
    #  2. what the numbers on edges are (atoms? ratios? per-second rates?),
    #  3. over what time window, if integrated.
    legend_rows = []
    if integrate:
        title = "Edge labels: integrated atoms [kmol/m^3]"
        col_mid = "Integration window"
    elif scale_mode == "absolute":
        title = "Edge labels: absolute flux [kmol/m^3/s]"
        col_mid = ""
    else:
        title = "Edge labels: per-run normalised ratio [0-1]"
        col_mid = "Max flux"

    legend_rows.append(
        f'    <TR><TD COLSPAN="{3 if col_mid else 2}"><B>{title}</B></TD></TR>'
    )
    if col_mid:
        legend_rows.append(
            f'    <TR><TD><B>Run</B></TD><TD><B>{col_mid}</B></TD>'
            f'<TD><B>Colour</B></TD></TR>'
        )
    else:
        legend_rows.append(
            f'    <TR><TD><B>Run</B></TD><TD><B>Colour</B></TD></TR>'
        )
    for r in runs:
        if integrate:
            mid = (f"{r.integrated_dt_s:.3e} s" if r.integrated_dt_s > 0
                   else "dt MISSING")
            legend_rows.append(
                f'    <TR><TD ALIGN="LEFT">{r.label}</TD>'
                f'<TD ALIGN="LEFT">{mid}</TD>'
                f'<TD BGCOLOR="{r.color}" WIDTH="40"> </TD></TR>'
            )
        elif scale_mode == "absolute":
            legend_rows.append(
                f'    <TR><TD ALIGN="LEFT">{r.label}</TD>'
                f'<TD BGCOLOR="{r.color}" WIDTH="40"> </TD></TR>'
            )
        else:
            legend_rows.append(
                f'    <TR><TD ALIGN="LEFT">{r.label}</TD>'
                f'<TD ALIGN="LEFT">{r.scale:.3e} kmol/m3/s</TD>'
                f'<TD BGCOLOR="{r.color}" WIDTH="40"> </TD></TR>'
            )
    lines.append("  legend [shape=none, margin=0, label=<")
    lines.append('    <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" '
                 'CELLPADDING="6">')
    lines.extend(legend_rows)
    lines.append("    </TABLE>>];")
    lines.append("")

    # --- Nodes ---
    for sp in species_sorted:
        node_id = species_id[sp]
        # Escape special chars for DOT label
        lbl = sp.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'  {node_id} [label="{lbl}"];')
    lines.append("")

    # --- Edges with multi-line coloured labels ---
    # Sort edges by max normalised flux (so most-prominent-anywhere first)
    def _edge_max_norm(pair):
        return max(
            (abs(r.fluxes.get(pair, 0.0)) / r.scale if r.scale > 0 else 0.0)
            for r in runs
        )

    for pair in sorted(edges_set, key=lambda p: -_edge_max_norm(p)):
        src, dst = pair
        # Build label with one line per run, colour-coded
        label_rows = []
        max_norm = 0.0
        for r in runs:
            v = r.fluxes.get(pair, 0.0)
            norm = abs(v) / r.scale if r.scale > 0 else 0.0
            if norm > max_norm:
                max_norm = norm
            # Build the visible text per the requested mode.  All edge
            # fluxes are positive by construction (directed edges carry
            # magnitudes only), so we drop the "+" sign prefix that was
            # adding visual clutter.
            if integrate:
                # Integrated atoms = flux * integrated_dt  (kmol/m^3)
                if r.integrated_dt_s > 0 and v != 0.0:
                    cell = f'{v * r.integrated_dt_s:.2e}'
                else:
                    cell = "&mdash;"
            elif scale_mode == "absolute":
                if v != 0.0:
                    cell = f'{v:.2e}'
                else:
                    cell = "&mdash;"
            else:  # per-run normalised (default)
                if norm >= 0.001:
                    cell = f'{norm:.3f}'
                elif norm > 0:
                    cell = f'{norm:.1e}'
                else:
                    cell = "&mdash;"
            label_rows.append(
                f'<FONT COLOR="{r.color}"><B>{cell}</B></FONT>'
            )
        label_html = '<BR/>'.join(label_rows)
        penwidth = 1.5 + 4.5 * max_norm  # 1.5 .. 6.0
        arrowsize = 0.7 + 0.8 * max_norm
        src_id = species_id[src]
        dst_id = species_id[dst]
        lines.append(
            f'  {src_id} -> {dst_id} ['
            f'penwidth={penwidth:.2f}, arrowsize={arrowsize:.2f}, '
            f'label=<{label_html}>];'
        )

    lines.append("}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _load_species_series(bson_path: str, species_names: List[str]
                         ) -> Dict[str, Tuple["np.ndarray", "np.ndarray", str]]:
    """Read n_<sp> (from plasma PD) and X_<sp> (from combustion DATA) for
    every species in ``species_names`` that the BSON actually contains.

    Returns a dict keyed by species name, value = (t_array, y_array, source)
    where ``source`` is ``"plasma"`` (density in cm^-3) or
    ``"combustion"`` (mole fraction, dimensionless). Species not found in
    the BSON at all are simply omitted from the return.
    """
    import numpy as np

    # Lazy import; phase1_load sits in the sibling `pipeline/` package.
    import sys
    from pathlib import Path
    _here = Path(__file__).resolve().parent
    _pipeline_dir = _here.parent / "pipeline"
    if str(_pipeline_dir) not in sys.path:
        sys.path.insert(0, str(_pipeline_dir))
    from phase1_load.load_data import read_data_0D  # type: ignore

    from utils.species import canonical_species_name  # type: ignore
    DATA, LABELS, PD, LPD = read_data_0D(bson_path, pulse_data=True)
    t_comb = DATA[:, LABELS.index("t")]

    # Build canonical-name -> BSON column index maps so we can match
    # e.g. "N2(a)" (diagram form, canonical) to "n_N2(A)" (BSON form).
    lpd_by_canon = {}
    for i, lab in enumerate(LPD):
        if lab.startswith("n_"):
            lpd_by_canon[canonical_species_name(lab[2:])] = i
    lab_by_canon = {}
    for i, lab in enumerate(LABELS):
        if lab.startswith("X_"):
            lab_by_canon[canonical_species_name(lab[2:])] = i

    series: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}
    for sp in species_names:
        canon = canonical_species_name(sp)
        # Plasma density first (more informative for excited/ionic states).
        if PD.size > 0 and canon in lpd_by_canon:
            t_p = PD[:, LPD.index("t")]
            n = PD[:, lpd_by_canon[canon]]
            series[sp] = (t_p, n, "plasma")
            continue
        if canon in lab_by_canon:
            series[sp] = (t_comb, DATA[:, lab_by_canon[canon]], "combustion")
            continue
        # Not found -- leave out silently; caller reports the miss.
    return series


def _plot_conc_time(runs: List[Run],
                    species_list: List[str],
                    output_dir: str,
                    filename_stem: str = "conc_time") -> Optional[str]:
    """Make a single log-y grid of species-vs-time subplots, one per species,
    all runs overlaid with the same colours as the pathway diagram. Every
    species in the diagram gets a panel; densities are in cm^-3 (from the
    ZDPlaskin n_ columns, which cover both plasma-excited and combustion-
    stable species in the Zhong mechanism).
    """
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        print(f"[rat pathway-compare] --plot-conc-time needs matplotlib: {e}")
        return None

    # Load every run's series once, skipping runs with no BSON.
    loaded: List[Tuple[Run, Dict[str, Tuple]]] = []
    missing_bson = [r.label for r in runs if not r.bson_path]
    if missing_bson:
        print(f"[rat pathway-compare] --plot-conc-time: runs without a BSON "
              f"path (skipped from the time-series plot): {missing_bson}. "
              "Regenerate those fluxes.txt with the current pipeline, or "
              "extend --run with a 4th :bson_path field.")

    for r in runs:
        if not r.bson_path:
            continue
        if not os.path.exists(r.bson_path):
            print(f"[rat pathway-compare] --plot-conc-time: BSON not found "
                  f"for run {r.label!r}: {r.bson_path} -- skipping.")
            continue
        print(f"[rat pathway-compare] --plot-conc-time: reading {r.bson_path} "
              f"(this may take a moment for large BSONs)...")
        try:
            series = _load_species_series(r.bson_path, species_list)
        except Exception as e:
            print(f"[rat pathway-compare] --plot-conc-time: failed to load "
                  f"{r.bson_path}: {e}")
            continue
        loaded.append((r, series))

    if not loaded:
        print("[rat pathway-compare] --plot-conc-time: no runs produced "
              "usable time-series data; skipping concentration plot.")
        return None

    # Keep only species that were found in AT LEAST one run's series. Sort so
    # the more-populous species appear first (they tend to be the ones users
    # care about).
    sp_pops = {}
    for sp in species_list:
        max_val = 0.0
        for _, series in loaded:
            if sp in series:
                _, y, _ = series[sp]
                max_val = max(max_val, float(np.nanmax(np.where(y > 0, y, 0.0))))
        if max_val > 0:
            sp_pops[sp] = max_val
    sp_sorted = sorted(sp_pops, key=lambda s: -sp_pops[s])

    if not sp_sorted:
        print("[rat pathway-compare] --plot-conc-time: no species had usable data")
        return None

    n = len(sp_sorted)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.5 * ncols, 3.0 * nrows),
        squeeze=False, sharex=True,
    )
    for i, sp in enumerate(sp_sorted):
        ax = axes[i // ncols][i % ncols]
        plotted_any = False
        for r, series in loaded:
            if sp not in series:
                continue
            t, y, _src = series[sp]
            # Guard against zeros/negatives for log scale: mask to positive.
            y_pos = np.where(y > 0, y, np.nan)
            ax.plot(t * 1e3, y_pos, color=r.color, linewidth=1.2,
                    label=r.label, alpha=0.9)
            plotted_any = True
        ax.set_title(sp, fontsize=10)
        ax.grid(True, alpha=0.3, which="both")
        if plotted_any:
            try:
                ax.set_yscale("log")
            except Exception:
                pass
        if i // ncols == nrows - 1:
            ax.set_xlabel("t [ms]")
        if i % ncols == 0:
            ax.set_ylabel(r"n [cm$^{-3}$]")
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    handles = [plt.Line2D([0], [0], color=r.color, linewidth=2,
                          label=r.label) for r, _ in loaded]
    fig.legend(handles=handles, loc="upper center",
               ncol=min(4, len(loaded)), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"Concentration vs time for every species in the merged "
                 f"diagram ({n} species, log y)", y=1.02, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png = os.path.join(output_dir, f"{filename_stem}.png")
    out_pdf = os.path.join(output_dir, f"{filename_stem}.pdf")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[rat pathway-compare] Wrote {out_png}")
    print(f"[rat pathway-compare] Wrote {out_pdf}")
    return out_png


def run(args) -> int:
    deps.ensure_required()

    # --- Parse --run specs ---
    if not args.run or len(args.run) < 2:
        print("[rat pathway-compare] ERROR: need at least 2 --run specs "
              "(label:path[:#hexcolor] each).")
        return 2
    if len(args.run) > len(DEFAULT_COLORS):
        print(f"[rat pathway-compare] ERROR: at most {len(DEFAULT_COLORS)} "
              f"runs supported; got {len(args.run)}.")
        return 2

    runs: List[Run] = []
    used_labels = set()
    for i, spec in enumerate(args.run):
        try:
            label, path, color, bson_override = _parse_run_spec(
                spec, DEFAULT_COLORS[i]
            )
        except ValueError as e:
            print(f"[rat pathway-compare] ERROR: {e}")
            return 2
        if label in used_labels:
            print(f"[rat pathway-compare] ERROR: duplicate run label {label!r}.")
            return 2
        used_labels.add(label)
        if not os.path.exists(path):
            print(f"[rat pathway-compare] ERROR: fluxes file not found: {path}")
            return 2
        flux, integ_dt, bson_from_header, n_pulses = _load_fluxes_file(path)
        if not flux:
            print(f"[rat pathway-compare] ERROR: {path} has no parseable edges.")
            return 2
        scale = max(abs(v) for v in flux.values())
        top = _select_top_edges(flux, args.top_n)
        # BSON discovery: explicit 4-field override > header > None.
        bson_path = bson_override or bson_from_header
        runs.append(Run(
            label=label, color=color, fluxes=flux, scale=scale, top_edges=top,
            integrated_dt_s=integ_dt, bson_path=bson_path, n_pulses=n_pulses,
        ))

    print(f"[rat pathway-compare] {len(runs)} runs:")
    for r in runs:
        dt_note = (f", dt={r.integrated_dt_s:.3e} s"
                   if r.integrated_dt_s > 0 else ", dt MISSING in fluxes.txt")
        print(f"  {r.label:<10} color={r.color}  "
              f"scale={r.scale:.3e} kmol/m3/s  "
              f"top {len(r.top_edges)} edges{dt_note}")

    # Validate --integrate flag has dt metadata on every run
    if getattr(args, "integrate", False):
        missing = [r.label for r in runs if r.integrated_dt_s <= 0]
        if missing:
            print(f"[rat pathway-compare] ERROR: --integrate needs "
                  f"'# integrated_dt_s = ...' header in fluxes.txt; these "
                  f"runs are missing it: {missing}. Re-generate those runs "
                  f"with the current pipeline.")
            return 2
        # History: multi-pulse --integrate previously suffered an N^2
        # scaling error because fluxes.txt stored SUM(per-pulse avg_flux)
        # while integrated_dt_s stored SUM(per-pulse dt). The pipeline
        # now divides flux by n_pulses on the final write, so
        # flux * integrated_dt_s = true total atoms over the window.
        #
        # The fix is detected via the `# n_pulses = ...` header. Older
        # fluxes.txt files (pre-Apr-2026) don't have it; they still
        # contain the N^2-inflated sums and need manual division by the
        # run's pulse count. We warn the user on a per-run basis.
        unfixed = [r.label for r in runs if r.n_pulses == 0]
        if unfixed:
            print(f"[rat pathway-compare] note: runs {unfixed} were "
                  f"produced by an older rat version that didn't write "
                  f"the '# n_pulses = ...' metadata header in fluxes.txt. "
                  f"Their --integrate labels will be N-times too large "
                  f"(N = pulses in that run's window). Regenerate with "
                  f"the current rat to get correct numbers.")
        # Separately: the ~0.82 IN/OUT ratio for excited species like
        # N2(a) is NOT a bug. Element-flux routing (a_i/A * b_j) and
        # signed net production (Sum nu_r * rop_r) are different
        # quantities; the element-flux view asymmetry reflects real
        # chemistry, not a bookkeeping error.

    # Report on union vs overlap
    edge_sets = [set(r.top_edges) for r in runs]
    union = set.union(*edge_sets) if edge_sets else set()
    intersection = set.intersection(*edge_sets) if edge_sets else set()
    print(f"[rat pathway-compare] union of top-{args.top_n} edges = "
          f"{len(union)}  (shared across all runs = {len(intersection)})")

    os.makedirs(args.output_dir, exist_ok=True)
    # File-name stem reflects the edge-labelling mode so users can tell at a
    # glance whether a diagram shows normalised ratios, absolute fluxes, or
    # integrated atoms. Default is plain "pathway_compare".
    if getattr(args, "integrate", False):
        stem = "pathway_compare_integrated"
    elif getattr(args, "scale", "per-run") == "absolute":
        stem = "pathway_compare_absolute"
    else:
        stem = "pathway_compare"
    dot_path = os.path.join(args.output_dir, f"{stem}.dot")
    _build_dot(
        runs, args.top_n, dot_path,
        scale_mode=getattr(args, "scale", "per-run"),
        integrate=getattr(args, "integrate", False),
    )
    print(f"[rat pathway-compare] Wrote {dot_path}")

    # Render via Graphviz
    png_path = _render_dot(dot_path, fmt="png")
    pdf_path = _render_dot(dot_path, fmt="pdf")
    if png_path:
        print(f"[rat pathway-compare] Wrote {png_path}")
    if pdf_path:
        print(f"[rat pathway-compare] Wrote {pdf_path}")

    # Optional time-series plot of every species appearing in the merged
    # diagram. Opt-in because it requires reloading each run's BSON
    # (multi-GB for a long Zhong-style simulation). The filename mirrors the
    # diagram stem so you can keep ratio / integrated versions side-by-side.
    if getattr(args, "plot_conc_time", False):
        species_in_diagram = sorted({sp for pair in union for sp in pair})
        print(f"[rat pathway-compare] --plot-conc-time: plotting "
              f"{len(species_in_diagram)} species from the merged diagram "
              f"across {len(runs)} runs.")
        _plot_conc_time(
            runs, species_in_diagram, args.output_dir,
            filename_stem=f"{stem}_conc_time",
        )

    return 0

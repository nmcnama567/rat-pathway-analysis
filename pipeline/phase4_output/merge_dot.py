"""
Accumulate combined fluxes across runs and write reaction-path DOT file.

Writes fluxes.txt for cumulative fluxes and a DOT file for visualization.
Renders DOT to PNG via Graphviz and auto-opens the image.
"""
import os
import math
import shutil
import subprocess
import platform
from typing import Dict, Tuple, Optional

from utils.species import canonical_species_name


def render_dot(dot_path: str, fmt: str = "png") -> Optional[str]:
    """Render a DOT file to an image using Graphviz dot CLI.

    Returns the output image path, or None if Graphviz is not available.
    """
    dot_exe = shutil.which("dot")
    if dot_exe is None:
        print("[WARN] Graphviz 'dot' not found on PATH. Skipping rendering.")
        return None
    out_path = os.path.splitext(dot_path)[0] + f".{fmt}"
    cmd = [dot_exe, f"-T{fmt}", dot_path, "-o", out_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        print(f"[OK] Rendered DOT to {out_path}")
        return out_path
    except subprocess.CalledProcessError as e:
        print(f"[WARN] Graphviz rendering failed: {e.stderr}")
        return None
    except FileNotFoundError:
        print("[WARN] Graphviz 'dot' executable not found.")
        return None


def _try_display(path: str):
    """Try to open the image in the default viewer."""
    try:
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        print(f"[INFO] Could not auto-open {path}. Open manually.")


def Merge(
    dot_out_path: str,
    flux_dict: Dict[Tuple[str, str], float],
    run_idx: int,
    details: bool = False,
    plotter: bool = True,
    *,
    flux_abs_threshold: Optional[float] = None,
    edge_detail: Optional[Dict[Tuple[str, str], Dict[str, float]]] = None,
    full_flux: Optional[Dict[Tuple[str, str], float]] = None,
    pct_of_destination: bool = False,
    prod_pct_cutoff: float = 1.0,
    top_n: Optional[int] = None,
    net_edges: bool = False,
    integrated_dt_s: Optional[float] = None,
    bson_path: Optional[str] = None,
):
    """
    Accumulate combined (combustion + plasma) fluxes across runs and write DOT file.

    Parameters
    ----------
    dot_out_path : str
        Path to write the DOT file.
    flux_dict : dict
        {(src_species, dst_species): flux_abs} for this run (DOT-filtered).
    run_idx : int
        Run index. If 1, starts fluxes.txt from scratch.
    details : bool
        Include per-reaction breakdown in edge labels.
    plotter : bool
        If True, write DOT file from cumulative fluxes.
    flux_abs_threshold : float, optional
        Absolute cutoff for DOT edges.
    edge_detail : dict, optional
        Per-edge reaction breakdown: {(src, dst): {reaction_name: flux}}.
    full_flux : dict, optional
        Complete (unfiltered) flux dict for computing production percentages.
    pct_of_destination : bool
        Edge-label percentage convention. If True, show each reaction's
        contribution as "% of destination species' total production" (the
        Kojima / Lehmann / Zhong convention). If False, each edge's
        reactions are normalised to sum to 100% within the edge itself.
        Default False (the caller sets True for the Zhong-style layout).
    prod_pct_cutoff : float
        Minimum percentage to show on DOT edge labels (default 1.0%).
    top_n : int, optional
        If set, only the top-N edges by absolute flux magnitude are drawn.
        When given alongside flux_abs_threshold, whichever is *more* restrictive
        wins (i.e. at most N edges, and each must exceed the absolute cutoff).
        This is the CHEMKIN-Pro style "show top 15 edges" knob - more intuitive
        than picking a raw threshold in kmol/m^3/s.
    """
    fluxes_path = os.path.join(os.path.dirname(dot_out_path) or ".", "fluxes.txt")
    aggregated_flux = {}

    if run_idx > 1 and os.path.exists(fluxes_path):
        with open(fluxes_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    aggregated_flux[(parts[0], parts[1])] = float(parts[2])
                except ValueError:
                    continue

    for (src, dst), val in flux_dict.items():
        if math.isfinite(val) and val != 0.0:
            key = (canonical_species_name(src), canonical_species_name(dst))
            aggregated_flux[key] = aggregated_flux.get(key, 0.0) + val

    if not aggregated_flux:
        print("[INFO] No fluxes to write.")
        return

    # BUG FIX (Apr 2026, see FLUX_DEBUG_REPORT.md):
    # Previously we wrote `aggregated_flux` directly, which at this point
    # holds the SUM of each pulse's time-averaged flux. Together with
    # `integrated_dt_s = SUM(per-pulse dt)` that produced
    #
    #     flux * dt = (N * avg_per_pulse) * (N * dt_per_pulse)
    #               = N^2 * atoms_per_pulse
    #
    # when the physical total-atoms-over-the-window is only
    #
    #     N * atoms_per_pulse = avg_per_pulse * (N * dt_per_pulse)
    #
    # i.e. the diagram over-reports by a factor of N. On the final
    # (plotter=True) write we therefore divide by `run_idx` (= N), so
    # fluxes.txt stores the **overall per-second average flux** across
    # the window. Downstream:
    #     - flux * integrated_dt_s  --> total atoms through edge (correct)
    #     - the stand-alone pathway DOT's "Scale = ..." legend also
    #       reflects physical per-second average, not the old sum.
    # For single-pulse windows (N=1) the divisor is 1 and this is a no-op.
    # Non-plotter intermediate writes keep the raw SUM so the next
    # pulse's Merge() call accumulates correctly.
    if plotter and run_idx and run_idx > 1:
        aggregated_flux = {k: v / run_idx for k, v in aggregated_flux.items()}

    with open(fluxes_path, "w", encoding="utf-8") as f:
        # Metadata header: downstream tools (e.g. rat pathway-compare
        # --integrate) read this to convert the per-second avg flux back
        # to integrated atoms.
        if integrated_dt_s is not None and integrated_dt_s > 0:
            f.write(f"# integrated_dt_s = {integrated_dt_s:.9e}\n")
        if run_idx:
            f.write(f"# n_pulses = {run_idx}\n")
        if bson_path:
            # Downstream tools (e.g. rat pathway-compare --plot-conc-time)
            # use this to re-open the source simulation and extract species
            # time-series for the species shown in the diagram. Stored as an
            # absolute path so the fluxes file is self-contained.
            f.write(f"# bson = {os.path.abspath(bson_path)}\n")
        f.write("# src_species dst_species flux_abs\n")
        for (src, dst), val in sorted(aggregated_flux.items()):
            f.write(f"{src} {dst} {val:.8e}\n")

    if not plotter:
        print(f"[OK] Updated {fluxes_path} (run_idx={run_idx}, plotter=False)")
        return

    # Optional net-flow collapse, DIAGRAM ONLY (fluxes.txt written above is
    # left untouched). Cantera's ReactionPathDiagram in its default
    # NetFlowType draws one signed edge per species pair; rat's per-pair
    # dict keeps both directions, so to reproduce that view we subtract the
    # opposing edge here and keep the residual in its dominant direction.
    # Used by the V1 Cantera-replication case; off by default so the PAC
    # diagrams keep their physically informative round-trip edges.
    diagram_flux = aggregated_flux
    if net_edges:
        netted: Dict[Tuple[str, str], float] = {}
        done = set()
        for (a, b), v in aggregated_flux.items():
            if a == b or (a, b) in done or (b, a) in done:
                continue
            net = v - aggregated_flux.get((b, a), 0.0)
            done.add((a, b))
            done.add((b, a))
            if net > 0:
                netted[(a, b)] = net
            elif net < 0:
                netted[(b, a)] = -net
        diagram_flux = netted

    plot_flux = {
        k: v for k, v in diagram_flux.items()
        if abs(v) > float(flux_abs_threshold or 0)
    }
    if not plot_flux:
        plot_flux = dict(diagram_flux)

    # Optional CHEMKIN-Pro style "top N edges" filter. Applied AFTER the
    # absolute threshold so both knobs compose cleanly.
    if top_n is not None and top_n > 0 and len(plot_flux) > top_n:
        kept = sorted(plot_flux.items(), key=lambda kv: -abs(kv[1]))[:top_n]
        plot_flux = dict(kept)
        derived_thresh = min(abs(v) for _, v in kept)
        print(f"[INFO] top_n={top_n} -> keeping top {top_n} edges "
              f"(derived |flux| threshold = {derived_thresh:.3e} kmol/m3/s)")

    # Compute total production per species from ALL edges (for Zhong-style labels)
    total_production = {}
    prod_source = full_flux if full_flux else plot_flux
    for (src, dst), val in prod_source.items():
        if src != dst:
            total_production[dst] = total_production.get(dst, 0.0) + abs(val)

    species_in_flux = set()
    for src, dst in plot_flux:
        species_in_flux.add(src)
        species_in_flux.add(dst)

    label_to_node = {}
    for idx, sp in enumerate(sorted(species_in_flux)):
        label_to_node[sp] = f"s{idx}"

    max_flux = max(abs(v) for v in plot_flux.values())
    scale = max_flux if max_flux > 0 else 1.0

    dot_lines = [
        "digraph reaction_path {",
        f'  label="Combined Reaction Path\\nScale = {scale:.6g}";',
        '  fontname="Helvetica";',
        '  node [fontname="Helvetica", shape=box];',
        "",
    ]

    for (src, dst), f_abs in sorted(plot_flux.items(), key=lambda kv: -abs(kv[1])):
        f_norm = f_abs / scale
        penwidth = 2.0 + 4.0 * abs(f_norm)
        arrowsize = penwidth / 2.0
        saturation = 0.5 + 0.5 * abs(f_norm)

        contribs = {}
        if details and edge_detail and (src, dst) in edge_detail:
            contribs = edge_detail[(src, dst)]

        if details and contribs:
            if pct_of_destination and dst in total_production and total_production[dst] > 0:
                # Zhong-style: % of destination species' TOTAL production
                label_parts = [f" {f_norm:.3g}"]
                for name, f_c in sorted(contribs.items(), key=lambda kv: -abs(kv[1])):
                    perc = 100.0 * abs(f_c) / total_production[dst]
                    if perc >= prod_pct_cutoff:
                        label_parts.append(f"\\l  {name} ({perc:.1f}%)")
                label_str = "".join(label_parts) + "\\l"
            else:
                # Original mode: % of this edge's flux
                total_abs = sum(abs(v) for v in contribs.values())
                if total_abs > 0:
                    label_parts = [f" {f_norm:.3g}"]
                    for name, f_c in sorted(contribs.items(), key=lambda kv: -abs(kv[1])):
                        perc = 100.0 * abs(f_c) / total_abs
                        if perc > 0.5:
                            label_parts.append(f"\\l + {name} ({perc:.0f}%)")
                    label_str = "".join(label_parts) + "\\l"
                else:
                    label_str = f" {f_norm:.3g}"
        else:
            label_str = f" {f_norm:.3g}"

        src_node = label_to_node[src]
        dst_node = label_to_node[dst]
        dot_lines.append(
            f"  {src_node} -> {dst_node} "
            f'[fontname="Helvetica", '
            f"penwidth={penwidth:.2f}, "
            f"arrowsize={arrowsize:.2f}, "
            f'color="0.7, {saturation:.3f}, 0.9", '
            f'label="{label_str}"];'
        )

    dot_lines.append("")

    for sp in sorted(species_in_flux):
        node_id = label_to_node[sp]
        dot_lines.append(f'  {node_id} [label="{sp}"];')

    dot_lines.append("}")

    with open(dot_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(dot_lines) + "\n")

    print(
        f"[OK] Wrote reaction-path DOT to {dot_out_path} "
        f"(scale={scale:.6g}, {len(plot_flux)} edges)"
    )
    print(f"[OK] Wrote cumulative fluxes to {fluxes_path} (run_idx={run_idx})")

    # Render DOT to PNG and display (only if the pipeline config asks
    # for it -- `rat flux` disables rendering because it only cares
    # about the raw fluxes.txt / PFA files).
    try:
        import config as _cfg  # type: ignore
        _render = getattr(_cfg, "render_dot", True)
    except Exception:
        _render = True
    if _render:
        png_path = render_dot(dot_out_path, fmt="png")
        if png_path:
            _try_display(png_path)

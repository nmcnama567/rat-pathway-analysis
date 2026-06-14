"""
Main entry point for the simulation flux analysis pipeline.

Run: python run.py
Use --batch to skip interactive prompts for unclassified reactions.
"""
import os
import sys

import numpy as np
import cantera as ct

# Ensure pipeline directory is on path
_pipeline_dir = os.path.dirname(os.path.abspath(__file__))
if _pipeline_dir not in sys.path:
    sys.path.insert(0, _pipeline_dir)

import config
from utils.report import report
from phase1_load import load, load_grouped_species, load_reaction_overrides, select_pulse_number
from phase2_timeslice import align_combustion_data
from phase3_flux import (
    read_plasma_data,
    Plasma,
    Combustion,
    _preparse_plasma_reactions,
)
from phase3_flux.plasma_flux import reset_plasma_cache
from phase4_output import Merge
from phase4_output.pfa_summary import pfa_species_breakdown
from utils.species import count_element_atoms, count_element_atoms_single
from utils.terminal import print_rat_banner, ProgressBar


def main():
    reset_plasma_cache()
    # Also clear the warning report so state doesn't leak between successive
    # CLI invocations in the same Python process (e.g. repeated rat pathway
    # calls or unit tests).
    report.reset()

    # ---- Preloaded-arrays hook (rat pathway Win 1 fix) ----
    # If a caller (e.g. the rat CLI wrapper) already loaded the BSON and
    # injected DATA/LABELS/PD/LPD/pulse_nos into this module's globals,
    # reuse them instead of re-reading a multi-GB file. Plain `python
    # run.py` still hits the original load() path since these globals
    # are absent.
    _g = globals()
    if ("preloaded_DATA" in _g and "preloaded_LABELS" in _g
            and "preloaded_PD" in _g and "preloaded_LPD" in _g
            and "preloaded_pulse_nos" in _g):
        DATA       = _g["preloaded_DATA"]
        LABELS     = _g["preloaded_LABELS"]
        PD         = _g["preloaded_PD"]
        LPD        = _g["preloaded_LPD"]
        pulse_nos  = _g["preloaded_pulse_nos"]
        print("[run.py] Using preloaded BSON arrays (single-pass mode)")
    else:
        DATA, LABELS, PD, LPD, pulse_nos = load(
            config.input_data, pulse_data=True, PRF=config.PRF
        )

    # Detect combustion-only mode (no plasma data in BSON)
    combustion_only = PD.size == 0

    # Pulse detection summary
    n_pulses = pulse_nos.shape[0]
    pulse_ids = pulse_nos[:, 0].astype(int)

    if combustion_only:
        print(f"\U0001F400 [MODE] Combustion-only (no plasma data)")
        print(f"  Timesteps: {DATA.shape[0]}")
        print(f"  Time range: {DATA[0, 0]:.6g} to {DATA[-1, 0]:.6g} s")
    else:
        t_plasma = PD[:, 0]
        print(f"\U0001F400 [PULSE] Pulse detection summary:")
        print(f"  E/N threshold: {config.EN_threshold} Td")
        print(f"  PRF: {config.PRF:.0f} Hz (period = {1/config.PRF*1e6:.1f} us)")
        print(f"  Pulses detected: {n_pulses}")
        print(f"  Pulse IDs: {pulse_ids[0]} to {pulse_ids[-1]}")
        print(f"  Time range: {t_plasma[0]:.6g} to {t_plasma[-1]:.6g} s")

    report.info("Config", f"Input: {config.input_data}")
    report.info("Config", f"Mechanism: {config.CombMechanism}")
    report.info("Config", f"Element tracked: {config.track}")
    report.info("Config", f"Flow type: {config.flow_type}, region: {config.region}")
    report.info("Config", f"Flux threshold: {config.flux_threshold} kmol/m3/s")
    report.info("Config", f"P = {config.P} Pa, PRF = {config.PRF:.0f} Hz, EN_threshold = {config.EN_threshold} Td")
    if combustion_only:
        report.info("Mode", "Combustion-only (no plasma data in BSON)")
    else:
        report.info("Pulse", f"{n_pulses} pulses detected (IDs {pulse_ids[0]}-{pulse_ids[-1]})")

    selected_rows = select_pulse_number(pulse_nos)
    selected_rows = np.atleast_1d(selected_rows).astype(int)

    gas = ct.Solution(config.CombMechanism)
    print(f"\U0001F400 [UPDATE] Loaded combustion mechanism from {config.CombMechanism}.")

    if not os.path.exists(config.grouped_species_path):
        with open(config.grouped_species_path, "w", encoding="utf-8") as f:
            pass
        print("Created empty grouped_species.txt")
    reaction_overrides = load_reaction_overrides(config.reaction_overrides_path)
    if reaction_overrides:
        print(
            f"[OVERRIDES] Loaded {len(reaction_overrides)} reaction overrides from "
            f"{config.reaction_overrides_path}"
        )

    alias_to_main = load_grouped_species(config.grouped_species_path)
    if alias_to_main:
        print(
            f"[GROUPED] Loaded {len(alias_to_main)} alias mappings from "
            f"{config.grouped_species_path}"
        )
        if config.interactive:
            with open(config.grouped_species_path, "r", encoding="utf-8") as f:
                print(f"[GROUPED] Contents:\n{f.read()}")
            input("Check grouped_species.txt and save if needed. Press Enter to continue...")

    element_atoms = {}
    plasma_templates = {}
    plasma_reaction_labels = set()

    # Build Cantera reaction fingerprints for Option 2 (fix-overlap=drop).
    # Each fingerprint is (sorted reactants, sorted products) with electrons
    # excluded — so a plasma `E+X->E+Y` matches a Cantera `X->Y`.
    cantera_fingerprints = None
    if getattr(config, "fix_overlap", "none") == "drop":
        from phase3_flux.plasma_flux import _canonical_rxn_fingerprint
        cantera_fingerprints = {
            _canonical_rxn_fingerprint(dict(rxn.reactants), dict(rxn.products))
            for rxn in gas.reactions()
        }
        print(f"\U0001F400 [FIX-OVERLAP=drop] Built {len(cantera_fingerprints)} "
              f"Cantera fingerprints; overlapping plasma reactions will be "
              f"dropped from the plasma template list.")

    if not combustion_only:
        _row0 = int(selected_rows[0])
        _PD0 = PD[int(pulse_nos[_row0, 1]) : int(pulse_nos[_row0, 2]) + 1, :]
        _kf_map0, _n_map0, _, _reaction_alias0 = read_plasma_data(
            LPD, _PD0, alias_to_main=alias_to_main, interactive=config.interactive, P=config.P,
            reaction_overrides=reaction_overrides,
        )
        element_atoms = count_element_atoms(list(_n_map0.keys()), element=config.track)
        plasma_templates = _preparse_plasma_reactions(
            _kf_map0, _n_map0, element_atoms, config.track,
            reaction_alias=_reaction_alias0,
            cantera_fingerprints=cantera_fingerprints,
        )
        plasma_reaction_labels = set(_reaction_alias0.values())
        print(
            f"\U0001F400 [PREPARSE] {len(plasma_templates)} usable plasma reactions, "
            f"{len(element_atoms)} species with element counts."
        )

    # ---- Rat banner: all interactive prompts done, computation starts ----
    print_rat_banner()

    comb_element_atoms = {
        sp: count_element_atoms_single(sp, config.track) for sp in gas.species_names
    }

    mech_species_lower = {s.lower() for s in gas.species_names}
    comb_keep_indices = []
    comb_keep_labels = []
    for i, var in enumerate(LABELS):
        if var.lower().startswith("x_"):
            if var[2:].lower() not in mech_species_lower:
                continue
        comb_keep_indices.append(i)
        comb_keep_labels.append(var)

    _out_dir = config.output_dir
    os.makedirs(_out_dir, exist_ok=True)

    dot_file = os.path.join(
        _out_dir,
        os.path.splitext(os.path.basename(config.input_data))[0] + ".dot",
    )

    fluxes_path = os.path.join(_out_dir, "fluxes.txt")
    if os.path.exists(fluxes_path):
        os.remove(fluxes_path)

    reaction_totals = {}
    t_full_list = []
    EN_full_list = []
    n_full_dict = {}
    all_runs_flux = {}
    all_runs_detail = {}
    n_runs = len(selected_rows)
    total_integrated_dt = 0.0   # sum of the time window each pulse contributed
    pbar = ProgressBar(n_runs, prefix="\U0001F400 Pulse")
    for run_idx, row_idx in enumerate(selected_rows, start=1):
        pulse_id = int(pulse_nos[row_idx, 0])
        comb_start_idx = int(pulse_nos[row_idx, 3])
        comb_end_idx_in = int(pulse_nos[row_idx, 4])
        comb_end_idx_ex = comb_end_idx_in + 1

        if combustion_only:
            # Use full DATA range, no plasma alignment
            DATA_pulse = DATA[comb_start_idx:comb_end_idx_ex, :]
            Data_comb = DATA_pulse[:, comb_keep_indices]
            Variables_comb = comb_keep_labels

            avg_flux = {}
            plasma_detail = {}
            idx_start = 0
            idx_end = Data_comb.shape[0]
        else:
            pl_start_idx = int(pulse_nos[row_idx, 1])
            pl_end_idx_in = int(pulse_nos[row_idx, 2])
            pl_end_idx_ex = pl_end_idx_in + 1

            PD_pulse = PD[pl_start_idx:pl_end_idx_ex, :]
            DATA_pulse = DATA[comb_start_idx:comb_end_idx_ex, :]

            DATA_aligned, _ = align_combustion_data(
                PD_pulse, LPD, DATA_pulse, LABELS
            )

            Variables_comb = comb_keep_labels
            Data_comb = DATA_aligned[:, comb_keep_indices]

            kf_map, n_map, scalars, reaction_alias = read_plasma_data(
                LPD, PD_pulse, alias_to_main=alias_to_main,
                interactive=config.interactive, P=config.P,
                reaction_overrides=reaction_overrides,
            )

            # Option 1 (fix-overlap=split): when the user asks for "both"
            # (whole cycle), run plasma on the discharge only and combustion
            # on the afterglow only. This avoids double-counting the 45
            # reactions shared between the two mechanisms (see
            # FLUX_IDENTITY_REPORT.md).
            _effective_region = config.region
            if (getattr(config, "fix_overlap", "none") == "split"
                    and config.region == "both"):
                _effective_region = "pulse"

            avg_flux, idx_start, idx_end, plasma_detail = Plasma(
                kf_map, n_map, scalars, element_atoms, plasma_templates,
                P=config.P, threshold=0.0, region=_effective_region,
                EN_threshold=config.EN_threshold,
            )
            # Accumulate the integration window for this pulse. For Option 1
            # (split), this pulse contributes the FULL cycle duration, not
            # just the plasma discharge portion, so downstream tools see a
            # consistent per-second average. See the _plasma_scale /
            # _comb_scale calculation below for how the two kernels' time
            # windows are recombined.
            _t_win = scalars["t"]
            if idx_end > idx_start:
                _last = min(idx_end, len(_t_win) - 1)
                _plasma_window_dt = float(_t_win[_last] - _t_win[idx_start])
            else:
                _plasma_window_dt = 0.0

            # For Option 1 split mode, we want combustion to integrate over
            # the complementary (afterglow) window: from where the plasma
            # discharge ended up to the end of the cycle. We also need to
            # reweight both kernels' avg-flux outputs so they can be summed
            # as a full-cycle average.
            _plasma_scale = 1.0
            _comb_scale = 1.0
            if (getattr(config, "fix_overlap", "none") == "split"
                    and config.region == "both"):
                _comb_idx_start = idx_end          # afterglow starts here
                _comb_idx_end = Data_comb.shape[0]
                # Full cycle dt = plasma window of the entire PD slice
                _full_cycle_dt = float(_t_win[-1] - _t_win[0])
                _afterglow_dt = max(_full_cycle_dt - _plasma_window_dt, 0.0)
                # Plasma avg_flux is per-second averaged over the discharge
                # window only. To get "average contribution per-second over
                # the full cycle" we multiply by (discharge_dt/full_dt).
                if _full_cycle_dt > 0:
                    _plasma_scale = _plasma_window_dt / _full_cycle_dt
                    _comb_scale = _afterglow_dt / _full_cycle_dt
                total_integrated_dt += _full_cycle_dt
            else:
                _comb_idx_start = idx_start
                _comb_idx_end = idx_end
                total_integrated_dt += _plasma_window_dt

            # Apply the scale to plasma avg_flux and plasma_detail.
            if _plasma_scale != 1.0:
                avg_flux = {k: v * _plasma_scale for k, v in avg_flux.items()}
                plasma_detail = {
                    k: {lb: val * _plasma_scale for lb, val in d.items()}
                    for k, d in plasma_detail.items()
                }

            # Accumulate time series data
            t_full_list.extend(scalars["t"].tolist())
            EN_full_list.extend(scalars["EN"].tolist())
            for sp, arr in n_map.items():
                if sp not in n_full_dict:
                    n_full_dict[sp] = []
                n_full_dict[sp].extend(arr.tolist())

        # In combustion-only mode the Option-1-split branch above didn't
        # execute, so fall back to the default window there.
        _cs = locals().get("_comb_idx_start", idx_start)
        _ce = locals().get("_comb_idx_end", idx_end)
        _comb_scale_local = locals().get("_comb_scale", 1.0)
        comb_flux, comb_detail = Combustion(
            idx_start=_cs,
            idx_end=_ce,
            threshold=0.0,
            element=config.track,
            Data=Data_comb,
            LABELS=Variables_comb,
            flow_type=config.flow_type,
            P=config.P,
            comb_element_atoms=comb_element_atoms,
            gas=gas,
        )
        # Option 1 reweight: combustion avg is per-sec averaged over
        # afterglow only; convert to full-cycle per-sec.
        if _comb_scale_local != 1.0:
            comb_flux = {k: v * _comb_scale_local for k, v in comb_flux.items()}
            comb_detail = {
                k: {lb: val * _comb_scale_local for lb, val in d.items()}
                for k, d in comb_detail.items()
            }

        # Full combined flux (no threshold) — for PFA and production % labels
        combined_flux_full = {}
        for pair, val in comb_flux.items():
            combined_flux_full[pair] = combined_flux_full.get(pair, 0.0) + val
        for pair, val in avg_flux.items():
            combined_flux_full[pair] = combined_flux_full.get(pair, 0.0) + val

        # Historical note: a per-pulse threshold filter used to live here.
        # It was removed (Apr 2026) because it hid physically important
        # quenching channels --- e.g. N2(a) -> N2, which at the Zhong
        # conditions averages ~9.4e-6 kmol/m3/s per pulse, just below the
        # 1e-5 default cutoff, even though it is the dominant N2(a) sink
        # and should obviously appear in a pathway diagram. The threshold
        # is now applied only at the rendering / top-N stage inside
        # merge_dot.Merge(), after all pulses have been aggregated.

        # Full detail (no threshold filtering)
        combined_detail = {}
        for detail_src in (plasma_detail, comb_detail):
            if detail_src:
                for pair, label_dict in detail_src.items():
                    if pair not in combined_detail:
                        combined_detail[pair] = {}
                    for lb, val in label_dict.items():
                        combined_detail[pair][lb] = (
                            combined_detail[pair].get(lb, 0.0) + val
                        )

        for (src, dst), label_dict in combined_detail.items():
            for label, flux in label_dict.items():
                reaction_totals[label] = reaction_totals.get(label, 0) + abs(flux)

        # Accumulate FULL (unfiltered) flux and detail for PFA summary
        for pair, val in combined_flux_full.items():
            all_runs_flux[pair] = all_runs_flux.get(pair, 0.0) + val
        for pair, label_dict in combined_detail.items():
            if pair not in all_runs_detail:
                all_runs_detail[pair] = {}
            for lb, val in label_dict.items():
                all_runs_detail[pair][lb] = all_runs_detail[pair].get(lb, 0.0) + val

        plotter = run_idx == n_runs
        Merge(
            dot_file,
            combined_flux_full,           # <-- UNFILTERED; threshold applied at render time only
            run_idx,
            details=config.details,
            plotter=plotter,
            flux_abs_threshold=config.flux_threshold,
            edge_detail=combined_detail,
            full_flux=combined_flux_full,
            pct_of_destination=config.pct_of_destination_labels,
            prod_pct_cutoff=config.prod_pct_cutoff,
            net_edges=getattr(config, "net_edges", False),
            integrated_dt_s=total_integrated_dt if plotter else None,
            bson_path=config.input_data if plotter else None,
        )
        pbar.update(run_idx)

    # Average accumulated fluxes/detail across runs for PFA summary
    if n_runs > 1:
        for pair in all_runs_flux:
            all_runs_flux[pair] /= n_runs
        for pair in all_runs_detail:
            for lb in all_runs_detail[pair]:
                all_runs_detail[pair][lb] /= n_runs
        for label in reaction_totals:
            reaction_totals[label] /= n_runs

    # Merge plasma + combustion element atoms for PFA summary
    merged_element_atoms = dict(element_atoms)
    merged_element_atoms.update(comb_element_atoms)

    # Write PFA species breakdown
    pfa_text = pfa_species_breakdown(
        all_runs_flux, all_runs_detail, merged_element_atoms,
        element_symbol=config.track, top_n=10,
    )
    pfa_path = os.path.join(_out_dir, "pfa_breakdown.txt")
    with open(pfa_path, "w", encoding="utf-8") as f:
        f.write(pfa_text)
    print(f"\U0001F400 [OK] PFA species breakdown written to {pfa_path}")
    print(pfa_text[:3000])

    # Write complete PFA breakdown (no filtering)
    pfa_complete_text = pfa_species_breakdown(
        all_runs_flux, all_runs_detail, merged_element_atoms,
        element_symbol=config.track, top_n=9999, min_pct=0.0,
    )
    pfa_complete_path = os.path.join(_out_dir, "pfa_breakdown_complete.txt")
    with open(pfa_complete_path, "w", encoding="utf-8") as f:
        f.write(pfa_complete_text)
    print(f"\U0001F400 [OK] Complete PFA breakdown written to {pfa_complete_path}")

    # Write reaction popularity ranking
    popularity_path = os.path.join(_out_dir, "reaction_popularity.txt")
    sorted_reactions = sorted(
        reaction_totals.items(), key=lambda kv: -kv[1]
    )
    with open(popularity_path, "w", encoding="utf-8") as f:
        f.write("# Rank  Reaction  Total_flux_kmol_m3_s  Source\n")
        for rank, (label, total) in enumerate(sorted_reactions, start=1):
            source = "plasma" if label in plasma_reaction_labels else "combustion"
            f.write(f"{rank}\t{label}\t{total:.8e}\t{source}\n")
    print(f"\U0001F400 [OK] Reaction popularity written to {popularity_path}")

    # ---- Machine-readable flux dump ----
    # Everything pfa_breakdown*.txt shows as rounded percentages, plus the
    # plasma/combustion source tag per reaction, in one JSON. Downstream
    # tools (production/consumption analysis, provenance propagation,
    # NOx budgets) need the raw per-reaction per-edge fluxes, not the
    # 1-decimal display values.
    import json
    edges_json = []
    for (src, dst), val in sorted(all_runs_flux.items(), key=lambda kv: -kv[1]):
        edges_json.append({
            "src": src,
            "dst": dst,
            "flux": val,
            "reactions": all_runs_detail.get((src, dst), {}),
        })
    flux_detail = {
        "meta": {
            "bson": config.input_data,
            "mechanism": config.CombMechanism,
            "element": config.track,
            "region": config.region,
            "flow_type": config.flow_type,
            "n_runs": n_runs,
            "integrated_dt_s": total_integrated_dt,
            "P_Pa": config.P,
            "PRF_Hz": config.PRF,
            "units": ("element-atom flux in kmol/m3/s, time-averaged over "
                      "the integration window; edge flux = sum over its "
                      "reactions; species production = sum of in-edges, "
                      "consumption = sum of out-edges (divide by "
                      "element_atoms[sp] for molar rates)"),
        },
        "plasma_reactions": sorted(plasma_reaction_labels),
        "element_atoms": {sp: int(n) for sp, n in merged_element_atoms.items()},
        "edges": edges_json,
    }
    flux_detail_path = os.path.join(_out_dir, "flux_detail.json")
    with open(flux_detail_path, "w", encoding="utf-8") as f:
        json.dump(flux_detail, f, indent=1)
    print(f"\U0001F400 [OK] Machine-readable flux detail written to {flux_detail_path}")

    # ---- Species concentration time plots ----
    # Gated by config.render_dot: `rat flux` disables rendering to keep
    # the output directory to just the raw flux / PFA / verification files.
    import matplotlib.pyplot as plt

    if getattr(config, "render_dot", True) and t_full_list:
        t_arr = np.array(t_full_list)

        # Plot 1: Species appearing in the flux diagram (species_for_flux)
        dot_species = set()
        for (src, dst) in all_runs_flux:
            dot_species.add(src)
            dot_species.add(dst)
        dot_species.discard("E")
        dot_species.discard("e")
        dot_species.discard("ANY_NEUTRAL")

        plot1_species = [sp for sp in sorted(dot_species) if sp in n_full_dict]
        if plot1_species:
            fig1, ax1 = plt.subplots(figsize=(12, 6))
            for sp in plot1_species:
                n_arr = np.array(n_full_dict[sp])
                if len(n_arr) == len(t_arr) and np.any(n_arr > 0):
                    ax1.semilogy(t_arr, np.maximum(n_arr, 1e-1), label=sp, alpha=0.8)
            ax1.set_xlabel("Time (s)")
            ax1.set_ylabel("n (cm$^{-3}$)")
            ax1.set_title("Species appearing in flux diagram")
            ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
            ax1.grid(True, alpha=0.3)
            fig1.tight_layout()
            path1 = os.path.join(_out_dir, "species_for_flux.png")
            fig1.savefig(path1, dpi=150, bbox_inches="tight")
            plt.close(fig1)
            print(f"\U0001F400 [OK] Flux species plot: {path1}")

        # Plot 2: Top 10 species by time-integrated concentration
        integrated = {}
        for sp, n_list in n_full_dict.items():
            if sp in ("E", "e", "ANY_NEUTRAL"):
                continue
            n_arr = np.array(n_list)
            if len(n_arr) == len(t_arr) and np.any(n_arr > 0):
                integrated[sp] = float(np.trapezoid(n_arr, t_arr))

        top10 = sorted(integrated, key=lambda s: -integrated[s])[:10]
        if top10:
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            for sp in top10:
                n_arr = np.array(n_full_dict[sp])
                ax2.semilogy(t_arr, np.maximum(n_arr, 1e-1), label=sp, alpha=0.8)
            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("n (cm$^{-3}$)")
            ax2.set_title("Top 10 species by time-integrated concentration")
            ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            ax2.grid(True, alpha=0.3)
            fig2.tight_layout()
            path2 = os.path.join(_out_dir, "species_top10_integrated.png")
            fig2.savefig(path2, dpi=150, bbox_inches="tight")
            plt.close(fig2)
            print(f"\U0001F400 [OK] Top 10 integrated species plot: {path2}")

    print(f"\U0001F400 [DONE] DOT file written to {dot_file}.")

    # Write and print summary report
    report.info("Output", f"DOT file: {dot_file}")
    report.info("Output", f"PFA breakdown: {pfa_path}")
    report.info("Output", f"Reaction popularity: {popularity_path}")
    report_path = os.path.join(_out_dir, "run_summary.txt")
    report.write(report_path)
    report.print_summary()
    if report.has_warnings:
        print(f"\n\U0001F400 [!] Summary report with warnings saved to {report_path}")
    else:
        print(f"\n\U0001F400 [OK] Summary report saved to {report_path}")


if __name__ == "__main__":
    main()

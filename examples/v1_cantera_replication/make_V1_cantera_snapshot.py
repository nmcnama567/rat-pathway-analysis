"""
V1 -- Cantera reaction-path replication: BSON adapter.

Reproduces the Cantera reaction_path example
(https://cantera.org/3.1/examples/python/kinetics/reaction_path.html)
verbatim, captures the gas state at the moment the reactor crosses
T = 1900 K, and writes a 2-timestep BSON in the schema rat expects.

The two timesteps are constructed as a forward-Euler self-consistent
pair:

    state[0] = snapshot
    state[1] = snapshot + (nu . rop) * dt

where dt = 1 ns is short enough for the linearisation to be exact to
floating-point precision. With the trajectory built this way, rat's
trapezoidal flux integral over the 2-step window produces predicted
species changes Delta_n = nu . rop * dt that match the actual
(stored) Delta_n exactly, so rat's mass-balance verification passes
cleanly.

Outputs (written to the same directory as this script):
    V1_cantera_snapshot.bson         BSON for `rat pathway --window snapshot`
    V1_cantera_diagram_data.txt      Cantera's diagram.get_data() text dump
    V1_cantera_reference.dot         Cantera's rendered DOT graph
    V1_cantera_reference.json        Snapshot state + Cantera runtime metadata
"""
from __future__ import annotations

import json
import os
import time

import bson  # pymongo's bson
import cantera as ct
import numpy as np


# Universal gas constant (Cantera-consistent value)
R_UNIVERSAL = 8.314462618  # J/(mol*K)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))

    # -----------------------------------------------------------------
    # Reproduce the Cantera example verbatim.
    # -----------------------------------------------------------------
    gas = ct.Solution("gri30.yaml")
    gas.TPX = 1300.0, ct.one_atm, "CH4:0.4, O2:1, N2:3.76"
    r = ct.IdealGasReactor(gas)
    net = ct.ReactorNet([r])

    t_start = time.perf_counter()
    while r.T < 1900.0:
        net.step()
    cantera_runtime_s = time.perf_counter() - t_start

    print(f"[V1 adapter] Cantera reactor reached T = {r.T:.2f} K "
          f"in {cantera_runtime_s*1000:.1f} ms")

    # -----------------------------------------------------------------
    # Capture the snapshot state.
    # -----------------------------------------------------------------
    T_snap = float(r.T)
    P_snap = float(r.thermo.P)
    X_snap = np.array(r.thermo.X, dtype=np.float64)
    rop_snap = np.array(r.thermo.net_rates_of_progress, dtype=np.float64)

    species_names = list(r.thermo.species_names)
    reaction_eqs = list(r.thermo.reaction_equations())
    n_species = len(species_names)
    n_reactions = len(reaction_eqs)

    print(f"[V1 adapter] snapshot: T = {T_snap:.2f} K, "
          f"P = {P_snap:.1f} Pa, "
          f"{n_species} species, {n_reactions} reactions")

    # -----------------------------------------------------------------
    # Forward-Euler step that keeps mass balance self-consistent.
    # -----------------------------------------------------------------
    nu_react = r.thermo.reactant_stoich_coeffs   # (n_species, n_reactions)
    nu_prod = r.thermo.product_stoich_coeffs     # (n_species, n_reactions)
    if callable(nu_react):
        nu_react = nu_react()
        nu_prod = nu_prod()
    nu = nu_prod - nu_react   # net stoichiometric matrix

    dt = 1.0e-9   # 1 ns -- linearisation regime

    # Total molar density and species concentrations at the snapshot.
    n_total_snap = P_snap / (R_UNIVERSAL * T_snap)   # mol/m^3
    c_snap = X_snap * n_total_snap                   # mol/m^3 per species

    # One forward-Euler step.
    delta_c = nu @ rop_snap * dt                     # mol/m^3 per species
    c_new = c_snap + delta_c
    n_total_new = float(c_new.sum())
    X_new = c_new / n_total_new
    P_new = n_total_new * R_UNIVERSAL * T_snap       # P consistent at constant T

    # -----------------------------------------------------------------
    # Pack into rat's BSON schema.
    #
    # Schema (combustion-only; plasma half omitted):
    #   t            -> 1D float64 [N]
    #   T            -> 1D float64 [N]
    #   P_avg_inst   -> 1D float64 [N]
    #   X            -> bytes corresponding to a (n_species, N) C-order
    #                   array, with stored "size" = [N, n_species].
    #                   The reader does
    #                     reshape(size[::-1])  ->  transpose
    #                   which recovers (N, n_species).
    #   spec_names   -> list of strings
    # -----------------------------------------------------------------
    N_steps = 2
    t_arr = np.array([0.0, dt], dtype=np.float64)
    T_arr = np.array([T_snap, T_snap], dtype=np.float64)
    P_arr = np.array([P_snap, P_new], dtype=np.float64)

    X_arr = np.zeros((N_steps, n_species), dtype=np.float64)
    X_arr[0, :] = X_snap
    X_arr[1, :] = X_new
    X_bytes = np.ascontiguousarray(X_arr.T).tobytes()

    doc = {
        "t":          {"data": t_arr.tobytes(),  "size": [N_steps]},
        "T":          {"data": T_arr.tobytes(),  "size": [N_steps]},
        "P_avg_inst": {"data": P_arr.tobytes(),  "size": [N_steps]},
        "X":          {"data": X_bytes,          "size": [N_steps, n_species]},
        "spec_names": species_names,
    }

    bson_path = os.path.join(here, "V1_cantera_snapshot.bson")
    with open(bson_path, "wb") as f:
        f.write(bson.encode(doc))
    bson_size_kb = os.path.getsize(bson_path) / 1024.0
    print(f"[V1 adapter] wrote {bson_path}  ({bson_size_kb:.1f} kB)")

    # Tiny TOML companion so rat's PRF-from-TOML lookup doesn't error
    # on this combustion-only run. The PRF value is irrelevant for a
    # combustion-only BSON (rat synthesises a single pulse), but the
    # field must be present.
    toml_path = os.path.join(here, "input_V1_cantera_snapshot.toml")
    with open(toml_path, "w", encoding="utf-8") as f:
        f.write("# Companion TOML for the V1 Cantera-snapshot BSON.\n")
        f.write("# PRF is not physically meaningful here (no plasma);\n")
        f.write("# rat requires the field but does not act on it.\n")
        f.write("PRF = 1.0  # kHz, placeholder\n")
        f.write("P0 = {0:g}  # Pa\n".format(P_snap))
        f.write("T0 = {0:g}  # K\n".format(T_snap))
    print(f"[V1 adapter] wrote {toml_path}")

    # -----------------------------------------------------------------
    # Cantera's reference outputs for the comparison table.
    # -----------------------------------------------------------------
    diagram = ct.ReactionPathDiagram(gas, "N")
    diagram.title = "Reaction path diagram following N"
    diagram.label_threshold = 0.01

    data_text = diagram.get_data()
    data_path = os.path.join(here, "V1_cantera_diagram_data.txt")
    with open(data_path, "w", encoding="utf-8") as f:
        f.write(data_text)
    print(f"[V1 adapter] wrote {data_path}  ({len(data_text)} chars)")

    dot_path = os.path.join(here, "V1_cantera_reference.dot")
    diagram.write_dot(dot_path)
    print(f"[V1 adapter] wrote {dot_path}")

    ref = {
        "T_snap_K": T_snap,
        "P_snap_Pa": P_snap,
        "n_species": n_species,
        "n_reactions": n_reactions,
        "cantera_runtime_s": cantera_runtime_s,
        "dt_forward_euler_s": dt,
        "BSON_path": bson_path,
    }
    ref_path = os.path.join(here, "V1_cantera_reference.json")
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=2)
    print(f"[V1 adapter] wrote {ref_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

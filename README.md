# rat — Reaction Analysis Tool for plasma-assisted combustion

`rat` is an installable command-line tool that performs element-flux
pathway analysis on the binary (BSON) output of a coupled
ZDPlasKin / Cantera zero-dimensional plasma-assisted-combustion
simulation. It integrates per-reaction element fluxes over a chosen
time window, ranks the production and consumption channels of every
species, renders a Graphviz pathway diagram, and ships a per-species
mass-balance verification report with every run.

It was developed with the MIT Aerospace Plasma Group as the software
component of the Final Year Project *Pathway-Flux Analysis for
Plasma-Assisted Combustion* (Imperial College London, 2026).

## Install

```
pip install .
```

This installs the `rat` command and the `rat` / `pipeline` packages.
Dependencies (NumPy, Cantera ≥ 3.0, Matplotlib, PyMongo, tqdm) are
resolved by pip. Graphviz's `dot` executable must be on the `PATH`
for diagram rendering.

## Quick start

```
rat start                 # interactive tour of the subcommands
rat pathway --help        # the primary entry point
```

A typical pathway run:

```
rat pathway --bson run.bson --mechanism mech.yaml \
            --element N --window all --output-dir out
```

Key options: `--window {all,discharge,afterglow,pulse-N,discharge-N,
afterglow-N}`; `--net-edges` collapses opposing species-pair edges
into a single signed net edge (Cantera's NetFlowType view);
`--flux-threshold` sets the edge-drawing cutoff.

## Reproducible example (no host data needed)

The validation case **V1** is self-contained: it reproduces
Cantera's published `reaction_path.py` example and compares `rat`'s
diagram against it. From a fresh clone:

```
cd examples/v1_cantera_replication
python make_V1_cantera_snapshot.py          # writes a 2-step BSON + Cantera's reference
rat pathway --bson V1_cantera_snapshot.bson --mechanism gri30.yaml \
            --element N --window all --net-edges \
            --flux-threshold 2.5e-6 --top-edges 40 --prf 1.0 \
            --output-dir out
```

`rat`'s net-edge diagram in `out/` reproduces Cantera's reference
diagram edge-for-edge.

## Data

The large simulation BSONs behind the plasma validation cases
(V2–V6) and the worked examples are produced by the host group's
coupled solver and are **not** distributed here. The V1 example
above needs only Cantera's bundled GRI-Mech 3.0.

## License

MIT — see [LICENSE](LICENSE).

"""`rat flux` -- compute fluxes for a window, without drawing a diagram.

This is the plain flux-calculation command: it takes a BSON + mechanism
+ window + tracked element, runs the full pipeline to integrate rates
of progress across the window, and writes three files into the output
directory:

  fluxes.txt                # every species-to-species atom flux
  pfa_breakdown_complete.txt  # Zhong-style PFA: per-species production /
                              # consumption percentages
  verification.md           # predicted vs actual delta_n for every species,
                              # so the user can see the flux math is mass-
                              # consistent with the BSON

It does NOT render a Graphviz diagram -- that's what `rat pathway` adds
on top. Use `rat flux` when you want the raw chemistry-analysis output
without the diagram, e.g. for writing custom plots or feeding the
fluxes.txt into `rat pathway-diagram` or `rat pathway-compare` later.
"""
from __future__ import annotations

import argparse
from typing import List


def run(args) -> int:
    # Delegate to rat pathway's implementation but pass _skip_render=True
    # so the pipeline suppresses the diagram side of the output (DOT, PNG,
    # species-vs-time PNGs, auto-open). We keep the flux calculation,
    # fluxes.txt, PFA breakdown, and (via our hook in cmd_pathway) the
    # verification report.
    import rat.cmd_pathway as cmd_pathway

    # rat pathway's arg namespace expects a few flags that rat flux doesn't
    # surface to the user; synthesise them here with sensible defaults.
    args._skip_render = True
    args.region = None
    args.pulse_id = None
    args.reactions_per_edge = 3
    args.labels = "flux-only"
    args.auto_prf = False
    args.fix_overlap = "none"

    rc = cmd_pathway.run(args)

    # Tidy: the merge_dot kernel always writes a .dot alongside fluxes.txt
    # (it's the data structure it uses to emit both). In rat flux we
    # don't want the user to see it -- the diagram is pathway's job. So
    # drop the stray .dot here.
    import glob as _glob
    import os as _os
    for dot in _glob.glob(_os.path.join(args.output_dir, "*.dot")):
        try:
            _os.remove(dot)
        except OSError:
            pass
    return rc

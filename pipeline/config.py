"""
Configuration for the simulation flux analysis pipeline.

The variables in this module are the DEFAULTS used when the pipeline is
invoked directly via `python pipeline/run.py`. When you run the pipeline
through the `rat` CLI (the recommended entry point), the CLI parses its
own flags and overrides these values on the fly (see rat/cmd_pathway.py).

Every default here is either a physical constant, or a DEFAULT for the
Zhong 2023 NH3/O2/N2 case that served as the initial benchmark. For a
new chemistry (methane/air combustion, hydrogen, etc.):
  * Pass the appropriate `--element`, `--bson`, `--mechanism`, `--prf`
    to the rat CLI (recommended), OR
  * Edit the three lines marked `# ZHONG DEFAULT` below to match.
"""
import os
import sys

# Physical constants (NEVER change)
k_B = 1.380649e-23  # Boltzmann constant [J/K]

# Reactor physical conditions (ZHONG DEFAULTS; CLI overrides)
PRF = 30e3          # Pulse repetition frequency [Hz]  (ZHONG DEFAULT)
P = 4000            # Pressure [Pa] = 30 Torr           (ZHONG DEFAULT)

# Analysis options (mechanism-independent; these are the pipeline's knobs)
details = True        # Show per-reaction breakdown in DOT edges
flow_type = "NetFlow"  # "NetFlow" or "OneWayFlow"
flux_threshold = 0.00001    # Flux cutoff (kmol/m^3/s) - DOT edges below hidden
net_edges = False    # If True, collapse opposing species-pair edges into one
                     # signed net edge in the DIAGRAM only (Cantera NetFlowType
                     # view); fluxes.txt is unaffected. Used by V1.
pfa_threshold = 0.0         # PFA accumulation cutoff - keep all non-zero edges
pct_of_destination_labels = True  # Edge label %: if True, shown as "% of
                                  # destination species' total production"
                                  # (Kojima / Lehmann / Zhong convention). If
                                  # False, % is computed within the edge only
                                  # (each edge normalises to 100% on its own).
prod_pct_cutoff = 1.0       # Min % to show on DOT edge labels
track = "N"              # Element to track              (ZHONG DEFAULT)
                         # "N" for NOx/ammonia work,
                         # "C" for hydrocarbon combustion,
                         # "H" for water/hydrogen chemistry.
region = "both"         # "pulse" | "interpulse" | "both"
EN_threshold = 5.0      # Td; E/N above this = pulse active
interactive = "--batch" not in sys.argv  # If False, skip unclassified without prompting
render_dot = True       # Render DOT to PNG and auto-open
fix_overlap = "none"    # "none" (default, current behavior), "drop" (Option 2:
                         # drop plasma reactions that duplicate a Cantera
                         # reaction after aliasing), or "split" (Option 1:
                         # run plasma only during discharge, combustion only
                         # during afterglow).

# CLI overrides: --input <bson> and --output-dir <dir>
for i, arg in enumerate(sys.argv):
    if arg == "--input" and i + 1 < len(sys.argv):
        _cli_input = sys.argv[i + 1]
    elif arg == "--output-dir" and i + 1 < len(sys.argv):
        _cli_output_dir = sys.argv[i + 1]

# Paths (relative to project root = parent of pipeline/)
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
_data_dir = os.path.join(_project_root, "data")
_output_dir = os.path.join(_project_root, "outputs", "pfa")

# ZHONG DEFAULTS for the benchmark case; CLI always overrides these.
# For a different simulation, either pass --bson + --mechanism to the rat
# CLI, or edit these two lines.
CombMechanism = os.path.join(_data_dir, "Zhong2023-nh3-corr.yaml")
input_data = os.path.join(_data_dir, "result_a02_b17_c04.bson")

# Override input from CLI
if "_cli_input" in dir():
    input_data = _cli_input if os.path.isabs(_cli_input) else os.path.join(_project_root, _cli_input)

# Output directory (default: outputs/pfa/, override with --output-dir)
output_dir = _output_dir
if "_cli_output_dir" in dir():
    output_dir = _cli_output_dir if os.path.isabs(_cli_output_dir) else os.path.join(_project_root, _cli_output_dir)

grouped_species_path = os.path.join(_data_dir, "grouped_species.txt")
reaction_overrides_path = os.path.join(_data_dir, "reaction_overrides.txt")

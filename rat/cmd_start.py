"""`rat start` - interactive menu that walks a new user through every
plot the tool can produce.

UI flow:
  1. Banner + auto-detected file inventory (BSON, mechanism, sweep CSVs).
  2. Numbered graph menu.
  3. User picks a graph -> we show a SETTINGS LIST for that graph, one
     parameter per line, each with a number. Required-but-missing
     settings are highlighted red. Defaults are pre-filled.
  4. User types a number to edit that setting (prompted for the new
     value; bools toggle on selection). Settings list is reprinted with
     the change. They keep editing until happy.
  5. User types "r" to run. If requirements are still missing we print
     "REQUIREMENTS <list> MISSING" and stay in the settings loop.
  6. After a successful run, output path is printed and they're asked
     whether to generate another. "q" at any prompt exits.

No Zhong-specific defaults or language: pressures, elements, species
and file paths are prompts, auto-detected, or have mechanism-agnostic
defaults.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# ---------- styling ----------
USE_COLOR = False if os.environ.get("NO_COLOR") else sys.stdout.isatty()


class _C:
    def __init__(self, enabled: bool):
        if enabled:
            self.bold = "\033[1m"
            self.dim = "\033[2m"
            self.cyan = "\033[36m"
            self.green = "\033[32m"
            self.yellow = "\033[33m"
            self.red = "\033[31m"
            self.reset = "\033[0m"
        else:
            self.bold = self.dim = self.cyan = self.green = self.yellow = \
                self.red = self.reset = ""


C = _C(USE_COLOR)


# ---------- auto-detection ----------
def _pressure_from_toml(bson_path: str) -> Optional[float]:
    """Read the reactor pressure (in Pa) from the input TOML sitting next to
    the BSON. Looks for ``P0`` (reconstructed-TOML convention) or
    ``pressure_pa`` / ``P_pa``. Returns None on any failure so the caller
    can fall back to prompting the user.

    NOTE: the BSON's P_avg_inst column is **power deposition [W/m^3]**, not
    pressure, so the static pressure has to come from elsewhere. The input
    TOML is the canonical source."""
    try:
        try:
            import tomllib  # stdlib 3.11+
        except ImportError:
            import tomli as tomllib  # type: ignore
    except Exception:
        return None
    stem = os.path.splitext(os.path.basename(bson_path))[0]
    if stem.startswith("result_"):
        stem = stem[len("result_"):]
    candidates = [
        os.path.join(os.path.dirname(bson_path), f"input_{stem}.toml"),
        os.path.join("data", f"input_{stem}.toml"),
        os.path.join("configs", f"input_{stem}.toml"),
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
        except Exception:
            continue
        for key in ("P0", "pressure_pa", "P_pa", "pressure"):
            if key in data:
                try:
                    return float(data[key])
                except (TypeError, ValueError):
                    pass
    return None


def _discover_inputs() -> Dict[str, Optional[object]]:
    """Scan the project for simulation files. Returns a dict of best-guess
    paths (relative to cwd, which __main__ has set to the project root),
    plus any derived values we can extract cheaply (like nominal pressure
    from the BSON's P_avg_inst column). Callers handle None values
    (missing files)."""
    out: Dict[str, Optional[object]] = {"bson": None, "mechanism": None,
                                        "sweep_dir": None, "state_csv": None,
                                        "pressure_pa": None}
    bsons = sorted(glob.glob("data/result_*.bson")) or sorted(glob.glob("data/*.bson"))
    if bsons:
        out["bson"] = bsons[0]
        # Pressure comes from the input TOML (not the BSON; the BSON's
        # P_avg_inst column is power density, not pressure).
        p = _pressure_from_toml(bsons[0])
        if p is not None:
            out["pressure_pa"] = p
    mechs = sorted(glob.glob("data/*.yaml"))
    if mechs:
        out["mechanism"] = mechs[0]
    sweep_dirs = [d for d in ("sweep/state_csv", "sweep")
                  if os.path.isdir(d) and glob.glob(os.path.join(d, "state_*.csv"))]
    if sweep_dirs:
        out["sweep_dir"] = sweep_dirs[0]
        csvs = sorted(glob.glob(os.path.join(out["sweep_dir"], "state_*.csv")))
        if csvs:
            out["state_csv"] = csvs[0]
    return out


# ---------- settings ----------
SettingKind = str  # 'path' | 'choice' | 'bool' | 'int' | 'float' | 'string'


@dataclass
class Setting:
    key: str                  # internal id used by build_command()
    label: str                # human label shown in the settings list
    kind: SettingKind
    required: bool = False
    value: Any = None         # current value (None = unset)
    default: Any = None       # displayed as default when unset
    choices: Optional[List[str]] = None  # for kind='choice'
    help: str = ""            # one-line help shown on edit

    def display_value(self) -> str:
        """How this setting's current value appears in the list."""
        eff = self.effective_value()
        if eff is None:
            if self.required:
                return f"{C.red}(required - not set){C.reset}"
            return f"{C.dim}(not set){C.reset}"
        # For required paths, check that the file actually exists. A default
        # that points to a file that hasn't been generated yet (e.g. #7's
        # prereq fluxes.txt) should flag as "file missing" so the user
        # knows they need to either run the prereq graph or point this at
        # an existing file.
        if self.required and self.kind == "path" and not os.path.exists(str(eff)):
            return (f"{self._fmt(eff)}  "
                    f"{C.red}(file not found){C.reset}")
        return self._fmt(eff)

    def effective_value(self):
        """The value to pass into build_command(): user value or default."""
        return self.value if self.value is not None else self.default

    def is_satisfied(self) -> bool:
        """For required settings, True if a value is set AND (for path
        settings) the file exists. For non-path settings, just checks
        that a value is set."""
        if not self.required:
            return True
        eff = self.effective_value()
        if eff is None:
            return False
        if self.kind == "path":
            return os.path.exists(str(eff))
        return True

    def _fmt(self, v):
        if self.kind == "bool":
            return "yes" if v else "no"
        if self.kind == "path":
            return str(v).replace("\\", "/")
        return str(v)


@dataclass
class GraphSpec:
    key: str
    number: int
    title: str
    description: str
    settings: List[Setting]
    # Returns a LIST of command argvs to run in order. Most graphs return a
    # single command; composites like pathway-compare return multiple so
    # prerequisites can be generated transparently without exposing
    # implementation details (e.g. the fluxes.txt files) in the settings UI.
    build_commands: Callable[[Dict[str, Any]], List[List[str]]]
    output_dir_key: str = "output_dir"


# ---------- graph catalogue ----------
def _graphs(inputs: Dict[str, Optional[object]]) -> List[GraphSpec]:
    bson = inputs.get("bson")
    mech = inputs.get("mechanism")
    sdir = inputs.get("sweep_dir")
    scsv = inputs.get("state_csv")
    # Pressure: if we detected a BSON, use its mean P_avg_inst as default.
    # If not, leave default=None so the user is required to enter it.
    p_default = inputs.get("pressure_pa")

    # -- Graph 1: rop -----------------------------------------------------
    g1_settings = [
        Setting("state_csv", "State CSV", "path", required=True, default=scsv,
                help=("A snapshot of the reactor state at one phi and one "
                      "time point: temperature, pressure and every "
                      "species' mole fraction. rat uses this to evaluate "
                      "every reaction's rate of progress and rank them.")),
        Setting("mechanism", "Mechanism YAML", "path", required=True,
                default=mech,
                help=("Cantera-format reaction mechanism file. Defines "
                      "every reaction (and its rate law) that could "
                      "produce or consume the target species.")),
        Setting("species", "Target species", "string", required=True,
                default="NO",
                help=("The species whose chemistry you want to rank. "
                      "Every reaction in the mechanism that touches it "
                      "gets scored by how many molecules it makes or "
                      "destroys per second at the given state.")),
        Setting("time_point", "Time point", "choice", required=True,
                default="pulse_window_end",
                choices=["t0", "pulse_window_end", "sim_end"],
                help=("Which row of the state CSV to use. 't0' is the "
                      "initial state; 'pulse_window_end' is right after "
                      "the plasma pulse has finished (best for seeing "
                      "plasma-driven chemistry); 'sim_end' is after the "
                      "full afterglow has relaxed (best for stable-"
                      "product chemistry).")),
        Setting("pressure", "Pressure [Pa]", "float", required=True,
                default=p_default,
                help=("Reactor pressure used to set the Cantera "
                      "thermodynamic state. Auto-filled from the "
                      "simulation's input TOML when one is found; "
                      "override if your state CSV came from a reactor "
                      "at different pressure.")),
        Setting("top_n", "Top-N reactions per side", "int", default=10,
                help=("How many of the fastest reactions to show as "
                      "their own bar on each side of the chart "
                      "(producers on top, consumers on bottom). "
                      "Smaller = cleaner chart; larger = captures "
                      "more of the tail.")),
        Setting("output_dir", "Output directory", "path",
                default="outputs/rop_NO",
                help=("Where the bar-chart PNG/PDF and the full ranked-"
                      "reactions CSV land.")),
    ]
    def _g1_cmd(s):
        od = s["output_dir"]
        return [["python", "-m", "rat", "rop",
                 "--state-csv", s["state_csv"],
                 "--mechanism", s["mechanism"],
                 "--species", s["species"],
                 "--time-point", s["time_point"],
                 "--pressure", str(s["pressure"]),
                 "--top-n", str(s["top_n"]),
                 "--output-dir", od]]

    # -- Common settings builder for graphs 2 and 3 ----------------------
    def _sweep_settings(default_output: str, default_mode: str):
        return [
            Setting("sweep_dir", "Sweep directory", "path", required=True,
                    default=sdir,
                    help=("Folder holding the reactor states at each "
                          "equivalence ratio. Each CSV in here records the "
                          "temperature and species mole fractions of the "
                          "reactor at one phi value, at the end of its "
                          "simulation. rat reads every state_*.csv in "
                          "this folder and plots how the chemistry "
                          "evolves across the sweep.")),
            Setting("mechanism", "Mechanism YAML", "path", required=True,
                    default=mech,
                    help=("Cantera-format reaction mechanism. rat uses the "
                          "rate laws and stoichiometry from this file to "
                          "compute each reaction's rate of progress at "
                          "every phi.")),
            Setting("species", "Target species", "string", required=True,
                    default="NO",
                    help=("The species whose chemistry you want to "
                          "dissect. Every reaction producing or consuming "
                          "it becomes a band on the chart.")),
            Setting("pressure", "Pressure [Pa]", "float", required=True,
                    default=p_default,
                    help=("The pressure Cantera uses to set the reactor "
                          "state when evaluating rates at each phi. Read "
                          "automatically from the simulation's input "
                          "TOML when available; set manually for CSVs "
                          "that came from a different reactor.")),
            Setting("mode", "Vertical scaling mode", "choice",
                    default=default_mode,
                    choices=["relative", "scaled", "absolute"],
                    help=("How to draw the bar heights at each phi. "
                          "'relative': every phi has bars summing to +/-1 "
                          "(pure composition view). 'scaled': busiest "
                          "phi reaches +/-1, others shrink proportionally "
                          "(shows where chemistry is fast vs quiet). "
                          "'absolute': bars carry raw flux in kmol/m^3/s "
                          "(magnitudes in physical units).")),
            Setting("others_band_threshold",
                    "'Others'-band threshold [fraction]", "float",
                    default=0.01,
                    help=("A reaction whose share of production (or "
                          "consumption) is never above this fraction at "
                          "any phi gets rolled into a catch-all 'Others' "
                          "band instead of cluttering the legend. 0.01 "
                          "means '< 1%%'.")),
            Setting("output_dir", "Output directory", "path",
                    default=default_output,
                    help=("Where the chart's PNG/PDF/CSV files land.")),
        ]

    def _sweep_cmd(s):
        cmd = ["python", "-m", "rat", "rop-sweep",
               "--sweep-dir", s["sweep_dir"],
               "--mechanism", s["mechanism"],
               "--species", s["species"],
               "--pressure", str(s["pressure"]),
               "--minor-cutoff", str(s["others_band_threshold"]),
               "--mode", s["mode"],
               "--output-dir", s["output_dir"]]
        return [cmd]

    # -- Graphs 4/5/6: pathway -------------------------------------------
    def _pathway_settings(default_window: str, default_top_edges: int,
                          default_output: str):
        return [
            Setting("bson", "BSON file", "path", required=True, default=bson,
                    help=("The simulation output to analyse. Each BSON is "
                          "one complete reactor run with species densities "
                          "and reaction rate coefficients saved at every "
                          "timestep.")),
            Setting("mechanism", "Mechanism YAML", "path", required=True,
                    default=mech,
                    help=("Cantera-format reaction mechanism. rat uses it "
                          "to enumerate every combustion reaction that "
                          "touches the tracked element.")),
            Setting("element", "Element to track", "string", required=True,
                    help=("The chemical element whose atoms rat follows "
                          "as they hop between species via reactions. "
                          "Common choices: 'N' for ammonia / NOx "
                          "chemistry, 'C' for hydrocarbons, 'H' for "
                          "water or hydrogen.")),
            Setting("window", "Window", "choice", default=default_window,
                    choices=["all", "discharge", "afterglow",
                             "pulse-N", "discharge-N", "afterglow-N"],
                    help=("Which part of the simulation to integrate over. "
                          "'all' = whole run; 'discharge' = all plasma-"
                          "pulse phases combined; 'afterglow' = all "
                          "interpulse phases combined; 'pulse-N' or "
                          "'discharge-N' / 'afterglow-N' = just pulse #N "
                          "(use rat info to see pulse IDs).")),
            Setting("top_edges", "Top-N edges", "int",
                    default=default_top_edges,
                    help=("Only the N biggest flux edges (species-to-"
                          "species transitions) are drawn. Small N keeps "
                          "the diagram readable; larger N shows minor "
                          "channels too.")),
            Setting("output_dir", "Output directory", "path",
                    default=default_output,
                    help="Where the DOT/PNG/PDF/flux files land."),
        ]

    def _pathway_cmd(s):
        return [["python", "-m", "rat", "pathway",
                 "--bson", s["bson"],
                 "--mechanism", s["mechanism"],
                 "--element", s["element"],
                 "--window", s["window"],
                 "--top-edges", str(s["top_edges"]),
                 "--output-dir", s["output_dir"]]]

    # -- Graph 7: three-way pathway overlay ------------------------------
    # This is a COMPOSITE graph. To produce the overlay diagram we need
    # three separate pathway runs (one per window). Rather than asking
    # the user to point at three fluxes.txt files (confusing), we ask
    # them for the same inputs as graphs 4/5/6 -- BSON, mechanism,
    # element -- and run all four commands in sequence. Intermediate
    # fluxes.txt files land in three sub-directories of the chosen
    # output dir and are reused for the final compare step.
    g7_settings = [
        Setting("bson", "BSON file", "path", required=True, default=bson,
                help=("The simulation output to analyse. One BSON holds "
                      "every timestep of one reactor run.")),
        Setting("mechanism", "Mechanism YAML", "path", required=True,
                default=mech,
                help=("Cantera-format reaction mechanism. Used to "
                      "enumerate combustion reactions that touch the "
                      "tracked element.")),
        Setting("element", "Element to track", "string", required=True,
                help=("Chemical element whose atoms rat follows through "
                      "the reaction network. 'N' for NOx / ammonia, 'C' "
                      "for hydrocarbons, 'H' for water / hydrogen.")),
        Setting("top_edges", "Top-N edges per window", "int", default=12,
                help=("Only the N biggest flux edges in each window are "
                      "drawn. The merged diagram is the UNION of the "
                      "top-N from all three windows, so you end up with "
                      "at most 3*N edges visible.")),
        Setting("integrate", "Label edges with integrated atoms", "bool",
                default=False,
                help=("yes: each edge's label is total atoms (in kmol/"
                      "m^3) that crossed it during the window. no: "
                      "each edge's label is a unit-less ratio in [0,1] "
                      "relative to that run's busiest edge. Use yes for "
                      "cross-run magnitude comparisons, no for "
                      "structural 'which edges matter' views.")),
        Setting("plot_conc_time", "Also plot concentration vs time", "bool",
                default=True,
                help=("Produces a companion figure with a log-y density-"
                      "vs-time plot for every species appearing in the "
                      "merged diagram. Useful for seeing how each "
                      "species builds up and decays pulse-by-pulse.")),
        Setting("output_dir", "Output directory", "path",
                default="outputs/pathway_compare",
                help=("Where the overlay diagram and companion plots "
                      "land. Intermediate per-window pathway results "
                      "go into '_all/', '_discharge/', '_afterglow/' "
                      "sub-folders inside this directory.")),
    ]
    def _g7_cmds(s):
        od = s["output_dir"]
        # Intermediate pathway runs go in sub-dirs so users can inspect
        # them, and so rerunning this graph with different top-N or the
        # integrate toggle doesn't re-run the expensive pathway kernels.
        all_dir = os.path.join(od, "_all")
        disc_dir = os.path.join(od, "_discharge")
        aftr_dir = os.path.join(od, "_afterglow")

        def _pathway(window, outdir, top_edges):
            return ["python", "-m", "rat", "pathway",
                    "--bson", s["bson"],
                    "--mechanism", s["mechanism"],
                    "--element", s["element"],
                    "--window", window,
                    "--top-edges", str(top_edges),
                    "--output-dir", outdir]

        compare = ["python", "-m", "rat", "pathway-compare",
                   "--run", f"all:{all_dir}/fluxes.txt",
                   "--run", f"discharge:{disc_dir}/fluxes.txt",
                   "--run", f"afterglow:{aftr_dir}/fluxes.txt",
                   "--top-n", str(s["top_edges"]),
                   "--output-dir", od]
        if s["integrate"]:
            compare.append("--integrate")
        if s["plot_conc_time"]:
            compare.append("--plot-conc-time")

        # Only rebuild a window's fluxes.txt if it doesn't already exist:
        # keeps repeat runs fast when the user is just re-rendering the
        # overlay with a different top-N.
        cmds = []
        if not os.path.exists(os.path.join(all_dir, "fluxes.txt")):
            cmds.append(_pathway("all", all_dir, 15))
        if not os.path.exists(os.path.join(disc_dir, "fluxes.txt")):
            cmds.append(_pathway("discharge", disc_dir, 12))
        if not os.path.exists(os.path.join(aftr_dir, "fluxes.txt")):
            cmds.append(_pathway("afterglow", aftr_dir, 12))
        cmds.append(compare)
        return cmds

    return [
        GraphSpec("rop_single", 1,
                  "Ranked ROP for one species at one operating point",
                  "Horizontal bar chart showing the fastest reactions "
                  "producing the target species (top bars) and consuming "
                  "it (bottom bars) at one snapshot of the reactor state. "
                  "The snapshot comes from a state CSV at a single phi "
                  "and a single time point. Use this to identify which "
                  "chemistry dominates the species' dynamics under one "
                  "operating condition.",
                  g1_settings, _g1_cmd),
        GraphSpec("rop_sweep_rel", 2,
                  "Stacked ROP vs equivalence ratio",
                  "Stacked-area chart across an equivalence-ratio sweep. "
                  "Every reaction producing the target species appears "
                  "as a coloured band above the axis, every reaction "
                  "consuming it as a band below. As phi varies from "
                  "fuel-lean to fuel-rich you can watch the reaction "
                  "composition shift in real time. Vertical scaling is "
                  "controllable (see the Mode setting): composition "
                  "only, scaled to peak activity, or raw absolute fluxes.",
                  _sweep_settings("outputs/sweep_NO", "relative"),
                  _sweep_cmd),
        GraphSpec("rop_sweep_abs", 3,
                  "Stacked ROP vs equivalence ratio (absolute fluxes)",
                  "Stacked-area chart across an equivalence-ratio sweep "
                  "with bar heights in physical units (kmol/m^3/s). The "
                  "overall height at each phi shows how fast the species "
                  "is actually being made (and destroyed), while the band "
                  "composition shows which reactions are responsible. The "
                  "chart also overlays total production, total consumption, "
                  "and net d[X]/dt lines for a clean magnitude view. "
                  "Switch Mode to 'relative' or 'scaled' for a composition-"
                  "only / peak-scaled view.",
                  _sweep_settings("outputs/sweep_NO_absolute", "absolute"),
                  _sweep_cmd),
        GraphSpec("pathway_all", 4,
                  "Pathway flux diagram: entire simulation",
                  "Graphviz network diagram in which every node is a "
                  "species and every edge is a species-to-species atom "
                  "flux integrated over the entire reactor run. Edge "
                  "thickness scales with the number of atoms of the "
                  "tracked element that crossed that edge. Shows the "
                  "long-term reaction network of the whole simulation "
                  "condensed into one figure.",
                  _pathway_settings("all", 15, "outputs/pathway_all"),
                  _pathway_cmd),
        GraphSpec("pathway_discharge", 5,
                  "Pathway diagram: discharge phase only",
                  "Same style of network diagram, restricted to the "
                  "plasma-on timesteps of the simulation (where electron-"
                  "impact reactions are firing). Atom flux integrals "
                  "come from ZDPlaskin rates only. Use this to see which "
                  "plasma reactions generate the radicals that drive "
                  "downstream chemistry.",
                  _pathway_settings("discharge", 12, "outputs/pathway_discharge"),
                  _pathway_cmd),
        GraphSpec("pathway_afterglow", 6,
                  "Pathway diagram: afterglow phase only",
                  "Network diagram of atom flux restricted to the plasma-"
                  "off timesteps (interpulse periods). Only Cantera "
                  "combustion chemistry contributes here. Use this to "
                  "see how plasma-generated radicals cascade into stable "
                  "products when the discharge is off.",
                  _pathway_settings("afterglow", 12, "outputs/pathway_afterglow"),
                  _pathway_cmd),
        GraphSpec("pathway_compare", 7,
                  "Three-way pathway overlay (all / discharge / afterglow)",
                  "A single merged network diagram showing the atom flux "
                  "on each edge during three different phases: entire "
                  "simulation (blue), discharge only (red), afterglow "
                  "only (green). Each edge carries three colour-coded "
                  "labels so you can instantly compare how the reaction "
                  "network differs between plasma-on and plasma-off. "
                  "Optionally also outputs a log-y density-vs-time chart "
                  "for every species that appears in the diagram.",
                  g7_settings, _g7_cmds),
    ]


# ---------- UI helpers ----------
def _banner():
    print()
    print(f"{C.bold}{C.cyan}" + "=" * 64 + f"{C.reset}")
    print(f"{C.bold}  rat  -  Reaction Analysis Tool{C.reset}")
    print(f"{C.cyan}" + "=" * 64 + f"{C.reset}")


def _intro(inputs: Dict[str, Optional[str]]):
    _banner()
    print(textwrap.dedent(f"""
        {C.bold}What this tool does{C.reset}
          Post-processes the output of a zero-dimensional ZDPlaskin +
          Cantera simulation. Produces ranked rate-of-production charts,
          equivalence-ratio sweeps, and pathway-flux diagrams for any
          element in any mechanism.

        {C.bold}Simulation files detected in this project{C.reset}
        """).rstrip())
    def _row(label, val):
        if val:
            print(f"  {C.green}found{C.reset}   {label:<14}  {C.dim}{str(val).replace(chr(92),'/')}{C.reset}")
        else:
            print(f"  {C.yellow}missing{C.reset} {label:<14}  {C.dim}(no matching file){C.reset}")
    _row("BSON",       inputs["bson"])
    _row("mechanism",  inputs["mechanism"])
    _row("sweep dir",  inputs["sweep_dir"])
    _row("state CSV",  inputs["state_csv"])
    if inputs.get("pressure_pa") is not None:
        p = inputs["pressure_pa"]
        print(f"  {C.green}found{C.reset}   {'pressure':<14}  "
              f"{C.dim}{p:.0f} Pa  (from input TOML){C.reset}")
    print(textwrap.dedent(f"""
        {C.bold}How this menu works{C.reset}
          Two top-level branches: {C.bold}p{C.reset} for pathway analysis
          (flux-based network diagrams), and {C.bold}r{C.reset} for ROP
          charts (bar/stacked area). The pathway branch asks you to
          compute or load a fluxes.txt once, then offers every pathway
          graph that uses it. The ROP branch goes straight to the charts
          (no flux file needed).

          At every graph prompt, type a setting number to edit it, {C.bold}r{C.reset}
          to run, {C.bold}h{C.reset} for detailed help, {C.bold}b{C.reset}
          to back up, {C.bold}q{C.reset} to quit.
        """).rstrip())


def _menu(graphs: List[GraphSpec]):
    print()
    print(f"{C.bold}Available graphs{C.reset}")
    print()
    for g in graphs:
        print(f"  {C.bold}{C.cyan}{g.number:>2}.{C.reset} {g.title}")
    print()
    print(f"  {C.bold}{C.cyan} q.{C.reset} Quit")
    print()


def _choose_graph(graphs: List[GraphSpec]) -> Optional[GraphSpec]:
    while True:
        try:
            raw = input(f"{C.bold}Select> {C.reset}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not raw:
            continue
        if raw in ("q", "quit", "exit"):
            return None
        try:
            n = int(raw)
        except ValueError:
            print(f"  {C.yellow}Enter a number or 'q'.{C.reset}")
            continue
        for g in graphs:
            if g.number == n:
                return g
        print(f"  {C.yellow}No graph #{n}.{C.reset}")


def _print_settings(g: GraphSpec):
    print()
    print(f"{C.bold}{C.cyan}-- Graph #{g.number}: {g.title} --{C.reset}")
    for line in textwrap.wrap(g.description, width=64):
        print(f"  {line}")
    print()
    print(f"{C.bold}Settings{C.reset}")
    for i, s in enumerate(g.settings, start=1):
        num = f"{C.bold}{C.cyan}{i:>2}.{C.reset}"
        print(f"  {num} {s.label:<36} {s.display_value()}")
    missing = [f"#{i+1} {s.label}" for i, s in enumerate(g.settings)
               if not s.is_satisfied()]
    if missing:
        print()
        print(f"  {C.red}REQUIREMENTS MISSING:{C.reset} "
              f"{', '.join(missing)} -- fill these before running.")
    print()
    print(f"  Type a number to edit  ·  "
          f"{C.bold}r{C.reset} to run  ·  "
          f"{C.bold}h{C.reset} for detailed help  ·  "
          f"{C.bold}b{C.reset} back to menu  ·  "
          f"{C.bold}q{C.reset} to quit")


def _prompt_value(s: Setting) -> Optional[Any]:
    """Prompt the user for a new value for setting `s` and return the
    parsed value, or None if the user cancels."""
    print()
    print(f"{C.bold}{s.label}{C.reset}")
    if s.help:
        print(f"  {C.dim}{s.help}{C.reset}")
    if s.kind == "bool":
        current = s.effective_value()
        new = not current if current is not None else True
        print(f"  Toggled to: {C.bold}{'yes' if new else 'no'}{C.reset}")
        return new
    if s.kind == "choice":
        print(f"  Options: {', '.join(s.choices)}")
    suggestion = ""
    if s.effective_value() is not None:
        suggestion = f" [{s.effective_value()}]"
    try:
        raw = input(f"New value{suggestion} > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if not raw:
        return s.effective_value()
    # Parse
    if s.kind == "int":
        try:
            return int(raw)
        except ValueError:
            print(f"  {C.yellow}Not a valid integer.{C.reset}")
            return None
    if s.kind == "float":
        try:
            return float(raw)
        except ValueError:
            print(f"  {C.yellow}Not a valid number.{C.reset}")
            return None
    if s.kind == "choice":
        if raw not in s.choices:
            print(f"  {C.yellow}Not a valid choice. "
                  f"Must be one of: {', '.join(s.choices)}{C.reset}")
            return None
    if s.kind == "path":
        # Leave it as-is; we check existence at run time for required.
        return raw
    return raw


def _show_help(g: GraphSpec):
    """Long-form help for every setting in this graph. Physical
    explanations only -- no type/metadata chatter."""
    print()
    print(f"{C.bold}{C.cyan}Help for Graph #{g.number}: {g.title}{C.reset}")
    print()
    for line in textwrap.wrap(g.description, width=68):
        print(f"  {line}")
    print()
    print(f"{C.bold}Settings (detailed){C.reset}")
    for i, s in enumerate(g.settings, start=1):
        req_tag = "" if not s.required else f"  {C.red}[required]{C.reset}"
        print()
        print(f"  {C.bold}{C.cyan}{i}.{C.reset} "
              f"{C.bold}{s.label}{C.reset}{req_tag}")
        if s.help:
            for line in textwrap.wrap(s.help, width=66):
                print(f"     {line}")
        # For choice-type settings, enumerate the options (the only
        # "metadata" worth showing, since the user needs to know what
        # values are legal).
        if s.kind == "choice" and s.choices:
            print(f"     {C.dim}Options: {', '.join(s.choices)}.{C.reset}")
    print()
    input(f"{C.dim}Press Enter to return to the settings list...{C.reset}")


def _edit_loop(g: GraphSpec) -> Optional[List[List[str]]]:
    """Run the settings-edit loop for one graph. Returns a list of argvs
    to run in sequence, or None if the user backed out."""
    while True:
        _print_settings(g)
        try:
            raw = input(f"{C.bold}> {C.reset}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not raw:
            continue
        if raw in ("q", "quit", "exit"):
            return None
        if raw in ("b", "back"):
            return None
        if raw in ("h", "help", "?"):
            _show_help(g)
            continue
        if raw in ("r", "run"):
            missing = [s for s in g.settings if not s.is_satisfied()]
            if missing:
                print()
                print(f"  {C.red}Cannot run: "
                      f"{', '.join(s.label for s in missing)} "
                      f"still required.{C.reset}")
                continue
            # Build the settings dict using effective values
            s_dict = {s.key: s.effective_value() for s in g.settings}
            return g.build_commands(s_dict)
        try:
            n = int(raw)
        except ValueError:
            print(f"  {C.yellow}Enter a setting number, 'r' to run, "
                  f"'b' back, or 'q' quit.{C.reset}")
            continue
        if not 1 <= n <= len(g.settings):
            print(f"  {C.yellow}No setting #{n}.{C.reset}")
            continue
        s = g.settings[n - 1]
        new_val = _prompt_value(s)
        if new_val is not None:
            s.value = new_val


def _show_command(cmd: List[str]):
    def _q(tok):
        if tok.startswith("-"):
            return tok
        if " " in tok or ":" in tok:
            return f'"{tok}"'
        return tok
    tokens = [_q(t) for t in cmd]
    lines: List[str] = []
    current: List[str] = []
    for tok in tokens:
        if tok.startswith("--") and current:
            lines.append(" ".join(current))
            current = [tok]
        else:
            current.append(tok)
    if current:
        lines.append(" ".join(current))
    print()
    print(f"{C.bold}Command:{C.reset}")
    print(f"  {C.dim}{lines[0]}{C.reset}")
    for ln in lines[1:]:
        print(f"  {C.dim}  {ln}{C.reset}")
    print()


def _run_command(cmd: List[str]) -> int:
    print(f"{C.dim}Running...{C.reset}")
    print()
    rc = subprocess.call(cmd)
    print()
    # Find the --output-dir value so we can tell the user where the file is.
    out_dir = None
    try:
        i = cmd.index("--output-dir")
        out_dir = cmd[i + 1]
    except ValueError:
        pass
    if rc == 0:
        if out_dir:
            print(f"{C.green}Done. Output in:{C.reset} "
                  f"{C.bold}{out_dir.replace(chr(92),'/')}/{C.reset}")
        else:
            print(f"{C.green}Done.{C.reset}")
    else:
        print(f"{C.red}Command exited with status {rc}.{C.reset}")
    return rc


def _ask_continue() -> bool:
    print()
    try:
        raw = input(f"{C.bold}Generate another graph? [Y/n] > {C.reset}").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return raw not in ("n", "no", "q", "quit")


def _run_cmds(cmds: List[List[str]]) -> int:
    """Run a list of argvs in order, showing each command before it runs.
    Stops at the first non-zero return code."""
    for i, cmd in enumerate(cmds, start=1):
        if len(cmds) > 1:
            print()
            print(f"{C.dim}Step {i}/{len(cmds)}:{C.reset}")
        _show_command(cmd)
        rc = _run_command(cmd)
        if rc != 0:
            print(f"{C.red}Step {i} failed; stopping.{C.reset}")
            return rc
    return 0


# ---------- flux stage ----------
# Each session keeps track of the directory containing a fluxes.txt so
# graphs in the "pathway" branch can re-use it. session["flux_dirs"] is
# a dict of window -> path (e.g. {"all": "outputs/flux_all",
# "discharge": "outputs/flux_discharge", ...}) so the three-way overlay
# can find all three.
def _flux_settings(inputs: Dict[str, Optional[object]]):
    """Settings list for the flux-calculation stage (wraps `rat flux`)."""
    bson = inputs.get("bson")
    mech = inputs.get("mechanism")
    return [
        Setting("bson", "BSON file", "path", required=True, default=bson,
                help=("The simulation output to analyse. One BSON is one "
                      "full reactor run with species densities and rate "
                      "coefficients saved at every timestep.")),
        Setting("mechanism", "Mechanism YAML", "path", required=True,
                default=mech,
                help=("Cantera-format reaction mechanism. Defines every "
                      "reaction whose rate-of-progress the flux "
                      "calculation integrates over the window.")),
        Setting("element", "Element to track", "string", required=True,
                help=("The chemical element whose atoms the flux "
                      "calculation follows through the reaction network. "
                      "Common: N for NOx/ammonia work, C for "
                      "hydrocarbon combustion, H for hydrogen/water.")),
        Setting("window", "Window", "choice", required=True,
                default="all",
                choices=["all", "discharge", "afterglow",
                         "pulse-N", "discharge-N", "afterglow-N"],
                help=("Which portion of the simulation to integrate "
                      "over. 'all' = whole run; 'discharge' = all "
                      "plasma-pulse phases combined; 'afterglow' = all "
                      "interpulse phases combined; 'pulse-N' / "
                      "'discharge-N' / 'afterglow-N' = just pulse #N.")),
        Setting("top_edges", "Top-N edges in fluxes.txt", "int",
                default=20,
                help=("Upper bound on the number of species-to-species "
                      "edges written into fluxes.txt. Larger = more "
                      "minor channels captured.")),
        Setting("output_dir", "Output directory", "path",
                default="outputs/flux_all",
                help=("Where the flux calculation's outputs (fluxes.txt, "
                      "pfa_breakdown, verification.md) land.")),
    ]


def _flux_cmd(s):
    return [["python", "-m", "rat", "flux",
             "--bson", s["bson"],
             "--mechanism", s["mechanism"],
             "--element", s["element"],
             "--window", s["window"],
             "--top-edges", str(s["top_edges"]),
             "--output-dir", s["output_dir"]]]


def _flux_stage(session: Dict, inputs: Dict[str, Optional[object]]
                ) -> bool:
    """Pathway branch entry point.  Asks the user either to compute new
    fluxes for a window, or to point at an existing flux output directory.
    On success, records the resulting fluxes.txt location under
    session['flux_dirs'][window]. Returns True if something usable is now
    loaded, False if the user backed out."""
    print()
    print(f"{C.bold}{C.cyan}-- Flux stage --{C.reset}")
    print()
    print("Before we draw any pathway diagrams we need a fluxes.txt from "
          "the flux calculation. You can either:")
    print()
    print(f"  {C.bold}{C.cyan}1.{C.reset} Compute fluxes for a window  "
          "(runs the flux calculation now, writes fluxes.txt + "
          "verification.md)")
    print(f"  {C.bold}{C.cyan}2.{C.reset} Load existing fluxes from a "
          "directory  (skip the heavy chemistry step if you already ran it)")
    print()
    print(f"  {C.bold}b{C.reset} back   {C.bold}q{C.reset} quit")
    print()
    try:
        raw = input(f"{C.bold}> {C.reset}").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if raw in ("q", "quit"):
        return False
    if raw in ("b", "back", ""):
        return False

    if raw == "1":
        # Compute: settings form for rat flux
        spec = GraphSpec(
            key="flux_compute", number=0,
            title="Flux calculation",
            description=("Runs the full chemistry analysis for the "
                         "selected window. Writes fluxes.txt (every "
                         "species-to-species atom flux), pfa_breakdown_"
                         "complete.txt (Zhong-style per-species production "
                         "/ consumption percentages), and verification.md "
                         "(predicted vs actual \u0394n for every species, so "
                         "you can see the flux math is mass-consistent "
                         "with the simulation)."),
            settings=_flux_settings(inputs),
            build_commands=_flux_cmd,
        )
        cmds = _edit_loop(spec)
        if cmds is None:
            return False
        rc = _run_cmds(cmds)
        if rc != 0:
            return False
        # Remember where fluxes.txt ended up
        s_dict = {s.key: s.effective_value() for s in spec.settings}
        session.setdefault("flux_dirs", {})[s_dict["window"]] = s_dict["output_dir"]
        print(f"{C.green}Fluxes loaded from {s_dict['output_dir']}.{C.reset}")
        return True

    if raw == "2":
        print()
        print("Enter the path to the directory containing fluxes.txt "
              "(e.g. outputs/flux_all):")
        try:
            path = input(f"{C.bold}Path > {C.reset}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if not path:
            return False
        fpath = os.path.join(path, "fluxes.txt")
        if not os.path.exists(fpath):
            print(f"{C.red}No fluxes.txt in {path!r}.{C.reset}")
            return False
        # Determine which window this represents. Prefer the directory
        # basename after any "flux_" / "pathway_" prefix.
        name = os.path.basename(os.path.normpath(path))
        for prefix in ("flux_", "pathway_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        session.setdefault("flux_dirs", {})[name or "all"] = path
        print(f"{C.green}Loaded fluxes from {path}. "
              f"(window: {name or 'all'}){C.reset}")
        return True

    print(f"{C.yellow}Pick 1, 2, b, or q.{C.reset}")
    return False


# ---------- graph menus ----------
def _pathway_graph_menu(session: Dict,
                        inputs: Dict[str, Optional[object]]):
    """Graph menu inside the pathway branch. Reuses the existing graph
    dispatcher but restricts it to pathway-family graphs. Gives the user
    a chance to go back to the flux stage (e.g. switch windows)."""
    # Only pathway-family options here.
    while True:
        graphs = _graphs(inputs)
        pw_graphs = [g for g in graphs if g.key in
                     ("pathway_all", "pathway_discharge", "pathway_afterglow",
                      "pathway_compare")]
        print()
        print(f"{C.bold}Pathway graphs{C.reset}  "
              f"{C.dim}(flux-based; uses the fluxes you just loaded){C.reset}")
        print()
        # Re-number locally so the user sees 1..N in this sub-menu.
        for i, g in enumerate(pw_graphs, start=1):
            print(f"  {C.bold}{C.cyan}{i:>2}.{C.reset} {g.title}")
        print()
        print(f"  {C.bold}f.{C.reset} back to flux stage "
              f"(load a different window)")
        print(f"  {C.bold}b.{C.reset} back to main menu   "
              f"{C.bold}q.{C.reset} quit")
        print()
        try:
            raw = input(f"{C.bold}Select> {C.reset}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if raw in ("q", "quit", "exit"):
            raise SystemExit(0)
        if raw in ("b", "back"):
            return
        if raw == "f":
            if _flux_stage(session, inputs):
                continue
            return
        try:
            n = int(raw)
        except ValueError:
            print(f"  {C.yellow}Enter a number, f / b / q.{C.reset}")
            continue
        if not 1 <= n <= len(pw_graphs):
            print(f"  {C.yellow}No graph {n}.{C.reset}")
            continue
        g = pw_graphs[n - 1]
        cmds = _edit_loop(g)
        if cmds is None:
            continue
        _run_cmds(cmds)


def _rop_graph_menu(inputs: Dict[str, Optional[object]]):
    """Graph menu for the ROP branch. No flux dependency; these graphs
    work directly from state CSVs or sweep directories."""
    while True:
        graphs = _graphs(inputs)
        rop_graphs = [g for g in graphs if g.key in
                      ("rop_single", "rop_sweep_rel", "rop_sweep_abs")]
        print()
        print(f"{C.bold}ROP graphs{C.reset}  "
              f"{C.dim}(independent of the flux calculation){C.reset}")
        print()
        for i, g in enumerate(rop_graphs, start=1):
            print(f"  {C.bold}{C.cyan}{i:>2}.{C.reset} {g.title}")
        print()
        print(f"  {C.bold}b.{C.reset} back to main menu   "
              f"{C.bold}q.{C.reset} quit")
        print()
        try:
            raw = input(f"{C.bold}Select> {C.reset}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if raw in ("q", "quit", "exit"):
            raise SystemExit(0)
        if raw in ("b", "back"):
            return
        try:
            n = int(raw)
        except ValueError:
            print(f"  {C.yellow}Enter a number, b, or q.{C.reset}")
            continue
        if not 1 <= n <= len(rop_graphs):
            print(f"  {C.yellow}No graph {n}.{C.reset}")
            continue
        g = rop_graphs[n - 1]
        cmds = _edit_loop(g)
        if cmds is None:
            continue
        _run_cmds(cmds)


# ---------- main loop ----------
def _main_menu() -> str:
    print()
    print(f"{C.bold}Main menu{C.reset}")
    print()
    print(f"  {C.bold}{C.cyan}p.{C.reset} Pathway analysis  "
          f"{C.dim}(compute or load fluxes, then draw diagrams){C.reset}")
    print(f"  {C.bold}{C.cyan}r.{C.reset} Rate-of-production charts  "
          f"{C.dim}(no flux file needed; uses state CSVs){C.reset}")
    print()
    print(f"  {C.bold}q.{C.reset} Quit")
    print()
    while True:
        try:
            raw = input(f"{C.bold}> {C.reset}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return "q"
        if raw in ("p", "pathway"):
            return "p"
        if raw in ("r", "rop"):
            return "r"
        if raw in ("q", "quit", "exit", ""):
            return "q"
        print(f"  {C.yellow}Pick p, r, or q.{C.reset}")


def run(args) -> int:
    inputs = _discover_inputs()
    _intro(inputs)
    session: Dict = {}

    try:
        while True:
            choice = _main_menu()
            if choice == "q":
                break
            if choice == "p":
                # Pathway branch: ensure we have fluxes loaded, then show
                # the pathway graph menu.
                if not session.get("flux_dirs"):
                    ok = _flux_stage(session, inputs)
                    if not ok:
                        continue
                _pathway_graph_menu(session, inputs)
            elif choice == "r":
                _rop_graph_menu(inputs)
    except SystemExit:
        pass

    print()
    print(f"{C.bold}{C.green}Finished.{C.reset}  All outputs live in "
          f"{C.bold}outputs/{C.reset}")
    print()
    return 0

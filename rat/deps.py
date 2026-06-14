"""Dependency checker for the rat CLI.

Philosophy: check everything once, print a single clear table of what works
and what doesn't with exact install instructions for each platform. Never
crash the CLI because of a missing optional dep; just disable the recipes
that need it.

Rules applied:
  - Python >= 3.9   (required)
  - numpy, scipy    (required - basic numerics)
  - cantera >= 2.6  (required for combustion ROP; without it most recipes stop)
  - matplotlib      (required for plots; without it only text-mode recipes run)
  - bson (pymongo or standalone)  (required for BSON inputs)
  - graphviz 'dot' binary on PATH  (optional; needed only for pathway diagrams)
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys
from dataclasses import dataclass, field
from typing import Callable, List, Optional


@dataclass
class Dep:
    name: str
    required: bool
    version: Optional[str] = None
    ok: bool = False
    reason: str = ""
    install_hint: str = ""


def _check_python() -> Dep:
    d = Dep("python", required=True)
    d.version = platform.python_version()
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 9):
        d.ok = True
    else:
        d.reason = f"Python 3.9+ required, found {d.version}"
        d.install_hint = "Install Python 3.10 or later from https://www.python.org/"
    return d


def _check_module(modname: str, required: bool, min_version: Optional[str] = None,
                  install_hint: str = "") -> Dep:
    d = Dep(modname, required=required, install_hint=install_hint)
    try:
        mod = importlib.import_module(modname)
        v = getattr(mod, "__version__", None) or getattr(mod, "version", None)
        if callable(v):
            v = v()
        d.version = str(v) if v is not None else "?"
        d.ok = True
        if min_version is not None and v is not None:
            try:
                # crude tuple compare on dotted numeric prefixes
                cur = tuple(int(p) for p in str(v).split(".")[:2] if p.isdigit())
                req = tuple(int(p) for p in min_version.split(".")[:2])
                if cur < req:
                    d.ok = False
                    d.reason = f"Need >={min_version}, found {v}"
            except Exception:
                pass
    except ImportError as e:
        d.reason = str(e)
    return d


def _check_bson() -> Dep:
    """BSON decoder: either pymongo's bson or the standalone 'bson' package."""
    d = Dep("bson", required=True,
            install_hint="pip install pymongo  (recommended)  OR  pip install bson")
    try:
        import bson  # noqa: F401
        d.ok = True
        d.version = "pymongo/bson"
    except ImportError as e:
        d.reason = str(e)
    return d


def _check_graphviz_binary() -> Dep:
    d = Dep("graphviz-dot", required=False,
            install_hint=_graphviz_install_hint())
    exe = shutil.which("dot")
    if exe:
        d.ok = True
        d.version = exe
    else:
        d.reason = "`dot` binary not found on PATH"
    return d


def _graphviz_install_hint() -> str:
    sysname = platform.system()
    if sysname == "Windows":
        return ("Graphviz installer: https://graphviz.org/download/   "
                "(winget install Graphviz.Graphviz  OR  choco install graphviz)")
    elif sysname == "Darwin":
        return "brew install graphviz"
    else:
        return "sudo apt install graphviz   (or your distro's equivalent)"


def check_all() -> List[Dep]:
    """Run every dependency check and return the list (does not print)."""
    return [
        _check_python(),
        _check_module("numpy", required=True, install_hint="pip install numpy"),
        _check_module("matplotlib", required=True, install_hint="pip install matplotlib"),
        _check_module("cantera", required=True, min_version="2.6",
                      install_hint="conda install -c conda-forge cantera"),
        _check_bson(),
        _check_graphviz_binary(),
    ]


def print_report(deps: List[Dep], *, verbose: bool = False) -> None:
    ok_mark = "[OK]"
    bad_mark = "[MISSING]"
    opt_mark = "[OPTIONAL]"
    name_w = max(len(d.name) for d in deps) + 2
    for d in deps:
        if d.ok:
            tag = ok_mark
        elif d.required:
            tag = bad_mark
        else:
            tag = opt_mark
        ver = f"({d.version})" if d.version else ""
        print(f"  {tag:<11} {d.name:<{name_w}} {ver}")
        if not d.ok:
            print(f"              reason : {d.reason}")
            if d.install_hint:
                print(f"              install: {d.install_hint}")


def required_missing(deps: List[Dep]) -> List[Dep]:
    return [d for d in deps if d.required and not d.ok]


def optional_missing(deps: List[Dep]) -> List[Dep]:
    return [d for d in deps if (not d.required) and (not d.ok)]


def ensure_required(deps: Optional[List[Dep]] = None) -> None:
    """Abort with a clear message if any required dep is missing.

    Use at the top of any subcommand that actually performs work.
    """
    if deps is None:
        deps = check_all()
    missing = required_missing(deps)
    if missing:
        print("\n[rat] ERROR: required dependencies missing. Install and retry:")
        print_report(missing)
        sys.exit(2)


def has_graphviz() -> bool:
    return shutil.which("dot") is not None

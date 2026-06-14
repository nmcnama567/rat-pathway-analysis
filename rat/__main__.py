"""Entry point for ``python -m rat`` and the ``rat`` console script.

Forces UTF-8 stdout/stderr so the rat-emoji in log output never raises
``UnicodeEncodeError`` on Windows consoles that default to cp1252.

Note: earlier versions of this file performed an ``os.chdir`` to a
"project root" auto-detected by walking up the filesystem looking for a
``data/`` directory next to the ``rat/`` package. That worked in the
development checkout but mis-behaved in pip-installed deployments
(``site-packages/`` has no ``data/``, so the fallback chdir'd to
``site-packages/`` itself, breaking every relative path the user typed
on the command line). The chdir has been removed: the CLI now resolves
every input/output path relative to the user's current working
directory, which matches the convention of every other Python CLI tool.
"""
import sys

# Force UTF-8 on stdout/stderr so the rat emoji never causes UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from .cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

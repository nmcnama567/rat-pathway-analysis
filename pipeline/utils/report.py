"""
Pipeline summary report collector.

Accumulates warnings and info messages during a pipeline run,
then writes a summary to file and/or prints to console.

Warnings are deduplicated by template (numbers are stripped) so that a
per-pulse warning that fires 10 times on a 10-pulse run is shown once with
a "(fired 10 times)" annotation instead of cluttering the output.
"""
import re
from collections import defaultdict
from datetime import datetime

# Matches integers (including negatives) and floats (scientific / decimal),
# used to collapse per-pulse numeric variations into a single template.
_NUM_RE = re.compile(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?")


def _template_key(message: str) -> str:
    """Collapse numeric values in a message to '<N>' so warnings that differ
    only by counts dedup correctly. E.g. '352/20685 timesteps skipped' and
    '353/20686 timesteps skipped' both map to '<N>/<N> timesteps skipped'."""
    return _NUM_RE.sub("<N>", message)


class SummaryReport:
    """Collects warnings and info messages across pipeline phases.

    Duplicate warnings (same phase + same message template) are merged so
    the final summary stays readable even when the warning fires inside a
    per-pulse loop.
    """

    def __init__(self):
        # Deduplicated warnings: key=(phase, template), value=dict with:
        #   first_msg - first raw message received (preserved verbatim)
        #   count     - number of times this template fired
        self._warnings_by_template: dict = {}
        # Preserve order of first appearance for stable output.
        self._warning_order: list = []
        self._info = []       # list of (phase, message)  -- not deduped
        self._counters = defaultdict(int)  # e.g. "pressure_fallback" -> count

    def reset(self):
        """Clear all accumulated warnings, info, and counters.

        Call at the start of a new run to ensure state from a previous
        invocation doesn't leak in (e.g. when the rat CLI wraps run.main()
        via module reload in the same Python process).
        """
        self._warnings_by_template.clear()
        self._warning_order.clear()
        self._info.clear()
        self._counters.clear()

    def warn(self, phase: str, message: str):
        """Add a warning. Duplicate templates are collapsed with a count."""
        key = (phase, _template_key(message))
        entry = self._warnings_by_template.get(key)
        if entry is None:
            self._warnings_by_template[key] = {
                "first_msg": message,
                "count": 1,
            }
            self._warning_order.append(key)
        else:
            entry["count"] += 1

    def info(self, phase: str, message: str):
        """Add an informational note (not deduplicated)."""
        self._info.append((phase, message))

    def count(self, key: str, n: int = 1):
        """Increment a named counter (e.g. skipped timesteps)."""
        self._counters[key] += n

    def get_count(self, key: str) -> int:
        return self._counters[key]

    @property
    def has_warnings(self) -> bool:
        return len(self._warnings_by_template) > 0

    def _format_warnings(self) -> list:
        """Return the rendered warning lines (one per unique template)."""
        lines = []
        total_fired = sum(e["count"] for e in self._warnings_by_template.values())
        n_unique = len(self._warnings_by_template)
        if n_unique == total_fired:
            lines.append(f"\n--- Warnings ({n_unique}) ---")
        else:
            lines.append(
                f"\n--- Warnings ({n_unique} unique / "
                f"{total_fired} total occurrences) ---"
            )
        for key in self._warning_order:
            phase, _tmpl = key
            entry = self._warnings_by_template[key]
            if entry["count"] == 1:
                lines.append(f"  [{phase}] {entry['first_msg']}")
            else:
                lines.append(
                    f"  [{phase}] {entry['first_msg']}  "
                    f"(this warning fired {entry['count']} times)"
                )
        return lines

    def format(self) -> str:
        """Format the full report as a string."""
        lines = []
        lines.append("=" * 60)
        lines.append("  \U0001F400 PIPELINE SUMMARY REPORT \U0001F400")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 60)

        if not self._warnings_by_template and not self._info and not self._counters:
            lines.append("\nNo issues detected. Pipeline completed cleanly.")
            lines.append("=" * 60)
            return "\n".join(lines)

        if self._counters:
            lines.append("\n--- Counters ---")
            for key, val in sorted(self._counters.items()):
                lines.append(f"  {key}: {val}")

        if self._warnings_by_template:
            lines.extend(self._format_warnings())

        if self._info:
            lines.append(f"\n--- Info ({len(self._info)}) ---")
            for phase, msg in self._info:
                lines.append(f"  [{phase}] {msg}")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)

    def write(self, path: str):
        """Write the report to a text file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.format())

    def print_summary(self):
        """Print a concise summary to console."""
        print()
        print(self.format())


# Module-level singleton so any file can import and use it.
report = SummaryReport()

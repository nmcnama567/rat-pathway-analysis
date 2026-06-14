"""
Pulse detection and selection from E/N time series.

Identifies pulse+interpulse blocks and maps plasma indices to combustion indices.
"""
import numpy as np


def pulse_numbers(
    t: np.ndarray,
    EN: np.ndarray,
    tau: float,
    EN_threshold: float = 5.0,
) -> np.ndarray:
    """
    Identify pulse+interpulse blocks using E/N for pulse detection.

    Uses E/N rising edges to detect when each pulse starts.
    Returns matrix with columns: [Pulse Number, Start Index, End Index].
    """
    above_threshold = EN > EN_threshold
    transitions = np.diff(above_threshold.astype(int))
    rising_edges = np.where(transitions == 1)[0] + 1

    if above_threshold[0]:
        rising_edges = np.insert(rising_edges, 0, 0)

    start_indices = rising_edges
    end_indices = np.append(rising_edges[1:] - 1, len(EN) - 1)
    pulse_nums = np.round(t[start_indices] / tau).astype(int) + 1

    return np.column_stack((pulse_nums, start_indices, end_indices)).astype(int)


def time_search(
    pulse_blocks: np.ndarray,
    t_plasma: np.ndarray,
    t_comb: np.ndarray,
) -> np.ndarray:
    """
    For each pulse block, find combustion indices corresponding to plasma start/end times.

    Returns pulse_blocks with two extra columns: [start_idx_comb, end_idx_comb].
    """
    start_times = t_plasma[pulse_blocks[:, 1]]
    end_times = t_plasma[pulse_blocks[:, 2]]

    start_idx_comb = np.searchsorted(t_comb, start_times, side="right") - 1
    end_idx_comb = np.searchsorted(t_comb, end_times, side="right") - 1

    start_idx_comb[start_idx_comb < 0] = 0
    end_idx_comb[end_idx_comb < 0] = 0

    return np.column_stack((pulse_blocks, start_idx_comb, end_idx_comb))


def select_pulse_number(pulse_blocks: np.ndarray) -> np.ndarray:
    """
    Interactive selection of one, multiple, or all pulses.

    Returns array of row indices into pulse_blocks.
    """
    import sys
    pulse_ids = pulse_blocks[:, 0]

    # Auto-select all if only one pulse or in batch mode
    if len(pulse_ids) == 1:
        print(f"[INFO] Single window detected (pulse {int(pulse_ids[0])}). Auto-selecting.")
        return np.array([0], dtype=int)

    print("\nAvailable pulse numbers:")
    print("--------------------------------")
    for pid in pulse_ids:
        print(pid)
    print("--------------------------------\n")

    print("Select an option:")
    print("[1] Analyse a single pulse")
    print("[2] Analyse multiple pulses")
    print("[3] Analyse ALL pulses")

    while True:
        mode_input = input("Enter option [1/2/3]: ").strip()
        if mode_input not in {"1", "2", "3"}:
            print("[ERROR] Invalid selection. Please enter 1, 2, or 3.")
            continue
        mode = int(mode_input)
        break

    if mode == 3:
        print("[INFO] Selected: Analyse ALL pulses.")
        return np.arange(len(pulse_ids), dtype=int)

    def parse_pulse_input(user_input):
        # Handle commas and spaces by replacing commas with spaces then splitting on whitespace
        entries = user_input.replace(',', ' ').split()
        selected = []
        for x in entries:
            try:
                val = int(x)
            except ValueError:
                try:
                    val = float(x)
                except ValueError:
                    print(f"[ERROR] '{x}' is not a valid number. Try again.")
                    return None
            matches = np.where(pulse_ids == val)[0]
            if len(matches) == 0:
                print(f"[ERROR] Pulse '{x}' does not exist. Try again.")
                return None
            selected.append(matches[0])
        return np.array(selected, dtype=int)

    if mode == 1:
        print("[INFO] Selected: Single pulse.")
        while True:
            user_input = input("Enter the pulse number to analyse: ").strip()
            rows = parse_pulse_input(user_input)
            if rows is not None and len(rows) == 1:
                return rows
            print("[ERROR] Please enter exactly ONE valid pulse.")

    if mode == 2:
        print("[INFO] Selected: Multiple pulses.")
        print("Enter pulse numbers separated by commas (e.g. 60, 120, 240)")
        while True:
            user_input = input("Enter pulses: ").strip()
            rows = parse_pulse_input(user_input)
            if rows is not None and len(rows) >= 1:
                return rows
            print("[ERROR] Please enter at least one valid pulse.")

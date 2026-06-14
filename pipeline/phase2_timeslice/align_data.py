"""
Align combustion data to plasma timescales.

Bad-out combustion rows so each plasma timestep has a corresponding combustion state.
"""
import numpy as np


def align_combustion_data(PD, LPD, DATA, LABELS):
    """
    Align combustion data to plasma timesteps.

    Uses t_ct column in PD to step through combustion rows when ct_event is non-zero.
    Returns aligned array with plasma times in column 0.
    """
    t_ct_idx = LPD.index("t_ct")
    t_idx = LPD.index("t")

    ct_event = PD[:, t_ct_idx] != 0
    plasma_t = PD[:, t_idx]

    aligned = []
    comb_idx = 0

    for i, stepped in enumerate(ct_event):
        if stepped:
            comb_idx += 1

        if comb_idx >= DATA.shape[0]:
            raise IndexError(
                f"Need combustion row {comb_idx}, but DATA has only {DATA.shape[0]} rows"
            )

        row = DATA[comb_idx].copy()
        row[0] = plasma_t[i]
        aligned.append(row)

    return np.array(aligned), LABELS

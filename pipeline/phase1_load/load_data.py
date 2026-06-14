"""
Load simulation data from BSON files.

Extracts combustion and plasma data, including pulse structure when requested.
"""
import numpy as np
import bson


def _decode_bson_bytes(data: bytes) -> dict:
    """
    Decode raw BSON bytes into a Python dict.

    Supports both PyMongo's bson (BSON().decode()) and standalone bson (loads()).
    """
    if hasattr(bson, "BSON"):
        return bson.BSON(data).decode()
    if hasattr(bson, "loads"):
        return bson.loads(data)
    raise ImportError(
        "Cannot decode BSON: neither bson.BSON nor bson.loads exists. "
        "Install pymongo (preferred) or a compatible bson package."
    )


def read_data_0D(bson_file_path: str, pulse_data: bool, windows: bool = False):
    """
    Extract data from a simulation BSON file.

    Returns
    -------
    DATA, LABELS : arrays and column labels for combustion data
    If pulse_data=True: also PD, LPD (plasma data arrays and labels)
    """
    with open(bson_file_path, "rb") as f:
        data = f.read()
    rdata = _decode_bson_bytes(data)

    raw_bytes = rdata["t"]["data"]
    arr = np.frombuffer(raw_bytes, dtype=np.float64)
    t = arr.reshape(rdata["t"]["size"])

    raw_bytes = rdata["T"]["data"]
    arr = np.frombuffer(raw_bytes, dtype=np.float64)
    T = arr.reshape(rdata["T"]["size"])

    spec_names = rdata["spec_names"]

    raw_bytes = rdata["P_avg_inst"]["data"]
    arr = np.frombuffer(raw_bytes, dtype=np.float64)
    P_avg_inst = arr.reshape(rdata["P_avg_inst"]["size"])

    raw_bytes = rdata["X"]["data"]
    arr = np.frombuffer(raw_bytes, dtype=np.float64)
    X = np.transpose(arr.reshape(rdata["X"]["size"][::-1]))

    has_plasma = pulse_data and "PDtt" in rdata and "PDt" in rdata
    if has_plasma:
        raw_bytes = rdata["PDtt"]["data"]
        arr = np.frombuffer(raw_bytes, dtype=np.float64)
        PDtt = arr.reshape(rdata["PDtt"]["size"])

        raw_bytes = rdata["PDtt_ct"]["data"]
        arr = np.frombuffer(raw_bytes, dtype=np.float64)
        PDtt_ct = arr.reshape(rdata["PDtt_ct"]["size"])

        raw_bytes = rdata["PDt"]["data"]
        arr = np.frombuffer(raw_bytes, dtype=np.float64)
        PDt = np.transpose(arr.reshape(rdata["PDt"]["size"][::-1]))

        raw_bytes = rdata["reac_names_zd"]
        reac_names_zd = [item["data"][0].strip() for item in raw_bytes]

        raw_bytes = rdata["spec_names_zd"]
        spec_names_zd = [item["data"][0].strip() for item in raw_bytes]

        PD = np.array([list(PDtt), list(PDtt_ct)])
        PD = np.concatenate((PD, np.transpose(PDt)))
        LPD = (
            ["t", "t_ct"]
            + ["kn_" + reac for reac in reac_names_zd]
            + ["T", "Te", "ve", "P/N", "Pelast/N", "Pinelast/N", "EN"]
            + ["n_" + spec for spec in spec_names_zd]
        )
    elif pulse_data and not has_plasma:
        # No plasma data in BSON (e.g. resistor/thermal-only simulation)
        PD = np.empty((0, 0))
        LPD = []

    if len(np.shape(P_avg_inst)) > 1:
        P_avg_inst = P_avg_inst[:, 0]
    DATA = np.array([list(t), list(T), list(P_avg_inst[:])])
    DATA = np.concatenate((DATA, np.transpose(X)))
    LABELS = ["t", "T", "P_avg_inst"] + ["X_" + spec for spec in spec_names]
    DATA = np.transpose(DATA)

    if pulse_data and has_plasma:
        PD = np.transpose(PD)
        return DATA, LABELS, PD, LPD
    elif pulse_data:
        # Return empty PD/LPD for combustion-only BSONs
        return DATA, LABELS, PD, LPD
    return DATA, LABELS


def load(
    bson_file_path: str,
    pulse_data: bool,
    PRF: float,
    EN_threshold: float = 5.0,
    windows: bool = False,
):
    """
    Load simulation data with optional pulse detection.

    Parameters
    ----------
    bson_file_path : str
        Path to the BSON data file
    pulse_data : bool
        Whether to load pulse/plasma data
    PRF : float
        Pulse repetition frequency in Hz
    EN_threshold : float, optional
        E/N threshold in Td for pulse detection (default: 5.0)
    windows : bool, optional
        Windows compatibility flag

    Returns
    -------
    If pulse_data: DATA, LABELS, PD, LPD, pulse_nos
    Else: DATA, LABELS
    """
    from .pulse_detection import pulse_numbers, time_search

    if pulse_data:
        print(f"[LOAD] Reading combustion and plasma data from {bson_file_path}")
        DATA, LABELS, PD, LPD = read_data_0D(bson_file_path, pulse_data)

        if PD.size == 0:
            # Combustion-only BSON (no plasma data)
            # Create a single "pulse" window covering the entire simulation
            print(f"[LOAD] No plasma data found — combustion-only mode")
            pulse_nos = np.array([[0, 0, 0, 0, len(DATA) - 1]])
            return DATA, LABELS, PD, LPD, pulse_nos

        t_idx = LPD.index("t")
        EN_idx = LPD.index("EN")
        t = PD[:, t_idx]
        EN = PD[:, EN_idx]

        pulse_nos = pulse_numbers(t, EN, 1 / PRF, EN_threshold)
        pulse_nos = time_search(pulse_nos, PD[:, 0], DATA[:, 0])

        print(f"[LOAD] Found {pulse_nos.shape[0]} pulses based on PRF={PRF} Hz")
        return DATA, LABELS, PD, LPD, pulse_nos

    DATA, LABELS = read_data_0D(bson_file_path, pulse_data)
    return DATA, LABELS

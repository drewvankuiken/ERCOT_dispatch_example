"""Load the five-week panel. Columns in each array are Other, Coast."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


@dataclass
class Market:
    load: np.ndarray
    renewable: np.ndarray
    coal: np.ndarray
    gas: np.ndarray
    online: np.ndarray


def load_market(path=Path(__file__).with_name("ercot.csv")):
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf8")
    expected = [str(datetime(2018, 7, 1) + timedelta(hours=i)) for i in range(840)]
    if not np.array_equal(rows["timestamp_hour"], expected):
        raise ValueError("Expected 840 consecutive local hours starting July 1, 2018")

    def pair(field):
        return np.column_stack([rows[f"{area}_{field}"] for area in ("other", "coast")])

    gas = pair("gas_hsl") - pair("gas_unknown")
    if np.any(gas <= 0) or np.any(pair("gas_on") > gas + .002):
        raise ValueError("Inconsistent gas capacity or status")
    # Stylized geography: inject system renewable base points outside Coast.
    renewable = np.column_stack([rows["wind_mw"] + rows["solar_mw"], np.zeros(len(rows))])
    return Market(pair("load"), renewable, pair("coal_on"), gas, pair("gas_on"))

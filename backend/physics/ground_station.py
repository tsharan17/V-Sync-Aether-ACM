"""
Ground Station Line-of-Sight Calculator
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple

RE = 6378.137


@dataclass
class GroundStation:
    station_id: str
    name: str
    lat_deg: float
    lon_deg: float
    elevation_m: float
    min_elev_angle_deg: float

    def __post_init__(self):
        lat = np.radians(self.lat_deg)
        lon = np.radians(self.lon_deg)
        alt = self.elevation_m / 1000.0
        r = RE + alt
        self.ecef = np.array([
            r * np.cos(lat) * np.cos(lon),
            r * np.cos(lat) * np.sin(lon),
            r * np.sin(lat),
        ])


GROUND_STATIONS_DATA = [
    ("GS-001", "ISTRAC_Bengaluru",        13.0333,   77.5167,  820,  5.0),
    ("GS-002", "Svalbard_Sat_Station",    78.2297,   15.4077,  400,  5.0),
    ("GS-003", "Goldstone_Tracking",      35.4266, -116.8900, 1000, 10.0),
    ("GS-004", "Punta_Arenas",           -53.1500,  -70.9167,   30,  5.0),
    ("GS-005", "IIT_Delhi_Ground_Node",   28.5450,   77.1926,  225, 15.0),
    ("GS-006", "McMurdo_Station",        -77.8463,  166.6682,   10,  5.0),
]


def load_ground_stations() -> List[GroundStation]:
    return [GroundStation(*row) for row in GROUND_STATIONS_DATA]


def eci_to_ecef(r_eci: np.ndarray, gmst_rad: float) -> np.ndarray:
    c, s = np.cos(gmst_rad), np.sin(gmst_rad)
    return np.array([
        c * r_eci[0] + s * r_eci[1],
       -s * r_eci[0] + c * r_eci[1],
        r_eci[2],
    ])


def elevation_angle(gs: GroundStation, sat_ecef: np.ndarray) -> float:
    rho = sat_ecef - gs.ecef
    rho_norm = float(np.linalg.norm(rho))
    if rho_norm < 1e-10:
        return 90.0
    gs_hat = gs.ecef / np.linalg.norm(gs.ecef)
    sin_el = float(np.dot(rho / rho_norm, gs_hat))
    return float(np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0))))


def has_line_of_sight(
    sat_eci: np.ndarray,
    stations: List[GroundStation],
    gmst_rad: float,
) -> Tuple[bool, str, float]:
    sat_ecef = eci_to_ecef(sat_eci[:3], gmst_rad)
    best_el = -90.0
    best_gs = stations[0].station_id if stations else ""

    for gs in stations:
        el = elevation_angle(gs, sat_ecef)
        if el > best_el:
            best_el = el
            best_gs = gs.station_id
        if el >= gs.min_elev_angle_deg:
            return True, gs.station_id, float(el)

    return False, best_gs, float(best_el)


def coverage_map(stations: List[GroundStation]) -> List[dict]:
    return [
        {"id": gs.station_id, "name": gs.name,
         "lat": gs.lat_deg, "lon": gs.lon_deg,
         "min_elev": gs.min_elev_angle_deg}
        for gs in stations
    ]

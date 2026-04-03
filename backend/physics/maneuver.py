"""
Maneuver Planning Engine
RTN-frame burn design + Tsiolkovsky fuel tracking
"""
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List

from .propagator import (
    rtn_to_eci_matrix, compute_delta_v_fuel, propagate,
    MU, RE, G0
)

DRY_MASS_KG      = 500.0
INITIAL_FUEL_KG  = 50.0
ISP              = 300.0
MAX_DV_PER_BURN  = 0.015    # km/s = 15 m/s
COOLDOWN_S       = 600.0
EOL_FUEL_THRESH  = 0.05
STATION_KEEP_KM  = 10.0
EVASION_LEAD_S   = 3600.0
STANDOFF_KM      = 0.500
GRAVEYARD_ALT    = 300.0    # km above operational orbit


class ManeuverPlan:
    def __init__(self, satellite_id, burn_id, burn_time,
                 delta_v_eci, maneuver_type, fuel_cost_kg):
        self.satellite_id = satellite_id
        self.burn_id      = burn_id
        self.burn_time    = burn_time
        self.delta_v_eci  = delta_v_eci     # km/s ECI
        self.maneuver_type = maneuver_type
        self.fuel_cost_kg  = float(fuel_cost_kg)
        self.executed      = False


def plan_evasion_maneuver(
    sat_id: str,
    sat_state: np.ndarray,
    deb_state: np.ndarray,
    tca: datetime,
    current_time: datetime,
    current_mass_kg: float,
    last_burn_time: Optional[datetime],
) -> Optional[List[ManeuverPlan]]:

    time_to_tca = (tca - current_time).total_seconds()

    if time_to_tca < EVASION_LEAD_S:
        return _radial_shunt_plan(
            sat_id, sat_state, deb_state,
            tca, current_time, current_mass_kg, last_burn_time
        )

    lead_time = min(time_to_tca - 300.0, EVASION_LEAD_S * 2)
    burn_time = tca - timedelta(seconds=lead_time)

    if last_burn_time:
        earliest = last_burn_time + timedelta(seconds=COOLDOWN_S)
        if burn_time < earliest:
            burn_time = earliest

    if burn_time >= tca:
        return None

    dt_to_burn = (burn_time - current_time).total_seconds()
    if dt_to_burn < 0:
        dt_to_burn = 1.0
    sat_at_burn = propagate(sat_state, dt_to_burn,
                            substeps=max(1, int(dt_to_burn / 60)))

    r_burn = sat_at_burn[:3]
    v_burn = sat_at_burn[3:]
    M = rtn_to_eci_matrix(r_burn, v_burn)

    delta_t = (tca - burn_time).total_seconds()
    dv_required = STANDOFF_KM / (2.0 * max(delta_t, 1.0) / 1000.0)
    dv_required_kms = min(dv_required / 1000.0, MAX_DV_PER_BURN)

    deb_t = (tca - current_time).total_seconds()
    deb_at_tca = propagate(deb_state, max(deb_t, 1.0),
                           substeps=max(1, int(deb_t / 60)))
    sat_at_tca = propagate(sat_state, max(deb_t, 1.0),
                           substeps=max(1, int(deb_t / 60)))
    r_rel = deb_at_tca[:3] - sat_at_tca[:3]
    T_hat_eci = M[:, 1]
    sign = -1.0 if float(np.dot(r_rel, T_hat_eci)) > 0 else 1.0

    dv_rtn = np.array([0.0, sign * dv_required_kms, 0.0])
    dv_mag = float(np.linalg.norm(dv_rtn))
    if dv_mag > MAX_DV_PER_BURN:
        dv_rtn = dv_rtn / dv_mag * MAX_DV_PER_BURN
        dv_mag = MAX_DV_PER_BURN

    dv_eci = M @ dv_rtn
    dv_ms = dv_mag * 1000.0
    fuel_evasion = compute_delta_v_fuel(dv_ms, current_mass_kg)

    if fuel_evasion > (current_mass_kg - DRY_MASS_KG):
        return None

    evasion = ManeuverPlan(
        satellite_id=sat_id,
        burn_id=f"EVASION_{sat_id}_{burn_time.strftime('%H%M%S')}",
        burn_time=burn_time,
        delta_v_eci=dv_eci,
        maneuver_type="EVASION",
        fuel_cost_kg=fuel_evasion,
    )

    orbital_period = 2 * np.pi * np.sqrt((RE + 550.0)**3 / MU)
    recovery_time = tca + timedelta(seconds=orbital_period * 0.5)
    min_recovery = burn_time + timedelta(seconds=COOLDOWN_S)
    if recovery_time < min_recovery:
        recovery_time = min_recovery

    mass_after = current_mass_kg - fuel_evasion
    recovery_dv_eci = -dv_eci * 0.98
    fuel_recovery = compute_delta_v_fuel(
        float(np.linalg.norm(recovery_dv_eci)) * 1000.0, mass_after
    )

    recovery = ManeuverPlan(
        satellite_id=sat_id,
        burn_id=f"RECOVERY_{sat_id}_{recovery_time.strftime('%H%M%S')}",
        burn_time=recovery_time,
        delta_v_eci=recovery_dv_eci,
        maneuver_type="RECOVERY",
        fuel_cost_kg=fuel_recovery,
    )

    return [evasion, recovery]


def _radial_shunt_plan(
    sat_id, sat_state, deb_state, tca,
    current_time, current_mass_kg, last_burn_time
):
    burn_time = current_time + timedelta(seconds=15)
    if last_burn_time:
        earliest = last_burn_time + timedelta(seconds=COOLDOWN_S)
        if burn_time < earliest:
            return None

    r, v = sat_state[:3], sat_state[3:]
    M = rtn_to_eci_matrix(r, v)
    dv_rtn = np.array([MAX_DV_PER_BURN * 0.5, 0.0, 0.0])
    dv_eci = M @ dv_rtn
    dv_ms = float(np.linalg.norm(dv_eci)) * 1000.0
    fuel = compute_delta_v_fuel(dv_ms, current_mass_kg)

    burn = ManeuverPlan(
        satellite_id=sat_id,
        burn_id=f"RADIAL_{sat_id}",
        burn_time=burn_time,
        delta_v_eci=dv_eci,
        maneuver_type="EVASION",
        fuel_cost_kg=fuel,
    )

    recovery_time = burn_time + timedelta(seconds=max(COOLDOWN_S, 1800))
    mass_after = current_mass_kg - fuel
    recovery_dv = -dv_eci * 0.99
    fuel_rec = compute_delta_v_fuel(
        float(np.linalg.norm(recovery_dv)) * 1000.0, mass_after
    )

    recovery = ManeuverPlan(
        satellite_id=sat_id,
        burn_id=f"RECOVERY_RADIAL_{sat_id}",
        burn_time=recovery_time,
        delta_v_eci=recovery_dv,
        maneuver_type="RECOVERY",
        fuel_cost_kg=fuel_rec,
    )
    return [burn, recovery]


def plan_graveyard_maneuver(
    sat_id, sat_state, current_time, current_mass_kg
):
    r, v = sat_state[:3], sat_state[3:]
    r_norm = float(np.linalg.norm(r))
    r_grave = r_norm + GRAVEYARD_ALT
    v_circ = float(np.sqrt(MU / r_norm))
    v_transfer = float(np.sqrt(MU * (2/r_norm - 2/(r_norm + r_grave))))
    dv = min(abs(v_transfer - v_circ), MAX_DV_PER_BURN)

    M = rtn_to_eci_matrix(r, v)
    dv_eci = M @ np.array([0.0, dv, 0.0])
    fuel = compute_delta_v_fuel(dv * 1000.0, current_mass_kg)

    return ManeuverPlan(
        satellite_id=sat_id,
        burn_id=f"EOL_{sat_id}",
        burn_time=current_time + timedelta(seconds=30),
        delta_v_eci=dv_eci,
        maneuver_type="GRAVEYARD",
        fuel_cost_kg=fuel,
    )


def is_in_station_keeping_box(sat_state, nominal_state):
    return float(np.linalg.norm(sat_state[:3] - nominal_state[:3])) <= STATION_KEEP_KM


def fuel_fraction(fuel_kg):
    return float(fuel_kg) / INITIAL_FUEL_KG

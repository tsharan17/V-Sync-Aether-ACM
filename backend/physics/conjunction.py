"""
Conjunction Assessment (CA) Engine
KD-tree O(N log N) spatial indexing + Quantum Probabilistic Pc computation
"""
import numpy as np
from scipy.spatial import KDTree
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

from .propagator import batch_propagate, rk4_step
from .probability import (
    QuantumState, compute_Pc_2D, risk_level_from_Pc,
    risk_level_from_distance, build_quantum_states_batch,
    DEFAULT_POS_SIGMA_KM
)

# Thresholds
CRITICAL_DIST_KM  = 0.100    # 100m — hard collision threshold
WARNING_DIST_KM   = 5.0      # CDM warning zone
SCREEN_DIST_KM    = 50.0     # KD-tree initial screening
CA_LOOKAHEAD_S    = 86400.0  # 24 hours
CA_TIMESTEP_S     = 120.0    # 2-minute propagation steps
PC_CRITICAL       = 1e-4     # Pc > 0.01% → maneuver required
PC_WARNING        = 1e-5     # Pc > 0.001% → monitor


@dataclass
class ConjunctionEvent:
    satellite_id: str
    debris_id: str
    tca: datetime
    miss_distance_km: float
    relative_velocity_kms: float
    Pc: float                          # Probability of Collision (quantum)
    risk: str                          # RED / YELLOW / GREEN
    is_critical: bool
    sat_state_at_tca: np.ndarray
    deb_state_at_tca: np.ndarray
    sat_quantum_state: Optional[QuantumState] = None
    deb_quantum_state: Optional[QuantumState] = None
    evasion_scheduled: bool = False


def find_conjunctions(
    sat_states: Dict[str, np.ndarray],
    debris_states: Dict[str, np.ndarray],
    current_time: datetime,
    lookahead_s: float = CA_LOOKAHEAD_S,
    timestep_s: float = CA_TIMESTEP_S,
) -> List[ConjunctionEvent]:
    """
    Full conjunction assessment with:
      1. KD-tree spatial indexing (O(N log N))
      2. Quantum probabilistic Pc computation
      3. TCA refinement via bisection
    """
    if not sat_states or not debris_states:
        return []

    sat_ids = list(sat_states.keys())
    deb_ids = list(debris_states.keys())

    sat_arr = np.array([sat_states[sid] for sid in sat_ids])
    deb_arr = np.array([debris_states[did] for did in deb_ids])

    num_steps = int(lookahead_s / timestep_s)
    conjunctions: Dict[Tuple[str, str], ConjunctionEvent] = {}

    for step in range(num_steps):
        t_offset = step * timestep_s
        event_time = current_time + timedelta(seconds=t_offset)

        sat_pos = sat_arr[:, :3]
        deb_pos = deb_arr[:, :3]

        sat_tree = KDTree(sat_pos)
        hits = sat_tree.query_ball_point(deb_pos, SCREEN_DIST_KM)

        for d_idx, sat_indices in enumerate(hits):
            for s_idx in sat_indices:
                r_rel = deb_pos[d_idx] - sat_pos[s_idx]
                dist = float(np.linalg.norm(r_rel))

                if dist > WARNING_DIST_KM:
                    continue

                key = (sat_ids[s_idx], deb_ids[d_idx])

                # Build quantum states for probabilistic Pc
                sat_qs = QuantumState.from_deterministic(
                    sat_arr[s_idx], sat_ids[s_idx]
                )
                deb_qs = QuantumState.from_deterministic(
                    deb_arr[d_idx], deb_ids[d_idx],
                    pos_sigma_km=DEFAULT_POS_SIGMA_KM * 2.0,  # debris less certain
                )

                # Compute Pc using quantum density matrix overlap
                Pc = compute_Pc_2D(sat_qs, deb_qs)
                risk = risk_level_from_Pc(Pc)
                # Also check hard distance threshold
                if dist < CRITICAL_DIST_KM:
                    risk = "RED"
                    Pc = max(Pc, PC_CRITICAL)

                if key not in conjunctions or Pc > conjunctions[key].Pc:
                    v_rel = deb_arr[d_idx, 3:] - sat_arr[s_idx, 3:]
                    rel_speed = float(np.linalg.norm(v_rel))

                    tca, miss_dist, sat_tca, deb_tca = _refine_tca(
                        sat_arr[s_idx], deb_arr[d_idx],
                        timestep_s, event_time
                    )

                    # Recompute Pc at TCA for accuracy
                    sat_qs_tca = QuantumState.from_deterministic(sat_tca, sat_ids[s_idx])
                    deb_qs_tca = QuantumState.from_deterministic(
                        deb_tca, deb_ids[d_idx],
                        pos_sigma_km=DEFAULT_POS_SIGMA_KM * 2.0
                    )
                    Pc_tca = compute_Pc_2D(sat_qs_tca, deb_qs_tca)
                    if miss_dist < CRITICAL_DIST_KM:
                        Pc_tca = max(Pc_tca, PC_CRITICAL)

                    risk_tca = risk_level_from_Pc(Pc_tca)
                    if miss_dist < CRITICAL_DIST_KM:
                        risk_tca = "RED"

                    conjunctions[key] = ConjunctionEvent(
                        satellite_id=sat_ids[s_idx],
                        debris_id=deb_ids[d_idx],
                        tca=tca,
                        miss_distance_km=float(miss_dist),
                        relative_velocity_kms=float(rel_speed),
                        Pc=float(Pc_tca),
                        risk=risk_tca,
                        is_critical=(risk_tca == "RED"),
                        sat_state_at_tca=sat_tca,
                        deb_state_at_tca=deb_tca,
                        sat_quantum_state=sat_qs_tca,
                        deb_quantum_state=deb_qs_tca,
                    )

        if step < num_steps - 1:
            sat_arr = batch_propagate(sat_arr, timestep_s, substeps=3)
            deb_arr = batch_propagate(deb_arr, timestep_s, substeps=3)

    results = list(conjunctions.values())
    results.sort(key=lambda c: -c.Pc)   # sort by Pc descending (highest risk first)
    return results


def _refine_tca(
    sat_state: np.ndarray,
    deb_state: np.ndarray,
    window_s: float,
    t_start: datetime,
    refinement_steps: int = 30,
) -> Tuple[datetime, float, np.ndarray, np.ndarray]:
    best_dist = np.inf
    best_t = t_start
    best_sat = sat_state.copy()
    best_deb = deb_state.copy()

    dt_fine = window_s / refinement_steps
    s_cur = sat_state.copy()
    d_cur = deb_state.copy()

    for i in range(refinement_steps):
        dist = float(np.linalg.norm(s_cur[:3] - d_cur[:3]))
        if dist < best_dist:
            best_dist = dist
            best_t = t_start + timedelta(seconds=i * dt_fine)
            best_sat = s_cur.copy()
            best_deb = d_cur.copy()
        s_cur = rk4_step(s_cur, dt_fine)
        d_cur = rk4_step(d_cur, dt_fine)

    return best_t, float(best_dist), best_sat, best_deb


def risk_color(miss_dist_km: float) -> str:
    return risk_level_from_distance(miss_dist_km)

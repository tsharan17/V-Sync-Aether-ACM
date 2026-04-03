"""
Simulation State Manager — with Quantum Modules Integration
All numpy types converted to Python natives for JSON serialisation.
"""
import numpy as np
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from .physics.propagator import (
    MU, RE, propagate, batch_propagate, eci_to_latlon,
    current_gmst, circular_velocity, compute_delta_v_fuel,
    TensorNetworkDebrisField,
)
from .physics.conjunction import (
    find_conjunctions, ConjunctionEvent, risk_color, PC_CRITICAL
)
from .physics.maneuver import (
    ManeuverPlan, plan_evasion_maneuver, plan_graveyard_maneuver,
    DRY_MASS_KG, INITIAL_FUEL_KG, ISP, EOL_FUEL_THRESH, COOLDOWN_S,
)
from .physics.ground_station import (
    GroundStation, load_ground_stations, has_line_of_sight,
)
from .physics.probability import (
    QuantumState, compute_Pc_2D, compute_state_fidelity,
)
from .physics.quantum_optimizer import (
    QuantumAnnealingOptimizer, build_maneuver_options_for_satellite,
    QuantumOptimizationResult,
)

logger = logging.getLogger("acm.simulation")

NUM_SATELLITES   = 50
NUM_PLANES       = 5
SATS_PER_PLANE   = 10
ORBIT_ALT_KM     = 550.0
INCLINATION_DEG  = 53.0
J2000_EPOCH      = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _f(v):
    """Convert numpy scalar to Python float safely."""
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    return v


@dataclass
class SatelliteObject:
    id: str
    state: np.ndarray
    nominal_state: np.ndarray
    dry_mass: float = DRY_MASS_KG
    fuel_mass: float = INITIAL_FUEL_KG
    last_burn_time: Optional[datetime] = None
    status: str = "NOMINAL"
    total_dv_ms: float = 0.0
    outage_seconds: float = 0.0

    @property
    def total_mass(self): return self.dry_mass + self.fuel_mass
    @property
    def fuel_pct(self): return self.fuel_mass / INITIAL_FUEL_KG


@dataclass
class DebrisObject:
    id: str
    state: np.ndarray


@dataclass
class ActiveCDM:
    satellite_id: str
    debris_id: str
    tca: datetime
    miss_distance_km: float
    Pc: float
    risk: str
    evasion_scheduled: bool = False


class SimulationState:
    def __init__(self):
        self.start_time     = datetime.now(timezone.utc)
        self.current_time   = datetime.now(timezone.utc)
        self.satellites:  Dict[str, SatelliteObject] = {}
        self.debris:       Dict[str, DebrisObject]   = {}
        self.maneuver_queue: List[ManeuverPlan]       = []
        self.active_cdms:  List[ActiveCDM]            = []
        self.collision_log: List[dict]                = []
        self.maneuver_log:  List[dict]                = []
        self.ground_stations: List[GroundStation]     = []
        self.lock = asyncio.Lock()
        self._ca_running = False

        # Quantum modules
        self.tensor_debris = TensorNetworkDebrisField(max_rank=60)
        self.quantum_optimizer = QuantumAnnealingOptimizer(n_steps=300)
        self.last_optimization: Optional[QuantumOptimizationResult] = None
        self.quantum_stats: dict = {}

        self._initialize_constellation()
        self.ground_stations = load_ground_stations()
        logger.info(f"Simulation initialized: {len(self.satellites)} sats")

    # ── Reset ─────────────────────────────────────────────────────────────
    def reset(self):
        """Full reset — clears debris, CDMs, maneuvers, re-initialises sats."""
        self.debris.clear()
        self.active_cdms.clear()
        self.maneuver_queue.clear()
        self.collision_log.clear()
        self.maneuver_log.clear()
        self.quantum_stats.clear()
        self.tensor_debris = TensorNetworkDebrisField(max_rank=60)
        self.last_optimization = None
        self._ca_running = False
        self.satellites.clear()
        self._initialize_constellation()
        self.current_time = datetime.now(timezone.utc)
        logger.info("Simulation reset complete")



    # ── Constellation init ────────────────────────────────────────────────────

    def _initialize_constellation(self):
        r_orbit = RE + ORBIT_ALT_KM
        v_circ  = circular_velocity(ORBIT_ALT_KM)
        inc     = np.radians(INCLINATION_DEG)

        for plane in range(NUM_PLANES):
            raan = np.radians(plane * 360.0 / NUM_PLANES)
            for slot in range(SATS_PER_PLANE):
                nu = np.radians(
                    slot * 360.0 / SATS_PER_PLANE
                    + plane * 360.0 / NUM_SATELLITES
                )
                x_p = r_orbit * np.cos(nu)
                y_p = r_orbit * np.sin(nu)
                vx_p = -v_circ * np.sin(nu)
                vy_p =  v_circ * np.cos(nu)

                cr, sr = np.cos(raan), np.sin(raan)
                ci, si = np.cos(inc),  np.sin(inc)

                state = np.array([
                    cr*x_p - sr*ci*y_p,
                    sr*x_p + cr*ci*y_p,
                    si*y_p,
                    cr*vx_p - sr*ci*vy_p,
                    sr*vx_p + cr*ci*vy_p,
                    si*vy_p,
                ])
                sat_id = f"SAT-{'ABCDE'[plane]}{slot+1:02d}"
                self.satellites[sat_id] = SatelliteObject(
                    id=sat_id,
                    state=state.copy(),
                    nominal_state=state.copy(),
                )

    # ── GMST ─────────────────────────────────────────────────────────────────

    def _current_gmst(self) -> float:
        dt_s = (self.current_time - J2000_EPOCH).total_seconds()
        return float(current_gmst(dt_s))

    # ── Telemetry ─────────────────────────────────────────────────────────────

    def update_telemetry(self, timestamp: datetime, objects: list) -> int:
        count = 0
        for obj in objects:
            state = np.array([
                obj.r.x, obj.r.y, obj.r.z,
                obj.v.x, obj.v.y, obj.v.z,
            ], dtype=float)
            if obj.type == "DEBRIS":
                self.debris[obj.id] = DebrisObject(id=obj.id, state=state)
                count += 1
            elif obj.type == "SATELLITE":
                if obj.id in self.satellites:
                    self.satellites[obj.id].state = state
                else:
                    self.satellites[obj.id] = SatelliteObject(
                        id=obj.id, state=state, nominal_state=state.copy()
                    )
                count += 1
        self.current_time = timestamp

        # Recompress debris tensor network when debris field updates
        if self.debris and count > 0:
            deb_arr = np.array([d.state for d in self.debris.values()])
            stats = self.tensor_debris.compress(deb_arr)
            self.quantum_stats["tensor_compression"] = stats

        return count

    # ── Simulation step ───────────────────────────────────────────────────────

    def step(self, step_seconds: float) -> dict:
        t_end = self.current_time + timedelta(seconds=step_seconds)
        maneuvers_executed = 0
        collisions_detected = 0
        gmst = self._current_gmst()

        # Execute queued maneuvers
        pending = sorted(
            [m for m in self.maneuver_queue
             if self.current_time <= m.burn_time <= t_end and not m.executed],
            key=lambda m: m.burn_time,
        )

        for maneuver in pending:
            sat = self.satellites.get(maneuver.satellite_id)
            if sat is None:
                continue

            dt_to_burn = (maneuver.burn_time - self.current_time).total_seconds()
            if dt_to_burn > 0:
                sat.state = propagate(sat.state, dt_to_burn,
                                      substeps=max(1, int(dt_to_burn/30)))

            los, gs_id, _ = has_line_of_sight(sat.state, self.ground_stations, gmst)
            if not los:
                logger.warning(f"Maneuver {maneuver.burn_id} blocked — no LOS")
                continue

            dv_ms = float(np.linalg.norm(maneuver.delta_v_eci)) * 1000.0
            fuel_consumed = compute_delta_v_fuel(dv_ms, sat.total_mass)

            if fuel_consumed > sat.fuel_mass:
                logger.warning(f"{sat.id}: insufficient fuel")
                continue

            sat.state[3:] += maneuver.delta_v_eci
            sat.fuel_mass   = float(sat.fuel_mass - fuel_consumed)
            sat.total_dv_ms = float(sat.total_dv_ms + dv_ms)
            sat.last_burn_time = maneuver.burn_time
            maneuver.executed  = True
            maneuvers_executed += 1

            self.maneuver_log.append({
                "burn_id":        maneuver.burn_id,
                "satellite_id":   maneuver.satellite_id,
                "burn_time":      maneuver.burn_time.isoformat(),
                "delta_v_ms":     round(dv_ms, 4),
                "maneuver_type":  maneuver.maneuver_type,
                "executed":       True,
                "fuel_cost_kg":   round(float(fuel_consumed), 4),
            })

            if maneuver.maneuver_type == "EVASION":
                sat.status = "EVADING"
            elif maneuver.maneuver_type == "RECOVERY":
                sat.status = "NOMINAL"
            elif maneuver.maneuver_type == "GRAVEYARD":
                sat.status = "EOL"

        # Propagate satellites
        if self.satellites:
            sat_ids = list(self.satellites.keys())
            sat_arr = np.array([self.satellites[s].state for s in sat_ids])
            nom_arr = np.array([self.satellites[s].nominal_state for s in sat_ids])
            sub = max(1, int(step_seconds / 60))
            sat_arr = batch_propagate(sat_arr, step_seconds, substeps=sub)
            nom_arr = batch_propagate(nom_arr, step_seconds, substeps=sub)

            for i, sid in enumerate(sat_ids):
                self.satellites[sid].state = sat_arr[i]
                self.satellites[sid].nominal_state = nom_arr[i]
                dist_slot = float(np.linalg.norm(sat_arr[i, :3] - nom_arr[i, :3]))
                if dist_slot > 10.0 and self.satellites[sid].status not in ("EOL", "COLLISION"):
                    self.satellites[sid].status = "RECOVERING"
                    self.satellites[sid].outage_seconds += step_seconds
                elif self.satellites[sid].status == "RECOVERING":
                    self.satellites[sid].status = "NOMINAL"

        # Propagate debris via tensor network (quantum-inspired)
        if self.debris:
            sub = max(1, int(step_seconds / 60))
            if self.tensor_debris.U is not None:
                self.tensor_debris.propagate_compressed(step_seconds, substeps=sub)
                decompressed = self.tensor_debris.decompress()
                for i, did in enumerate(list(self.debris.keys())):
                    if i < len(decompressed):
                        self.debris[did].state = decompressed[i]
            else:
                deb_ids = list(self.debris.keys())
                deb_arr = np.array([self.debris[d].state for d in deb_ids])
                deb_arr = batch_propagate(deb_arr, step_seconds, substeps=sub)
                for i, did in enumerate(deb_ids):
                    self.debris[did].state = deb_arr[i]

        # Collision check (post-step)
        for sat in self.satellites.values():
            if sat.status in ("EOL", "COLLISION"):
                continue
            for deb in self.debris.values():
                dist = float(np.linalg.norm(sat.state[:3] - deb.state[:3]))
                if dist < 0.100:
                    collisions_detected += 1
                    self.collision_log.append({
                        "time":        t_end.isoformat(),
                        "satellite":   sat.id,
                        "debris":      deb.id,
                        "distance_km": round(dist, 4),
                    })
                    sat.status = "COLLISION"
                    logger.error(f"COLLISION: {sat.id} ↔ {deb.id} @ {dist*1000:.0f}m")

        # EOL check
        for sat in self.satellites.values():
            if sat.status not in ("EOL", "COLLISION"):
                if sat.fuel_mass / INITIAL_FUEL_KG < EOL_FUEL_THRESH:
                    plan = plan_graveyard_maneuver(
                        sat.id, sat.state, t_end, sat.total_mass
                    )
                    if plan:
                        self.maneuver_queue.append(plan)
                        sat.status = "EOL"

        self.current_time = t_end
        return {
            "collisions_detected": int(collisions_detected),
            "maneuvers_executed":  int(maneuvers_executed),
        }

    # ── Conjunction Assessment (async background) ─────────────────────────────

    async def run_conjunction_assessment(self):
        if self._ca_running or not self.debris:
            return
        self._ca_running = True
        try:
            async with self.lock:
                sat_states = {
                    sid: s.state.copy()
                    for sid, s in self.satellites.items()
                    if s.status not in ("EOL", "COLLISION")
                }
                deb_states = {did: d.state.copy() for did, d in self.debris.items()}
                current_time = self.current_time

            loop = asyncio.get_event_loop()
            events: List[ConjunctionEvent] = await loop.run_in_executor(
                None,
                lambda: find_conjunctions(
                    sat_states, deb_states, current_time,
                    lookahead_s=86400, timestep_s=120,
                )
            )

            # Build CDMs
            new_cdms: List[ActiveCDM] = []
            maneuver_options_all = {}
            planned_burns = {}

            for evt in events[:100]:
                cdm = ActiveCDM(
                    satellite_id=evt.satellite_id,
                    debris_id=evt.debris_id,
                    tca=evt.tca,
                    miss_distance_km=float(evt.miss_distance_km),
                    Pc=float(evt.Pc),
                    risk=evt.risk,
                )
                new_cdms.append(cdm)

                # Pre-plan evasion for critical events (used by quantum optimizer)
                if evt.is_critical:
                    sat = self.satellites.get(evt.satellite_id)
                    if sat and sat.status not in ("EOL", "COLLISION"):
                        plans = plan_evasion_maneuver(
                            sat.id, sat.state.copy(),
                            evt.deb_state_at_tca, evt.tca,
                            current_time, sat.total_mass, sat.last_burn_time
                        )
                        planned_burns[evt.satellite_id] = plans

                        # Build quantum maneuver options for this satellite
                        opts = build_maneuver_options_for_satellite(
                            sat.id, sat.state, float(evt.Pc),
                            sat.fuel_mass, sat.total_mass, plans
                        )
                        maneuver_options_all[sat.id] = opts

            # ── Quantum Annealing: globally optimise fleet schedule ──────────
            if maneuver_options_all:
                current_masses = {
                    sid: self.satellites[sid].total_mass
                    for sid in maneuver_options_all
                    if sid in self.satellites
                }
                result = self.quantum_optimizer.optimize(
                    maneuver_options_all, current_masses, []
                )
                self.last_optimization = result
                self.quantum_stats["last_optimization"] = {
                    "energy":           result.energy,
                    "total_fuel_kg":    result.total_fuel_kg,
                    "risk_reduction":   result.total_risk_reduction,
                    "tunneling_events": result.tunneling_events,
                    "converged":        result.converged,
                    "n_sats_optimized": len(maneuver_options_all),
                }
                logger.info(
                    f"Quantum annealing: energy={result.energy:.3f}, "
                    f"tunnels={result.tunneling_events}, "
                    f"fuel={result.total_fuel_kg:.3f}kg"
                )

                # Submit only the quantum-approved maneuvers
                async with self.lock:
                    existing_ids = {m.burn_id for m in self.maneuver_queue}
                    for sid, chosen_option in result.selected_maneuvers.items():
                        if chosen_option.maneuver_type != "HOLD":
                            plans = planned_burns.get(sid)
                            if plans:
                                for p in plans:
                                    if p.burn_id not in existing_ids:
                                        self.maneuver_queue.append(p)
                                        for cdm in new_cdms:
                                            if cdm.satellite_id == sid:
                                                cdm.evasion_scheduled = True

            async with self.lock:
                self.active_cdms = new_cdms

        except Exception as e:
            logger.error(f"CA error: {e}", exc_info=True)
        finally:
            self._ca_running = False

    # ── Snapshot ──────────────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        gmst = self._current_gmst()

        sats_out = []
        for sat in self.satellites.values():
            lat, lon, alt = eci_to_latlon(sat.state[:3], gmst)
            # Compute quantum fidelity vs nominal orbit
            qs_actual  = QuantumState.from_deterministic(sat.state,  sat.id)
            qs_nominal = QuantumState.from_deterministic(sat.nominal_state, sat.id)
            fidelity   = float(compute_state_fidelity(qs_actual, qs_nominal))

            sats_out.append({
                "id":           sat.id,
                "lat":          round(float(lat), 4),
                "lon":          round(float(lon), 4),
                "alt":          round(float(alt), 2),
                "fuel_kg":      round(float(sat.fuel_mass), 3),
                "fuel_pct":     round(float(sat.fuel_pct * 100), 1),
                "status":       sat.status,
                "delta_v_used": round(float(sat.total_dv_ms), 2),
                "orbit_fidelity": round(fidelity, 4),  # quantum metric
            })

        debris_out = []
        for deb in self.debris.values():
            lat, lon, alt = eci_to_latlon(deb.state[:3], gmst)
            debris_out.append([
                deb.id,
                round(float(lat), 3),
                round(float(lon), 3),
                round(float(alt), 1),
            ])

        return {
            "timestamp":        self.current_time.isoformat() + "Z",
            "satellites":       sats_out,
            "debris_cloud":     debris_out,
            "active_cdms":      int(len(self.active_cdms)),
            "total_collisions": int(len(self.collision_log)),
            "total_maneuvers":  int(len(self.maneuver_log)),
            "quantum_stats":    self.quantum_stats,
        }


sim_state = SimulationState()
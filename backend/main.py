"""
Autonomous Constellation Manager (ACM) — FastAPI Backend
"""
import time
import logging
import numpy as np
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .models import (
    TelemetryRequest, TelemetryResponse,
    ManeuverRequest, ManeuverResponse, ManeuverValidation,
    SimStepRequest, SimStepResponse,
)
from .simulation_state import sim_state
from .physics.ground_station import has_line_of_sight
from .physics.maneuver import ManeuverPlan, INITIAL_FUEL_KG, DRY_MASS_KG
from .physics.propagator import compute_delta_v_fuel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("acm.api")

app = FastAPI(
    title="Autonomous Constellation Manager",
    description="National Space Hackathon 2026 — ACM API (Quantum-Enhanced)",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()

# ── Static / Frontend ─────────────────────────────────────────────────────────
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    html_file = frontend_dir / "index.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(encoding='utf-8'))
    return HTMLResponse("<h1>ACM Running — Quantum Enhanced</h1>")


# ── POST /api/telemetry ───────────────────────────────────────────────────────

@app.post("/api/telemetry", response_model=TelemetryResponse)
async def ingest_telemetry(
    request: TelemetryRequest,
    background_tasks: BackgroundTasks,
):
    async with sim_state.lock:
        processed = sim_state.update_telemetry(request.timestamp, request.objects)
    background_tasks.add_task(sim_state.run_conjunction_assessment)
    return TelemetryResponse(
        status="ACK",
        processed_count=int(processed),
        active_cdm_warnings=int(len(sim_state.active_cdms)),
    )


# ── POST /api/maneuver/schedule ───────────────────────────────────────────────

@app.post("/api/maneuver/schedule", response_model=ManeuverResponse, status_code=202)
async def schedule_maneuver(request: ManeuverRequest):
    sat_id = request.satelliteId
    async with sim_state.lock:
        sat = sim_state.satellites.get(sat_id)
        if sat is None:
            raise HTTPException(404, f"Satellite {sat_id} not found")
        if sat.status in ("EOL", "COLLISION"):
            raise HTTPException(400, f"Satellite {sat_id} is {sat.status}")

        gmst = sim_state._current_gmst()
        los, gs_id, el = has_line_of_sight(sat.state, sim_state.ground_stations, gmst)

        current_mass = float(sat.total_mass)
        total_fuel_needed = 0.0
        plans = []

        for burn in request.maneuver_sequence:
            dv = np.array([burn.deltaV_vector.x,
                           burn.deltaV_vector.y,
                           burn.deltaV_vector.z])
            dv_kms = float(np.linalg.norm(dv))
            dv_ms  = dv_kms * 1000.0
            if dv_kms > 0.015:
                raise HTTPException(400, f"|ΔV| {dv_ms:.2f} m/s exceeds 15 m/s limit")

            fuel = compute_delta_v_fuel(dv_ms, current_mass - total_fuel_needed)
            total_fuel_needed += fuel
            plans.append(ManeuverPlan(
                satellite_id=sat_id,
                burn_id=burn.burn_id,
                burn_time=burn.burnTime,
                delta_v_eci=dv,
                maneuver_type="MANUAL",
                fuel_cost_kg=fuel,
            ))

        sufficient = bool(total_fuel_needed <= sat.fuel_mass)
        projected  = float(sat.total_mass - total_fuel_needed)

        if sufficient:
            existing = {m.burn_id for m in sim_state.maneuver_queue}
            for p in plans:
                if p.burn_id not in existing:
                    sim_state.maneuver_queue.append(p)

    return ManeuverResponse(
        status="SCHEDULED" if sufficient else "REJECTED",
        validation=ManeuverValidation(
            ground_station_los=bool(los),
            sufficient_fuel=sufficient,
            projected_mass_remaining_kg=round(max(projected, DRY_MASS_KG), 3),
        )
    )


# ── POST /api/simulate/step ───────────────────────────────────────────────────

@app.post("/api/simulate/step", response_model=SimStepResponse)
async def simulate_step(request: SimStepRequest):
    if request.step_seconds < 0:
        raise HTTPException(400, "step_seconds must be non-negative")
    if request.step_seconds == 0:
        return SimStepResponse(
            status="STEP_COMPLETE",
            new_timestamp=sim_state.current_time,
            collisions_detected=0,
            maneuvers_executed=0,
        )
    async with sim_state.lock:
        result = sim_state.step(float(request.step_seconds))
    return SimStepResponse(
        status="STEP_COMPLETE",
        new_timestamp=sim_state.current_time,
        collisions_detected=int(result["collisions_detected"]),
        maneuvers_executed=int(result["maneuvers_executed"]),
    )


# ── GET /api/visualization/snapshot ──────────────────────────────────────────

@app.get("/api/visualization/snapshot")
async def get_snapshot():
    return JSONResponse(content=sim_state.snapshot())


# ── GET /api/status ───────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    cdms = [
        {
            "satellite_id":    c.satellite_id,
            "debris_id":       c.debris_id,
            "tca":             c.tca.isoformat(),
            "miss_distance_km": round(float(c.miss_distance_km), 4),
            "Pc":              round(float(c.Pc), 8),
            "risk":            c.risk,
            "evasion_scheduled": bool(c.evasion_scheduled),
        }
        for c in sim_state.active_cdms
    ]
    return {
        "timestamp":                sim_state.current_time.isoformat(),
        "satellite_count":          int(len(sim_state.satellites)),
        "debris_count":             int(len(sim_state.debris)),
        "active_cdm_count":         int(len(sim_state.active_cdms)),
        "critical_cdm_count":       int(sum(1 for c in sim_state.active_cdms if c.risk == "RED")),
        "cdm_list":                 cdms[:50],
        "maneuver_queue_size":      int(len(sim_state.maneuver_queue)),
        "total_collisions":         int(len(sim_state.collision_log)),
        "total_maneuvers_executed": int(len(sim_state.maneuver_log)),
        "uptime_seconds":           round(time.time() - START_TIME, 1),
        "quantum_stats":            sim_state.quantum_stats,
    }


# ── GET /api/maneuvers ────────────────────────────────────────────────────────

@app.get("/api/maneuvers")
async def get_maneuvers():
    executed = sim_state.maneuver_log[-200:]
    pending = [
        {
            "burn_id":        m.burn_id,
            "satellite_id":   m.satellite_id,
            "burn_time":      m.burn_time.isoformat(),
            "delta_v_ms":     round(float(np.linalg.norm(m.delta_v_eci)) * 1000.0, 4),
            "maneuver_type":  m.maneuver_type,
            "executed":       bool(m.executed),
            "fuel_cost_kg":   round(float(m.fuel_cost_kg), 4),
        }
        for m in sim_state.maneuver_queue
        if not m.executed
    ]
    return {"executed": executed, "pending": pending}


# ── GET /api/quantum ──────────────────────────────────────────────────────────

@app.get("/api/quantum")
async def get_quantum_stats():
    """Quantum module statistics — tensor compression, annealing results, Pc values."""
    cdm_pc = [
        {
            "satellite_id": c.satellite_id,
            "debris_id":    c.debris_id,
            "Pc":           round(float(c.Pc), 8),
            "risk":         c.risk,
            "miss_km":      round(float(c.miss_distance_km), 4),
        }
        for c in sim_state.active_cdms
    ]

    tensor_stats = sim_state.quantum_stats.get("tensor_compression", {})
    opt_stats    = sim_state.quantum_stats.get("last_optimization", {})

    # Per-satellite orbit fidelity (quantum state overlap with nominal)
    gmst = sim_state._current_gmst()
    from .physics.probability import QuantumState, compute_state_fidelity
    fidelities = {}
    for sat in sim_state.satellites.values():
        qs_a = QuantumState.from_deterministic(sat.state, sat.id)
        qs_n = QuantumState.from_deterministic(sat.nominal_state, sat.id)
        fidelities[sat.id] = round(float(compute_state_fidelity(qs_a, qs_n)), 4)

    return {
        "tensor_network": {
            "description": "Matrix Product States compression of debris field",
            "n_debris":    int(len(sim_state.debris)),
            "effective_rank": int(tensor_stats.get("rank", 0)),
            "compression_ratio": float(tensor_stats.get("compression_ratio", 1.0)),
            "variance_explained": float(tensor_stats.get("variance_explained", 0.0)),
        },
        "quantum_annealing": {
            "description": "QUBO maneuver optimizer — Transverse Field Ising Model",
            **{k: (float(v) if isinstance(v, (np.floating, float)) else v)
               for k, v in opt_stats.items()},
        },
        "probabilistic_Pc": {
            "description": "Density matrix collision probability (Foster/Chan method)",
            "active_conjunctions": cdm_pc[:20],
        },
        "orbit_fidelity": {
            "description": "Quantum state fidelity F(actual, nominal) per satellite",
            "values": fidelities,
        },
    }


# ── GET /api/satellite/{id} ───────────────────────────────────────────────────

@app.get("/api/satellite/{sat_id}")
async def get_satellite(sat_id: str):
    sat = sim_state.satellites.get(sat_id)
    if not sat:
        raise HTTPException(404, f"Satellite {sat_id} not found")

    from .physics.propagator import eci_to_latlon
    from .physics.probability import QuantumState, compute_state_fidelity
    gmst = sim_state._current_gmst()
    lat, lon, alt = eci_to_latlon(sat.state[:3], gmst)

    qs_a = QuantumState.from_deterministic(sat.state, sat.id)
    qs_n = QuantumState.from_deterministic(sat.nominal_state, sat.id)
    fidelity = float(compute_state_fidelity(qs_a, qs_n))
    entropy  = float(qs_a.entropy())

    my_cdms = [
        {"debris_id": c.debris_id, "tca": c.tca.isoformat(),
         "miss_km": round(float(c.miss_distance_km), 4),
         "Pc": round(float(c.Pc), 8), "risk": c.risk}
        for c in sim_state.active_cdms
        if c.satellite_id == sat_id
    ]

    return {
        "id": sat.id,
        "lat": round(float(lat), 4),
        "lon": round(float(lon), 4),
        "alt_km": round(float(alt), 2),
        "state_eci": {
            "x":  round(float(sat.state[0]), 3),
            "y":  round(float(sat.state[1]), 3),
            "z":  round(float(sat.state[2]), 3),
            "vx": round(float(sat.state[3]), 5),
            "vy": round(float(sat.state[4]), 5),
            "vz": round(float(sat.state[5]), 5),
        },
        "fuel_kg":        round(float(sat.fuel_mass), 3),
        "fuel_pct":       round(float(sat.fuel_pct * 100), 1),
        "status":         sat.status,
        "total_dv_ms":    round(float(sat.total_dv_ms), 3),
        "outage_seconds": round(float(sat.outage_seconds), 1),
        "orbit_fidelity": round(fidelity, 4),
        "quantum_entropy": round(entropy, 4),
        "active_cdms":    my_cdms,
    }


# ── GET /api/groundstations ───────────────────────────────────────────────────

@app.get("/api/groundstations")
async def get_groundstations():
    return [
        {"id": gs.station_id, "name": gs.name,
         "lat": gs.lat_deg,   "lon": gs.lon_deg,
         "min_elevation": gs.min_elev_angle_deg}
        for gs in sim_state.ground_stations
    ]




# ── POST /api/reset ───────────────────────────────────────────────────────────
@app.post("/api/reset")
async def reset_simulation():
    async with sim_state.lock:
        sim_state.reset()
    return {"status": "RESET_COMPLETE", "satellites": len(sim_state.satellites)}


# ── POST /api/debug/drain_fuel ────────────────────────────────────────────────
@app.post("/api/debug/drain_fuel")
async def drain_fuel(body: dict):
    sat_id  = body.get("satelliteId", "SAT-A01")
    fuel_kg = float(body.get("fuel_kg", 2.0))
    async with sim_state.lock:
        sat = sim_state.satellites.get(sat_id)
        if not sat:
            raise HTTPException(404, f"Satellite {sat_id} not found")
        old_fuel = sat.fuel_mass
        sat.fuel_mass = max(0.0, min(fuel_kg, 50.0))
    return {
        "status": "OK", "satellite_id": sat_id,
        "fuel_was_kg": round(old_fuel, 3),
        "fuel_now_kg": round(sat.fuel_mass, 3),
        "fuel_pct": round(sat.fuel_mass / 50.0 * 100, 1),
    }


# ── POST /api/inject_threats ──────────────────────────────────────────────────
@app.post("/api/inject_threats")
async def inject_threats(body: dict, background_tasks: BackgroundTasks):
    import numpy as np
    from .physics.propagator import MU, RE
    from .simulation_state import DebrisObject
    threat_type  = body.get("threat_type", "RED").upper()
    target_count = int(body.get("target_count", 10))
    prefix       = body.get("prefix", threat_type[:3])
    async with sim_state.lock:
        sat_list = [s for s in sim_state.satellites.values()
                    if s.status not in ("EOL", "COLLISION")]
        if not sat_list:
            raise HTTPException(400, "No active satellites")
        injected = 0
        if threat_type == "RED":
            for i, sat in enumerate(sat_list[:target_count]):
                r=sat.state[:3]; v=sat.state[3:]
                r_hat=r/np.linalg.norm(r); h=np.cross(r,v)
                N_hat=h/np.linalg.norm(h); T_hat=np.cross(N_hat,r_hat)
                deb_id=f"DEB-RED-{prefix}-{i:03d}"
                sim_state.debris[deb_id]=DebrisObject(id=deb_id,state=np.concatenate([r-T_hat*1.0,v*1.001]))
                injected+=1
        elif threat_type == "YELLOW":
            for i, sat in enumerate(sat_list[:target_count]):
                r=sat.state[:3]; v=sat.state[3:]
                r_hat=r/np.linalg.norm(r)
                deb_id=f"DEB-YLW-{prefix}-{i:03d}"
                sim_state.debris[deb_id]=DebrisObject(id=deb_id,state=np.concatenate([r+r_hat*4.0,v*0.9998]))
                injected+=1
        elif threat_type == "KESSLER":
            RORB=RE+550.0
            for i in range(min(target_count,30)):
                ang=i/max(target_count,1)*2*np.pi; inc2=np.radians(85+(i%6)*5)
                r2=RORB+(i%5-2)*2.0; v2=np.sqrt(MU/r2)
                x=r2*np.cos(ang); y=r2*np.sin(ang)*np.cos(inc2); z=r2*np.sin(ang)*np.sin(inc2)
                vx=-v2*np.sin(ang); vy=v2*np.cos(ang)*np.cos(inc2); vz=v2*np.cos(ang)*np.sin(inc2)+.08
                deb_id=f"DEB-KSL-{prefix}-{i:03d}"
                sim_state.debris[deb_id]=DebrisObject(id=deb_id,state=np.array([x,y,z,vx,vy,vz])); injected+=1
            for i,sat in enumerate(sat_list[:5]):
                r=sat.state[:3]; v=sat.state[3:]
                r_hat=r/np.linalg.norm(r); h=np.cross(r,v); N_hat=h/np.linalg.norm(h); T_hat=np.cross(N_hat,r_hat)
                deb_id=f"DEB-KSL-T-{i:03d}"
                sim_state.debris[deb_id]=DebrisObject(id=deb_id,state=np.concatenate([r-T_hat*1.0,v*1.001])); injected+=1
        elif threat_type == "STRESS":
            n=max(target_count,500)
            for i in range(n):
                ang=np.random.uniform(0,2*np.pi); alt2=550+np.random.uniform(-25,25)
                r2=RE+alt2; v2=np.sqrt(MU/r2); inc2=np.radians(53+np.random.uniform(-8,8))
                x=r2*np.cos(ang); y=r2*np.sin(ang)*np.cos(inc2); z=r2*np.sin(ang)*np.sin(inc2)
                vx=-v2*np.sin(ang)*(1+np.random.uniform(-0.002,0.002))
                vy=v2*np.cos(ang)*np.cos(inc2); vz=v2*np.cos(ang)*np.sin(inc2)
                deb_id=f"DEB-STR-{i:04d}"
                sim_state.debris[deb_id]=DebrisObject(id=deb_id,state=np.array([x,y,z,vx,vy,vz])); injected+=1
            for i,sat in enumerate(sat_list[:10]):
                r=sat.state[:3]; v=sat.state[3:]
                r_hat=r/np.linalg.norm(r); h=np.cross(r,v); N_hat=h/np.linalg.norm(h); T_hat=np.cross(N_hat,r_hat)
                deb_id=f"DEB-STR-T-{i:03d}"
                sim_state.debris[deb_id]=DebrisObject(id=deb_id,state=np.concatenate([r-T_hat*1.0,v*1.001])); injected+=1
        if sim_state.debris:
            deb_arr=np.array([d.state for d in sim_state.debris.values()])
            stats=sim_state.tensor_debris.compress(deb_arr)
            sim_state.quantum_stats["tensor_compression"]=stats
    background_tasks.add_task(sim_state.run_conjunction_assessment)
    descs={"RED":"1km behind sats, v×1.001 (+7.6m/s). TCA≈2min. Triggers RED Pc≥1e-4.",
           "YELLOW":"4km radially offset, v×0.9998. TCA≈30-60min. YELLOW monitoring.",
           "KESSLER":"High-inclination 85°-110° crossing objects + 5 direct RED threats.",
           "STRESS":"500+ random debris + 10 RED targeted threats. KD-tree benchmark."}
    return {"status":"INJECTED","threat_type":threat_type,"injected_count":injected,
            "total_debris":len(sim_state.debris),"description":descs.get(threat_type,"")}

# ── GET /health ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "time": sim_state.current_time.isoformat()}
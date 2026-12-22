<div align="center">

<img src="docs/images/banner.svg" alt="VSync Aether ACM" width="100%">

# VSync Aether ACM

## ***"Fifty satellites. One dashboard. Every close approach in view."***

**An autonomous constellation manager for low Earth orbit.**<br>
It moves satellites with real orbital physics, looks 24 hours ahead for debris, estimates collision probability and plans maneuvers.

[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python: FastAPI](https://img.shields.io/badge/Python-FastAPI-009688?logo=fastapi&logoColor=white)
![physics: RK4 with J2](https://img.shields.io/badge/physics-RK4%20with%20J2-1f6feb)
![screening: KD-tree](https://img.shields.io/badge/screening-KD--tree-6f42c1)
![fleet: 50 satellites at 550 km](https://img.shields.io/badge/fleet-50%20satellites%20at%20550%20km-0a7ea4)
![awards: 2nd prize, IIT Delhi](https://img.shields.io/badge/awards-2nd%20prize%2C%20IIT%20Delhi-d4a017)

**[See it](#see-it)** · **[How it works](#how-it-works)** · **[Run it yourself](#run-it-yourself)** · **[API](#run-it-yourself)**

<table>
  <tr>
    <td align="center" width="25%"><h3>🛰️ Propagate</h3><sub>RK4 integration with Earth's J2 bulge</sub></td>
    <td align="center" width="25%"><h3>🔍 Screen</h3><sub>A KD-tree checks each time step for close approaches</sub></td>
    <td align="center" width="25%"><h3>🎲 Estimate</h3><sub>Positions as uncertainty, risk as a probability</sub></td>
    <td align="center" width="25%"><h3>🧮 Plan</h3><sub>Evasion, recovery and graveyard burns</sub></td>
  </tr>
</table>

> **The idea:** treat the fleet as one system. A quantum-inspired annealer weighs safety, fuel, uptime and cooldown for
> all threatened satellites together instead of one at a time.

*National Space Hackathon 2026*

</div>

---

## Contents

[Achievements](#achievements) · [The problem](#the-problem) · [See it](#see-it) · [How it works](#how-it-works) · [The dashboard](#the-dashboard) · [Run it yourself](#run-it-yourself) · [Repository map](#repository-map) · [What is and is not verified](#what-is-and-is-not-verified) · [Team](#team) · [What is next](#what-is-next) · [Tech stack](#tech-stack) · [Licence](#licence)

## Achievements

🥈 **2nd prize**, National Space Hackathon 2026, IIT Delhi

## The problem

> [!IMPORTANT]
> Low Earth orbit is crowded, and an operator with dozens of satellites cannot study every close approach by hand. Each unnecessary burn costs
> fuel, and every missed one could cost the satellite.

## See it

<p align="center"><a href="docs/images/dashboard.jpg"><img src="docs/images/dashboard.jpg" alt="Dashboard: 3D globe, scenario list, conjunction warnings and optimiser panel" width="100%"></a><br><sub><b>The dashboard</b> after the Critical Conjunction scenario: ten red warnings on the right, scenarios and controls on the left.</sub></p>

## How it works

```mermaid
flowchart LR
    T([Telemetry or<br/>injected debris]) --> S[Simulation state<br/>50 satellites]
    S --> P[Propagator<br/>RK4 + J2]
    P --> K[KD-tree screening<br/>24 h ahead, 2 min steps]
    K --> C[Closest approach +<br/>collision probability]
    C --> R{Risk}
    R -->|red| M[Plan evasion<br/>and recovery]
    M --> Q[Annealing<br/>optimiser]
    Q --> B([Burn queue])
    R -->|yellow| W([Monitor])
    B --> D([Dashboard])
    W --> D
```

| Stage | Detail |
|---|---|
| **Fleet** | Walker-style: 5 planes of 10 satellites, 550 km, 53° |
| **Screening** | Objects within 50 km are candidates; within 5 km they become warnings |
| **Risk** | Red at a collision probability of 1e-4, yellow at 1e-5, always red under 100 m |
| **Satellite** | 500 kg dry, 50 kg fuel, Isp 300 s, at most 15 m/s per burn, 10-minute cooldown |
| **Contact** | A burn executes only with line of sight to one of 6 ground stations |
| **End of life** | Below 5% fuel, a graveyard burn is queued |

**Ground stations:** Bengaluru, Svalbard, Goldstone, Punta Arenas, IIT Delhi and McMurdo.

### The quantum-inspired parts

| Idea | What it is here |
|---|---|
| **Probabilistic state** | Position and velocity as Gaussian uncertainty (200 m for satellites, doubled for debris) |
| **QUBO-style annealing** | Simulated annealing with an added tunnelling term, choosing *hold* or *evade* for each satellite |
| **Tensor-style compression** | A truncated SVD of the debris states |

All of it runs on an ordinary computer. No quantum hardware is involved.

## The dashboard

- 3D globe and 2D ground track
- Conjunction warnings with probability and time to closest approach
- Fuel budget, maneuver log, station-keeping, ΔV efficiency and satellite inspector tabs
- Guided scenarios: normal operations, dense debris, critical conjunction, Kessler cascade, end of life and stress test

| Control | What it does |
|---|---|
| **Step** | Moves time forward |
| **+5 RED** | Adds debris 1 km behind satellites, closest approach in about 2 minutes |
| **+10 YEL** | Adds debris 4 km away |
| **Burn** | Schedules a burn for the selected satellite |
| **EOL** | Drains its fuel to trigger end of life |
| **Reset** | Starts again |

## Run it yourself

```bash
pip install fastapi "uvicorn[standard]" numpy scipy
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**. Keep the terminal open, and press Ctrl+C to stop.

<details>
<summary><b>Docker</b></summary>

```bash
docker compose up --build
```

> [!WARNING]
> The `Dockerfile` copies only `backend/`, so the container serves the API but not the dashboard. Add `COPY frontend/ ./frontend/` to include it.

</details>

<details open>
<summary><b>API</b></summary>

| Method | Endpoint | What it does |
|---|---|---|
| POST | `/api/telemetry` | Load satellite and debris states, then assess |
| POST | `/api/simulate/step` | `{step_seconds}` moves time forward |
| POST | `/api/maneuver/schedule` | Schedule burns; checks fuel and the 15 m/s limit, and reports line of sight |
| POST | `/api/inject_threats` | `RED`, `YELLOW`, `KESSLER` or `STRESS` |
| POST | `/api/reset` | Start again |
| POST | `/api/debug/drain_fuel` | Set a satellite's fuel, for demos |
| GET | `/api/status` | Counts and current warnings |
| GET | `/api/maneuvers` | Executed and pending burns |
| GET | `/api/quantum` | Compression, annealing, probability and orbit fidelity |
| GET | `/api/visualization/snapshot` | Everything the globe draws |
| GET | `/api/satellite/{id}` | One satellite in detail |
| GET | `/api/groundstations` | Station list |
| GET | `/health` | Health check |

Interactive documentation is at `/docs`.

</details>

## Repository map

| Path | What is in it |
|---|---|
| `backend/main.py` | API and dashboard server |
| `backend/simulation_state.py` | Fleet, time stepping and assessment |
| `backend/physics/propagator.py` | RK4, J2, coordinates and debris compression |
| `backend/physics/conjunction.py` | KD-tree screening and closest approach |
| `backend/physics/probability.py` | Collision probability |
| `backend/physics/maneuver.py` | Evasion, recovery and graveyard burns |
| `backend/physics/quantum_optimizer.py` | Annealing optimiser |
| `backend/physics/ground_station.py` | Stations and line of sight |
| `frontend/index.html` | The whole dashboard |

## What is and is not verified

Checked by running the app on 22 Dec 2026:

| Piece | Status |
|---|---|
| Server, dashboard, stepping, reset | Working |
| Threat detection | Working. 10 injected RED objects gave 10 red warnings |
| Manual burns | Working when the satellite can see a ground station |
| **Automatic evasion** | **Needs tuning.** Burns are planned, but in these runs (RED and KESSLER) the optimiser chose *hold* every time, so none were queued. A probability near 1e-4 is small beside the fuel cost in its scoring |
| Collisions in those runs | None, although no evasion burn fired |
| Automated tests | None yet |
| Real satellite data | Not connected; the fleet and debris are simulated |

## Team

**Team V-Sync**, led by T Sharan and Vedanti Renghe.

## What is next

- [ ] Rebalance the optimiser so red events trigger burns
- [ ] Real orbital data (TLE)
- [ ] Learned maneuver prediction
- [ ] Several constellations together
- [ ] Distributed simulation in the cloud

## Tech stack

Python · FastAPI · NumPy · SciPy · Three.js · Docker

## Licence

[MIT](LICENSE).

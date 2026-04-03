# 🚀 VSYNC AETHER ACM  
Autonomous Constellation Manager for Space Debris Avoidance  
National Space Hackathon 2026 Submission

---

## 🌌 Overview

VSYNC AETHER ACM is an advanced Autonomous Constellation Management System designed to monitor, predict, and prevent satellite collisions in Low Earth Orbit (LEO). It is designed by V-Sync team, led by T Sharan and Vedanti Renghe.

With the increasing density of orbital debris, manual monitoring is no longer feasible. This system provides a real-time intelligent solution that:

- Tracks satellite constellations dynamically  
- Detects potential collision events (conjunctions)  
- Computes probabilistic collision risks  
- Automatically executes avoidance maneuvers  
- Maintains constellation stability and uptime  

---

## 🎯 Objectives

- Ensure zero-collision operation  
- Optimize fuel consumption (ΔV efficiency)  
- Maintain high constellation uptime  
- Enable real-time scalable computation  
- Provide intuitive visualization and control  

---

## 🧠 System Architecture

The system consists of three main components:

### 1. Physics Engine
- Orbital propagation using RK4 method  
- J2 perturbation modeling  
- Real-time satellite state updates  

### 2. Collision Detection Engine
- KD-tree based spatial filtering  
- Time-to-Closest-Approach (TCA) calculation  
- Miss distance estimation  

### 3. Optimization Engine
- Global decision-making across all satellites  
- Multi-objective optimization:
  - Minimize collision risk  
  - Minimize fuel usage  
  - Maintain orbital stability  

---

## ⚛️ Quantum-Inspired Innovations

### Probabilistic Collision Modeling
Satellite positions are treated as uncertainty distributions instead of exact points. Collision probability is computed based on distribution overlap, providing realistic risk estimation.

### Global Optimization (QUBO-inspired)
The entire constellation is optimized as a single system. Multiple maneuver combinations are evaluated simultaneously to find the most efficient global solution.

### Tensor-Based Debris Compression
Large debris datasets are compressed using structured representations inspired by tensor networks, enabling faster computation in dense environments.

---

## 🖥️ Frontend Features

- Real-time 3D globe visualization  
- Satellite orbit tracking  
- Conjunction warning system (RED / YELLOW alerts)  
- Probability of collision (Pc) and TCA display  
- Fuel usage and ΔV analytics  
- Station-keeping monitoring  
- Maneuver logs and activity tracking  

---

## 🎮 Simulation Controls

- Step: Advances simulation by selected time  
- +5 RED: Injects high-risk debris  
- +10 YEL: Injects moderate-risk debris  
- Burn: Manual maneuver trigger  
- EOL: End-of-life simulation  
- Reset: Restart simulation  

---

## 📈 Scoring Alignment

| Criteria | Implementation |
|---------|---------------|
| Safety (25%) | Probabilistic collision detection + auto avoidance |
| Fuel Efficiency (20%) | Global optimization of maneuvers |
| Uptime (15%) | Station-keeping and recovery logic |
| Algorithmic Speed (15%) | KD-tree spatial filtering |
| UI/UX (15%) | Interactive real-time dashboard |
| Code Quality (10%) | Modular backend + logging |

---

## 📁 Project Structure

vsync-acm/
│
├── backend/
│   ├── physics/
│   ├── main.py
│   ├── models.py
│   ├── simulation_state.py
│   └── requirements.txt
│
├── frontend/
│   └── index.html
│
├── Dockerfile
├── docker-compose.yml
├── README.md
└── demo/

---

## ⚙️ Running the Project

### 🟢 Method 1: Run Locally (Without Docker)

1. Open a terminal in your project folder
   cd "C:\Users\ShwethaSharan T\Desktop\MY PROJECTS\vsync-acm\acm"

2. Install dependencies (first time only)
   pip install fastapi uvicorn[standard] numpy scipy pydantic aiofiles

3. Start the server
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

4. Wait for this message
   INFO:     Application startup complete.
   INFO:     Uvicorn running on http://0.0.0.0:8000

5. Open your browser
   http://localhost:8000

That's it. The dashboard loads automatically. The server must stay running in the terminal the entire time — don't close it.

---

**To stop the server:** press `Ctrl + C` in the terminal.

---

### 🐳 Method 2: Run Using Docker

1. Build the Docker image:
   docker build -t vsync-acm .

2. Run the container:
   docker run -p 8000:8000 vsync-acm

OR using docker-compose:

   docker-compose up --build

---

## 📡 API Endpoints

- /api/status → Get current simulation state  
- /api/step → Advance simulation  
- /api/maneuver → Execute maneuver  
- /api/reset → Reset simulation  

---

## 🧾 Logging & Traceability

- All maneuvers are logged in real time  
- Events are traceable via Activity Log  
- System behavior is reproducible  

---

## 🎥 Demo

The demo video showcases:
- Collision detection  
- Autonomous avoidance  
- Fuel optimization  
- Real-time visualization  

See: /demo/demo.mp4

---

## 🔮 Future Work

- Integration with real satellite data (TLE)  
- Machine learning for predictive maneuvering  
- Multi-constellation coordination  
- Cloud-based distributed simulation  

---

## 📜 License

MIT License

---

## ⭐ Final Note

VSYNC AETHER ACM demonstrates how autonomous, intelligent systems can enable safe, efficient, and scalable satellite operations in increasingly crowded orbital environments.
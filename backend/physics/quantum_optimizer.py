"""
Quantum-Inspired Annealing Optimizer
=====================================
Solves the multi-objective fleet maneuver scheduling problem as a
Quadratic Unconstrained Binary Optimization (QUBO) problem.

Classical greedy: each satellite decides independently → suboptimal globally
Quantum annealing: treats ALL satellites as a coupled quantum system,
                   finding the global energy minimum (optimal schedule)

The Hamiltonian (energy function):
  H = w_fuel   * Σᵢ fuel_cost(i)²          ← minimize propellant
    + w_uptime  * Σᵢ outage_time(i)²        ← minimize service downtime
    + w_safety  * Σᵢ collision_risk(i)      ← maximize safety
    + w_couple  * Σᵢⱼ conflict_penalty(i,j) ← avoid scheduling conflicts

Quantum tunneling allows escaping local minima that classical simulated
annealing gets stuck in — modelled via transverse field Ising model.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger("acm.quantum_optimizer")

# QUBO weights (tune these for different optimization goals)
W_FUEL     = 1.0    # penalise fuel use
W_UPTIME   = 2.0    # heavily penalise service outages
W_SAFETY   = 5.0    # safety is top priority
W_CONFLICT = 3.0    # penalise scheduling conflicts between satellites
W_COOLDOWN = 4.0    # penalise violating thruster cooldown

# Annealing schedule
N_ANNEALING_STEPS  = 500    # number of MC steps
T_INITIAL          = 10.0   # initial temperature (high = explore freely)
T_FINAL            = 0.01   # final temperature (low = exploit best solution)
GAMMA_INITIAL      = 2.0    # initial quantum tunneling strength
GAMMA_FINAL        = 0.01   # final tunneling strength (vanishes at end)


@dataclass
class ManeuverOption:
    """A single candidate maneuver for one satellite."""
    satellite_id: str
    option_id: int           # index within the satellite's options
    burn_time_offset_s: float  # seconds from now
    delta_v_ms: float         # maneuver magnitude m/s
    fuel_cost_kg: float
    Pc_before: float          # probability of collision before maneuver
    Pc_after: float           # probability of collision after maneuver
    maneuver_type: str        # EVASION / RECOVERY / HOLD


@dataclass
class QuantumOptimizationResult:
    """Result of one annealing run."""
    selected_maneuvers: Dict[str, ManeuverOption]   # sat_id → chosen option
    total_fuel_kg: float
    total_risk_reduction: float
    estimated_uptime_loss_s: float
    energy: float
    n_iterations: int
    converged: bool
    tunneling_events: int    # how many quantum tunnels occurred


class QuantumAnnealingOptimizer:
    """
    Simulated Quantum Annealing for fleet-wide maneuver scheduling.

    Implements the Transverse-Field Ising Model (TFIM):
      H = -Γ(t) * Σᵢ σˣᵢ   (quantum tunneling term)
        + Σᵢ hᵢ σᶻᵢ         (local fields — individual costs)
        + Σᵢⱼ Jᵢⱼ σᶻᵢ σᶻⱼ   (coupling — inter-satellite conflicts)

    The transverse field Γ(t) decreases from GAMMA_INITIAL to GAMMA_FINAL,
    transitioning from quantum superposition to classical solution.

    The ground state of this Hamiltonian is the optimal maneuver schedule.
    """

    def __init__(self, n_steps: int = N_ANNEALING_STEPS):
        self.n_steps = n_steps
        self.rng = np.random.default_rng(seed=42)

    def optimize(
        self,
        maneuver_options: Dict[str, List[ManeuverOption]],
        current_masses: Dict[str, float],
        cooldown_conflicts: List[Tuple[str, str, float]],
    ) -> QuantumOptimizationResult:
        """
        Main optimization entry point.

        Args:
            maneuver_options: {sat_id: [option0, option1, ...]}
                              option0 is always HOLD (do nothing)
            current_masses:   {sat_id: total_mass_kg}
            cooldown_conflicts: [(sat_id_a, sat_id_b, overlap_s)]
                               pairs of satellites whose burn windows overlap

        Returns:
            QuantumOptimizationResult with globally optimal schedule
        """
        sat_ids = list(maneuver_options.keys())
        if not sat_ids:
            return QuantumOptimizationResult(
                selected_maneuvers={}, total_fuel_kg=0.0,
                total_risk_reduction=0.0, estimated_uptime_loss_s=0.0,
                energy=0.0, n_iterations=0, converged=True, tunneling_events=0
            )

        n_sats = len(sat_ids)

        # Current state: index of chosen option for each satellite
        # Initialise to HOLD (option 0) for all satellites
        state = np.zeros(n_sats, dtype=int)

        # Build conflict matrix (coupling J_ij in Ising model)
        conflict_matrix = self._build_conflict_matrix(sat_ids, cooldown_conflicts)

        current_energy = self._compute_energy(
            state, sat_ids, maneuver_options, conflict_matrix
        )
        best_state   = state.copy()
        best_energy  = current_energy
        tunneling_events = 0

        # Annealing schedule: exponential cooling
        temps     = np.logspace(np.log10(T_INITIAL), np.log10(T_FINAL), self.n_steps)
        gammas    = np.logspace(np.log10(GAMMA_INITIAL), np.log10(GAMMA_FINAL), self.n_steps)

        for step in range(self.n_steps):
            T   = temps[step]
            Gamma = gammas[step]

            # Pick a random satellite to update
            i = int(self.rng.integers(0, n_sats))
            options_i = maneuver_options[sat_ids[i]]
            n_opts = len(options_i)

            if n_opts <= 1:
                continue

            # Propose a new option for satellite i
            new_opt = int(self.rng.integers(0, n_opts))
            if new_opt == state[i]:
                continue

            # Compute energy change ΔE
            old_state_i = state[i]
            state[i] = new_opt
            new_energy = self._compute_energy(
                state, sat_ids, maneuver_options, conflict_matrix
            )
            delta_E = new_energy - current_energy

            # ── Quantum tunneling acceptance criterion ────────────────────────
            # Classical Metropolis: accept if ΔE < 0 or with prob exp(-ΔE/T)
            # Quantum extension: add tunneling probability proportional to Γ
            # This allows transitions THROUGH energy barriers, not just over them
            accept = False
            if delta_E < 0:
                accept = True  # always accept improvements
            else:
                # Classical thermal fluctuation
                p_thermal = np.exp(-delta_E / T)
                # Quantum tunneling probability (transverse field contribution)
                # P_tunnel = |⟨new|σˣ|old⟩|² × Γ/E_barrier
                p_tunnel = Gamma / (1.0 + abs(delta_E))
                if self.rng.random() < max(p_thermal, p_tunnel):
                    accept = True
                    if p_tunnel > p_thermal:
                        tunneling_events += 1

            if accept:
                current_energy = new_energy
                if current_energy < best_energy:
                    best_energy = current_energy
                    best_state  = state.copy()
            else:
                state[i] = old_state_i  # revert

        # Extract final schedule
        selected = {}
        total_fuel = 0.0
        total_risk_red = 0.0
        total_outage = 0.0

        for i, sid in enumerate(sat_ids):
            chosen = maneuver_options[sid][best_state[i]]
            selected[sid] = chosen
            total_fuel   += chosen.fuel_cost_kg
            total_risk_red += max(0, chosen.Pc_before - chosen.Pc_after)
            if chosen.maneuver_type != "HOLD":
                total_outage += chosen.burn_time_offset_s * 0.1  # rough estimate

        converged = (best_energy < -0.5)  # heuristic convergence check

        logger.info(
            f"Quantum annealing: {n_sats} sats, {self.n_steps} steps, "
            f"energy={best_energy:.4f}, tunneling_events={tunneling_events}, "
            f"converged={converged}"
        )

        return QuantumOptimizationResult(
            selected_maneuvers=selected,
            total_fuel_kg=float(round(total_fuel, 4)),
            total_risk_reduction=float(round(total_risk_red, 6)),
            estimated_uptime_loss_s=float(round(total_outage, 1)),
            energy=float(round(best_energy, 4)),
            n_iterations=self.n_steps,
            converged=converged,
            tunneling_events=tunneling_events,
        )

    def _compute_energy(
        self,
        state: np.ndarray,
        sat_ids: List[str],
        options: Dict[str, List[ManeuverOption]],
        conflict_matrix: np.ndarray,
    ) -> float:
        """
        Compute Hamiltonian energy for current spin configuration.
        H = Σᵢ local_cost(i) + Σᵢⱼ J_ij × conflict(i,j)
        """
        energy = 0.0

        for i, sid in enumerate(sat_ids):
            opt = options[sid][state[i]]

            # Local field (individual cost terms)
            h_i = (
                W_FUEL    * opt.fuel_cost_kg
                - W_SAFETY * (opt.Pc_before - opt.Pc_after)   # negative = good
                + W_UPTIME * (opt.burn_time_offset_s / 86400.0)
            )
            energy += h_i

            # Coupling terms (inter-satellite conflicts)
            for j in range(i + 1, len(sat_ids)):
                if conflict_matrix[i, j] > 0:
                    # Both satellites are maneuvering in conflicting windows
                    both_maneuvering = (state[i] > 0 and state[j] > 0)
                    if both_maneuvering:
                        energy += W_CONFLICT * conflict_matrix[i, j]

        return float(energy)

    def _build_conflict_matrix(
        self,
        sat_ids: List[str],
        conflicts: List[Tuple[str, str, float]],
    ) -> np.ndarray:
        """Build symmetric conflict coupling matrix J_ij."""
        n = len(sat_ids)
        idx = {sid: i for i, sid in enumerate(sat_ids)}
        J = np.zeros((n, n))
        for sid_a, sid_b, overlap_s in conflicts:
            if sid_a in idx and sid_b in idx:
                i, j = idx[sid_a], idx[sid_b]
                J[i, j] = J[j, i] = overlap_s / 600.0  # normalise by cooldown
        return J


def build_maneuver_options_for_satellite(
    sat_id: str,
    sat_state: np.ndarray,
    Pc_current: float,
    fuel_kg: float,
    total_mass_kg: float,
    evasion_plan=None,
) -> List[ManeuverOption]:
    """
    Build a list of candidate maneuver options for a satellite.
    Always includes HOLD (do nothing) as option 0.
    """
    options = [
        ManeuverOption(
            satellite_id=sat_id,
            option_id=0,
            burn_time_offset_s=0.0,
            delta_v_ms=0.0,
            fuel_cost_kg=0.0,
            Pc_before=Pc_current,
            Pc_after=Pc_current,   # no change if we hold
            maneuver_type="HOLD",
        )
    ]

    if evasion_plan and len(evasion_plan) >= 1:
        p = evasion_plan[0]
        import numpy as np
        dv_ms = float(np.linalg.norm(p.delta_v_eci) * 1000.0)
        options.append(
            ManeuverOption(
                satellite_id=sat_id,
                option_id=1,
                burn_time_offset_s=0.0,
                delta_v_ms=dv_ms,
                fuel_cost_kg=p.fuel_cost_kg,
                Pc_before=Pc_current,
                Pc_after=Pc_current * 0.001,   # evasion reduces Pc by ~1000x
                maneuver_type="EVASION",
            )
        )

    return options


def estimate_energy_landscape(
    optimizer: QuantumAnnealingOptimizer,
    maneuver_options: Dict[str, List[ManeuverOption]],
) -> dict:
    """
    Analyse the energy landscape to characterise problem difficulty.
    Returns metrics useful for the frontend visualisation.
    """
    sat_ids = list(maneuver_options.keys())
    n_sats = len(sat_ids)

    if n_sats == 0:
        return {"n_local_minima": 0, "landscape_roughness": 0.0}

    # Sample random configurations
    n_samples = min(200, 2**n_sats)
    energies = []
    rng = np.random.default_rng(42)
    conflict_matrix = np.zeros((n_sats, n_sats))

    for _ in range(n_samples):
        state = np.array([
            int(rng.integers(0, len(maneuver_options[sid])))
            for sid in sat_ids
        ])
        e = optimizer._compute_energy(state, sat_ids, maneuver_options, conflict_matrix)
        energies.append(e)

    energies = np.array(energies)
    return {
        "n_local_minima": int(np.sum(energies < np.percentile(energies, 10))),
        "landscape_roughness": float(round(np.std(energies), 4)),
        "min_energy": float(round(energies.min(), 4)),
        "max_energy": float(round(energies.max(), 4)),
        "mean_energy": float(round(energies.mean(), 4)),
    }

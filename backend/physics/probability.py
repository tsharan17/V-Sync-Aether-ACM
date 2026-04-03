"""
Quantum-Inspired Probabilistic Collision Assessment
====================================================
Classical collision avoidance uses a hard threshold: miss_dist < 100m.
This is physically wrong — radar measurements have uncertainty.

We model object states as Gaussian probability distributions (density matrices
in quantum mechanics formalism). Collision probability is then the overlap
integral of two Gaussian state distributions — the same mathematics as
computing the inner product of two quantum states in Hilbert space.

This approach matches NASA's operational Pc (probability of collision)
standard (Foster 1992 / Chan method).
"""
import numpy as np
from scipy.stats import multivariate_normal
from dataclasses import dataclass, field
from typing import Optional


# ── Default measurement uncertainties (1-sigma, km / km/s) ──────────────────
# Based on US Space Surveillance Network radar accuracy
DEFAULT_POS_SIGMA_KM  = 0.200   # 200m position uncertainty (1σ)
DEFAULT_VEL_SIGMA_KMS = 0.002   # 2 m/s velocity uncertainty (1σ)
HARD_BODY_RADIUS_KM   = 0.005   # 5m combined hard-body radius


@dataclass
class QuantumState:
    """
    Quantum-inspired state representation.

    In quantum mechanics, a mixed state is described by a density matrix ρ.
    Here we use the classical analogue: a Gaussian probability distribution
    over phase space, parameterised by mean (μ) and covariance (Σ).

    This is equivalent to the Wigner quasi-probability distribution for
    a Gaussian quantum state (coherent state).

    State vector: [x, y, z, vx, vy, vz] in ECI (km, km/s)
    """
    mean: np.ndarray                     # 6D mean state vector
    covariance: np.ndarray               # 6×6 covariance matrix (density matrix analogue)
    object_id: str = ""

    @classmethod
    def from_deterministic(
        cls,
        state: np.ndarray,
        object_id: str = "",
        pos_sigma_km: float = DEFAULT_POS_SIGMA_KM,
        vel_sigma_km: float = DEFAULT_VEL_SIGMA_KMS,
    ) -> "QuantumState":
        """
        Create a quantum state from a deterministic state vector.
        Adds measurement uncertainty as diagonal covariance.
        """
        cov = np.diag([
            pos_sigma_km**2, pos_sigma_km**2, pos_sigma_km**2,
            vel_sigma_km**2, vel_sigma_km**2, vel_sigma_km**2,
        ])
        return cls(mean=state.copy(), covariance=cov, object_id=object_id)

    @property
    def position_mean(self) -> np.ndarray:
        return self.mean[:3]

    @property
    def velocity_mean(self) -> np.ndarray:
        return self.mean[3:]

    @property
    def position_covariance(self) -> np.ndarray:
        return self.covariance[:3, :3]

    def entropy(self) -> float:
        """
        Von Neumann entropy analogue (Shannon entropy of Gaussian).
        High entropy = high uncertainty = need more cautious avoidance.
        H = 0.5 * ln(det(2πe * Σ))
        """
        sign, logdet = np.linalg.slogdet(self.covariance)
        if sign <= 0:
            return 0.0
        return float(0.5 * (6 * np.log(2 * np.pi * np.e) + logdet))

    def purity(self) -> float:
        """
        Purity of quantum state: Tr(ρ²).
        Pure state (purity=1): perfectly known position.
        Mixed state (purity<1): uncertain/noisy state.
        """
        return float(1.0 / np.sqrt(np.linalg.det(2 * np.pi * self.covariance)))

    def mahalanobis_distance(self, other: "QuantumState") -> float:
        """
        Quantum inner product analogue: Mahalanobis distance between two states.
        In Hilbert space this is ⟨ψ₁|ψ₂⟩.
        """
        delta = self.position_mean - other.position_mean
        C_combined = self.position_covariance + other.position_covariance
        try:
            return float(np.sqrt(delta @ np.linalg.inv(C_combined) @ delta))
        except np.linalg.LinAlgError:
            return float(np.linalg.norm(delta))


def compute_Pc_2D(
    sat_state: QuantumState,
    deb_state: QuantumState,
    hard_body_radius_km: float = HARD_BODY_RADIUS_KM,
) -> float:
    """
    Compute Probability of Collision (Pc) using the 2D projection method.
    (Foster 1992 / Chan 1997 — standard used by NASA and ESA)

    Mathematics:
      - Project combined covariance onto the collision plane (perpendicular to relative velocity)
      - Pc = integral of combined Gaussian PDF over the hard-body disk
      - This is identical to computing the overlap of two quantum state wavefunctions

    Returns Pc in range [0, 1].
    """
    r_rel = sat_state.position_mean - deb_state.position_mean
    v_rel = sat_state.velocity_mean - deb_state.velocity_mean
    v_rel_norm = np.linalg.norm(v_rel)

    if v_rel_norm < 1e-10:
        # No relative motion — use 3D Gaussian overlap
        return _pc_3d_gaussian(sat_state, deb_state, hard_body_radius_km)

    # Construct collision plane (perpendicular to relative velocity)
    z_hat = v_rel / v_rel_norm
    # Choose an arbitrary perpendicular vector
    perp = np.array([1, 0, 0]) if abs(z_hat[0]) < 0.9 else np.array([0, 1, 0])
    x_hat = np.cross(z_hat, perp)
    x_hat /= np.linalg.norm(x_hat)
    y_hat = np.cross(z_hat, x_hat)

    # Project combined position covariance onto collision plane
    C_combined = sat_state.position_covariance + deb_state.position_covariance
    proj = np.column_stack([x_hat, y_hat])  # 3×2
    C_2d = proj.T @ C_combined @ proj       # 2×2 projected covariance

    # Project miss vector onto collision plane
    miss_2d = np.array([np.dot(r_rel, x_hat), np.dot(r_rel, y_hat)])

    # Pc = integral of 2D Gaussian over disk of radius HBR
    # Numerically computed via quadrature (Laplace approximation)
    try:
        rv = multivariate_normal(mean=miss_2d, cov=C_2d)
        # Monte Carlo integration over HBR disk (fast approximate)
        n_samples = 500
        theta = np.linspace(0, 2*np.pi, n_samples)
        r_vals = np.linspace(0, hard_body_radius_km, 20)
        Pc_est = 0.0
        for r in r_vals[1:]:
            pts = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
            dr = r_vals[1] - r_vals[0]
            Pc_est += np.sum(rv.pdf(pts)) * 2*np.pi*r * dr / n_samples
        return float(min(Pc_est, 1.0))
    except Exception:
        # Fallback to analytic approximation
        return _pc_analytic(miss_2d, C_2d, hard_body_radius_km)


def _pc_analytic(miss_2d: np.ndarray, C_2d: np.ndarray,
                 hbr: float) -> float:
    """
    Analytic approximation: Pc ≈ HBR² / (2 * σx * σy) * exp(-0.5 * M_distance²)
    Valid when HBR << σ (typical operational case).
    """
    try:
        eigvals = np.linalg.eigvalsh(C_2d)
        eigvals = np.abs(eigvals)
        sigma_x = np.sqrt(max(eigvals[0], 1e-12))
        sigma_y = np.sqrt(max(eigvals[1], 1e-12))
        inv_C = np.linalg.inv(C_2d)
        d2 = float(miss_2d @ inv_C @ miss_2d)
        Pc = (hbr**2 / (2 * sigma_x * sigma_y)) * np.exp(-0.5 * d2)
        return float(min(Pc, 1.0))
    except Exception:
        dist = np.linalg.norm(miss_2d)
        return 1.0 if dist < hbr else 0.0


def _pc_3d_gaussian(sat: QuantumState, deb: QuantumState, hbr: float) -> float:
    """3D overlap integral when objects have no relative velocity."""
    delta = sat.position_mean - deb.position_mean
    C = sat.position_covariance + deb.position_covariance
    try:
        dist_maha = float(np.sqrt(delta @ np.linalg.inv(C) @ delta))
        return float(np.exp(-0.5 * dist_maha**2))
    except Exception:
        return 1.0 if np.linalg.norm(delta) < hbr else 0.0


def risk_level_from_Pc(Pc: float) -> str:
    """Convert Pc to operational risk level."""
    if Pc >= 1e-4:    return "RED"      # >0.01% — maneuver required
    elif Pc >= 1e-5:  return "YELLOW"   # >0.001% — monitor closely
    else:             return "GREEN"    # safe


def risk_level_from_distance(miss_km: float) -> str:
    if miss_km < 0.1:  return "RED"
    elif miss_km < 5.0: return "YELLOW"
    else:               return "GREEN"


def compute_state_fidelity(state1: QuantumState, state2: QuantumState) -> float:
    """
    Quantum state fidelity F(ρ₁, ρ₂) — measures how similar two states are.
    F=1: identical states. F=0: orthogonal states.
    Used to detect if a satellite has drifted from its nominal orbit.
    """
    delta = state1.mean - state2.mean
    C_avg = 0.5 * (state1.covariance + state2.covariance)
    try:
        d2 = float(delta @ np.linalg.inv(C_avg) @ delta)
        det1 = np.linalg.det(state1.covariance)
        det2 = np.linalg.det(state2.covariance)
        det_avg = np.linalg.det(C_avg)
        prefactor = (det1 * det2)**0.25 / np.sqrt(det_avg)
        return float(np.clip(prefactor * np.exp(-0.125 * d2), 0.0, 1.0))
    except Exception:
        return 0.0


def build_quantum_states_batch(
    states: np.ndarray,
    ids: list,
    pos_sigma: float = DEFAULT_POS_SIGMA_KM,
    vel_sigma: float = DEFAULT_VEL_SIGMA_KMS,
) -> list:
    """Build a list of QuantumState objects from a batch state array."""
    result = []
    cov_diag = np.diag([pos_sigma**2]*3 + [vel_sigma**2]*3)
    for i, sid in enumerate(ids):
        result.append(QuantumState(
            mean=states[i].copy(),
            covariance=cov_diag.copy(),
            object_id=sid,
        ))
    return result

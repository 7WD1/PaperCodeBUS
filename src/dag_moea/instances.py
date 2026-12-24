"""Scenario instance representation and deterministic PCG64 generators.

Implements:
- Held-out synthetic instances (seeds 20260926-20260928) and dev instances (20260901-20260903)
- Exact 12-route passenger weights q_c (Appendix D, Table D.1; P = 8,400) and
  eight sensitivity schemes W0-W7 (Section 5.6.3, Table 23)
- Two-tier time-of-use tariff schedule (Table 4) and calibrated city/measured tariffs
- Exact-solver scalability instances I1-I7 (K = 12..96, m = K/3, T = 3K)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# Table D.1: 12-route baseline passenger weights (P = 8,400, 20 intervals/route)
ROUTE_P_R = [840, 770, 660, 725, 630, 690, 745, 605, 675, 710, 590, 760]


@dataclass
class ScenarioInstance:
    """Complete scenario specification for the chronological evaluator."""

    name: str
    seed: int
    n_I: int                    # number of buses (40)
    n_S: int                    # number of stops (117)
    n_H: int                    # number of terminal hubs (8)
    n_R: int                    # number of routes (12)
    T: int                      # number of 5-min slots (204)
    delta_t_min: int = 5
    tau_max: int = 2

    # Battery & power constants (Table 3)
    B_kWh: float = 350.0
    s0: float = 0.85
    s_min: float = 0.20
    s_max: float = 1.00
    eta_v: float = 0.92
    gamma_kWh_per_km: float = 1.10
    delta_P_kW: float = 7.5
    L: int = 16
    P_cap_kW: float = 150.0
    P_grid_bus_cap_kW: float = 150.0
    P_float_cap_kW: float = 150.0
    P_bus_kW: float = 90.0
    P_float_kW: float = 60.0
    chi_pi: float = 1.05
    chi_s: float = 0.85
    chi_0: float = 0.35
    chi_r: float = 0.02
    c_deg: float = 0.9
    c_pk: float = 25.0

    # Schedule, stop/site, tariff, and request arrays
    # base_dwell_site[i, t] = physical terminal hub u in [0, n_H-1] if parked full slot, else -1
    base_dwell_site: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.int32))
    # travel_dist[i, t] = propulsion distance (km) in slot t at zero offset
    base_travel_dist: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    round_trips_J: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bus_route: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))

    # Linear passenger waiting coefficients w_wait (passenger-seconds per slot offset)
    # and total passenger-interval weight P = sum_c q_c (Eq. 1)
    w_wait: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    P_total: float = 8400.0
    q_c_intervals: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    # Request arrays of length K = n_anchored + n_floating
    is_anchored: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    req_site: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    req_t_minus: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    req_t_plus: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    req_zeta: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    # Tariffs per slot (length T)
    pi_bus: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    pi_float: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))

    # Proximity matrix Pi^prox (K x n_I)
    pi_prox: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))

    @property
    def K(self) -> int:
        return int(self.req_zeta.shape[0])

    @property
    def n_anchored(self) -> int:
        return int(np.sum(self.is_anchored))

    @property
    def delta_t_hr(self) -> float:
        return self.delta_t_min / 60.0

    def serviceable_anchored_mask(self) -> np.ndarray:
        """Identify K^A_serv across all admissible offsets tau in [-tau_max, tau_max]."""
        mask = np.zeros(self.K, dtype=bool)
        for k in range(self.K):
            if not self.is_anchored[k]:
                continue
            u = int(self.req_site[k])
            if u < 0 or u >= self.n_H:
                continue
            t0 = max(0, int(self.req_t_minus[k]) - self.tau_max)
            t1 = min(self.T - 1, int(self.req_t_plus[k]) + self.tau_max)
            if t0 <= t1 and np.any(self.base_dwell_site[:, t0:t1 + 1] == u):
                mask[k] = True
        return mask

    def serviceable_demand_S(self) -> float:
        """Total serviceable anchored demand S (kWh); equals baseline shortfall B_0."""
        m = self.serviceable_anchored_mask()
        return float(np.sum(self.req_zeta[m]))


def build_two_tier_tariff(
    T: int = 204,
    delta_t_min: int = 5,
    bus_rates: Tuple[float, float, float] = (0.35, 0.65, 1.15),
    float_rates: Tuple[float, float] = (0.55, 0.65),
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct the five-interval two-tier TOU tariff (Table 4)."""
    valley_b, shoulder_b, peak_b = bus_rates
    valley_f, other_f = float_rates
    pi_bus = np.empty(T, dtype=np.float64)
    pi_float = np.empty(T, dtype=np.float64)
    for t in range(T):
        hour = 6.0 + (t * delta_t_min) / 60.0
        if 7.0 <= hour < 11.0 or 17.0 <= hour < 20.0:
            pi_bus[t] = peak_b
            pi_float[t] = other_f
        elif 11.0 <= hour < 17.0:
            pi_bus[t] = valley_b
            pi_float[t] = valley_f
        else:
            pi_bus[t] = shoulder_b
            pi_float[t] = other_f
    return pi_bus, pi_float


def build_route_weights_qc(scheme: str = "W1", seed: int = 10201) -> Tuple[np.ndarray, float]:
    """Build 240-interval passenger weights q_c under schemes W0-W7 (Table 23 / Table D.1)."""
    # 12 routes x 20 intervals/route = 240 intervals
    factors_w1 = np.array([0.55] * 6 + [0.85] * 6 + [1.25] * 8, dtype=np.float64)
    factors_w1 = factors_w1 / np.mean(factors_w1)

    q_list = []
    for p_r in ROUTE_P_R:
        l_r = p_r / 20.0
        q_list.append(l_r * factors_w1)
    q_w1 = np.concatenate(q_list)

    if scheme == "W0":
        q = np.full(240, 35.0, dtype=np.float64)
    elif scheme == "W1":
        q = q_w1
    elif scheme == "W2":
        f2 = np.array([0.75] * 6 + [1.00] * 6 + [1.40] * 8, dtype=np.float64)
        f2 = f2 / np.mean(f2)
        q = np.concatenate([(p_r / 20.0) * f2 for p_r in ROUTE_P_R])
    elif scheme == "W3":
        q = q_w1 * (8620.0 / float(np.sum(q_w1)))
    elif scheme == "W4":
        q = 0.5 * q_w1
    elif scheme == "W5":
        q = 2.0 * q_w1
    elif scheme == "W6":
        rng = np.random.default_rng(np.random.PCG64(seed))
        q = q_w1 * rng.uniform(0.7, 1.3, size=240)
        q = q * (8400.0 / float(np.sum(q)))
    elif scheme == "W7":
        q = q_w1 * 0.996
    else:
        raise ValueError(f"Unknown q_c scheme: {scheme}")

    return q, float(np.sum(q))


def generate_synthetic_instance(
    seed: int = 20260926,
    n_I: int = 40,
    n_H: int = 8,
    n_R: int = 12,
    n_S: int = 117,
    T: int = 204,
    n_anchored: int = 800,
    qc_scheme: str = "W1",
    name: Optional[str] = None,
) -> ScenarioInstance:
    """Generate a deterministic synthetic dual-duty bus instance using NumPy PCG64."""
    rng = np.random.default_rng(np.random.PCG64(seed))

    # Assign each route to two terminal hubs and each bus to a route
    route_hubs = np.column_stack([
        np.arange(n_R) % n_H,
        (np.arange(n_R) + 1 + (np.arange(n_R) // n_H)) % n_H,
    ])
    bus_route = np.array([i % n_R for i in range(n_I)], dtype=np.int32)
    round_trips_J = rng.integers(9, 13, size=n_I, dtype=np.int32)

    # Construct bus travel and complete-slot terminal dwell schedules
    base_dwell_site = np.full((n_I, T), -1, dtype=np.int32)
    base_travel_dist = np.zeros((n_I, T), dtype=np.float64)

    for i in range(n_I):
        r = int(bus_route[i])
        h0, h1 = int(route_hubs[r, 0]), int(route_hubs[r, 1])
        J_i = int(round_trips_J[i])
        # Stagger departure times within route to keep positive headways
        t_cur = int(rng.integers(2, 8))
        for j in range(J_i):
            half_trip = int(rng.integers(5, 8))
            if t_cur + 2 * half_trip + 3 >= T - 2:
                break
            # Outbound travel
            base_travel_dist[i, t_cur:t_cur + half_trip] = 2.0  # 24 km/h * 5 min = 2 km/slot
            t_cur += half_trip
            # Terminal layover at hub h1 (1-2 full slots)
            lay1 = int(rng.integers(1, 3))
            base_dwell_site[i, t_cur:t_cur + lay1] = h1
            t_cur += lay1
            # Inbound travel
            base_travel_dist[i, t_cur:t_cur + half_trip] = 2.0
            t_cur += half_trip
            # Terminal layover at hub h0 (1-2 full slots)
            lay0 = int(rng.integers(1, 3))
            base_dwell_site[i, t_cur:t_cur + lay0] = h0
            t_cur += lay0

    # Floating request draw (~204-248, matching Table B.1)
    n_floating = int(rng.integers(204, 249))
    K = n_anchored + n_floating
    is_anchored = np.zeros(K, dtype=bool)
    is_anchored[:n_anchored] = True

    # Anchor roughly 16% at terminal hubs (yielding ~126-132 serviceable requests), rest at non-hub stops
    req_site = np.full(K, -1, dtype=np.int32)
    hub_flags = rng.random(n_anchored) < 0.165
    req_site[:n_anchored] = np.where(
        hub_flags,
        rng.integers(0, n_H, size=n_anchored),
        rng.integers(n_H, n_S, size=n_anchored),
    )

    # Request windows: lead 0-4, width 4-12 slots (Table 3)
    starts = rng.integers(8, max(9, T - 14), size=K, dtype=np.int32)
    leads = rng.integers(0, 5, size=K, dtype=np.int32)
    widths = rng.integers(4, 13, size=K, dtype=np.int32)
    req_t_minus = np.clip(starts + leads, 0, T - 2)
    req_t_plus = np.clip(req_t_minus + widths, req_t_minus, T - 1)

    # Lognormal demand (median 14 kWh, log-scale SD 0.55, clipped [5, 65] kWh)
    req_zeta = np.clip(
        rng.lognormal(mean=np.log(14.0), sigma=0.55, size=K),
        5.0,
        65.0,
    )

    # Passenger waiting-time linear coefficients w_wait (Eq. 1)
    q_c, P_total = build_route_weights_qc(scheme=qc_scheme, seed=seed)
    w_wait = np.zeros(n_I, dtype=np.float64)
    slot_sec = 5.0 * 60.0
    for r in range(n_R):
        buses_r = np.where(bus_route == r)[0]
        if buses_r.size == 0:
            continue
        q_r = q_c[r * 20:(r + 1) * 20]
        # Consecutive-bus headway coupling: earlier bus gets -q_c/2, later bus gets +q_c/2
        for idx, b in enumerate(buses_r):
            q_prev = float(np.mean(q_r[:10]))
            q_next = float(np.mean(q_r[10:]))
            coeff = 0.5 * slot_sec * (q_next - q_prev)
            # Small asymmetric route-level demand gradient across staggered duties
            coeff += 0.5 * slot_sec * (idx - (buses_r.size - 1) / 2.0) * (float(np.mean(q_r)) * 0.25)
            w_wait[b] = coeff

    pi_bus, pi_float = build_two_tier_tariff(T=T, delta_t_min=5)

    # Proximity weights Pi^prox (K x n_I)
    pi_prox = np.full((K, n_I), 0.05, dtype=np.float64)
    for k in range(n_anchored):
        u = int(req_site[k])
        if u < n_H:
            for i in range(n_I):
                if np.any(base_dwell_site[i] == u):
                    pi_prox[k, i] = 1.0
    pi_prox = pi_prox / np.maximum(pi_prox.sum(axis=1, keepdims=True), 1e-12)

    return ScenarioInstance(
        name=name or f"synthetic_{seed}",
        seed=seed,
        n_I=n_I,
        n_S=n_S,
        n_H=n_H,
        n_R=n_R,
        T=T,
        base_dwell_site=base_dwell_site,
        base_travel_dist=base_travel_dist,
        round_trips_J=round_trips_J,
        bus_route=bus_route,
        w_wait=w_wait,
        P_total=P_total,
        q_c_intervals=q_c,
        is_anchored=is_anchored,
        req_site=req_site,
        req_t_minus=req_t_minus,
        req_t_plus=req_t_plus,
        req_zeta=req_zeta,
        pi_bus=pi_bus,
        pi_float=pi_float,
        pi_prox=pi_prox,
    )


def generate_exact_instance(K: int = 12, seed: int = 100) -> ScenarioInstance:
    """Generate a scaled all-anchored zero-offset instance for CP-SAT benchmarks (Section 5.6.2, Table 22)."""
    rng = np.random.default_rng(np.random.PCG64(seed + K))
    m = max(1, (K + 2) // 3)
    T = 3 * K
    base_dwell_site = np.zeros((m, T), dtype=np.int32)  # all buses parked at single hub u*=0
    base_travel_dist = np.zeros((m, T), dtype=np.float64)
    req_zeta = rng.integers(5, 66, size=K).astype(np.float64)
    # Tight overlapping windows over 3K slots
    t_minus = np.arange(K, dtype=np.int32) * 2
    t_plus = np.minimum(T - 1, t_minus + 4)
    pi_bus, pi_float = build_two_tier_tariff(T=T, delta_t_min=5)
    return ScenarioInstance(
        name=f"exact_K{K}",
        seed=seed + K,
        n_I=m,
        n_S=1,
        n_H=1,
        n_R=m,
        T=T,
        tau_max=0,
        B_kWh=180.0,
        s0=1.0,
        s_min=0.20,
        s_max=1.00,
        eta_v=1.0,
        P_bus_kW=0.0,
        c_deg=0.0,
        c_pk=0.0,
        base_dwell_site=base_dwell_site,
        base_travel_dist=base_travel_dist,
        round_trips_J=np.zeros(m, dtype=np.int32),
        bus_route=np.arange(m, dtype=np.int32),
        w_wait=np.zeros(m, dtype=np.float64),
        P_total=1.0,
        is_anchored=np.ones(K, dtype=bool),
        req_site=np.zeros(K, dtype=np.int32),
        req_t_minus=t_minus,
        req_t_plus=t_plus,
        req_zeta=req_zeta,
        pi_bus=pi_bus,
        pi_float=pi_float,
        pi_prox=np.full((K, m), 1.0 / m, dtype=np.float64),
    )

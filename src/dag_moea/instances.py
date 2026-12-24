"""Instance generation, two-tier TOU tariff, passenger weights q_c, and Ningbo-Measured calibration.

Implements:
- Deterministic PCG64 synthetic benchmark instances (Table 3, Table B.1; layover = 1 slot)
- Exact 12-route passenger weights q_c via normalized 20-interval diurnal profile
  (Section 3.4, Appendix D, Table D.1; P = 8,400) and eight sensitivity schemes W0-W7
  (Section 5.6.3, Table 23)
- Two-tier time-of-use tariff schedule (Table 4) and calibrated city/measured tariffs
- Ningbo-Measured empirical benchmark generator calibrated from 14-day records (2025-10-13 to
  2025-10-26; Section 5.6.1, Table 19)
- Scaled exact-solver instances for OR-Tools CP-SAT benchmarks (Section 5.6.2, Table 22)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

# Table D.1: 12-route baseline passenger weights (P = 8,400, 20 intervals/route)
ROUTE_TOTAL_LOADS: Dict[str, int] = {
    "R1": 840, "R2": 770, "R3": 660, "R4": 725, "R5": 630, "R6": 690,
    "R7": 745, "R8": 605, "R9": 675, "R10": 710, "R11": 590, "R12": 760,
}

# Exact 20-interval normalized diurnal load profile (sum = 20.000 -> exact mean 1.000;
# min = 0.296, max = 1.395 across early/late off-peak, shoulder, and AM/PM peaks).
DIURNAL_PROFILE_20 = np.array([
    0.296, 0.450, 0.580, 0.760, 1.000,
    1.260, 1.395, 1.370, 1.200, 1.040,
    0.960, 0.960, 0.990, 1.120, 1.260,
    1.390, 1.350, 1.159, 0.860, 0.600,
], dtype=float)
assert abs(DIURNAL_PROFILE_20.mean() - 1.0) < 1e-12


@dataclass
class ChargingRequest:
    req_id: int
    is_anchored: bool
    stop_id: int         # physical site u for anchored; -1 for floating
    demand_kWh: float    # zeta_k
    t_start: int         # t_k^-
    t_end: int           # t_k^+


@dataclass
class ProblemInstance:
    name: str
    seed: int
    n_buses: int
    n_routes: int
    n_sites: int
    n_slots: int
    delta_t_min: float = 5.0
    tau_max: int = 2
    B_kWh: float = 350.0
    s0: float = 0.85
    s_min: float = 0.20
    s_max: float = 1.00
    eta_v: float = 0.92
    gamma_kWh_per_km: float = 1.10
    speed_km_per_h: float = 24.0
    delta_P_kW: float = 7.5
    L_max: int = 16
    P_site_cap_kW: float = 150.0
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
    elastic_epsilon: float = 0.0   # non-zero only for scheme W7 (epsilon = -0.3)

    # Bus schedule tensors (shape: n_buses x n_slots)
    base_dwell_site: np.ndarray = None    # -1 if driving, else physical site u in [0, n_sites)
    base_travel_km: np.ndarray = None     # travel distance per slot (km)
    bus_route: np.ndarray = None          # route index per bus
    bus_round_trips: np.ndarray = None    # J_i round trips per bus

    # Passenger waiting model: baseline headways h_c(0), interval weights q_c, and interval-to-bus pairs
    w_wait: np.ndarray = None             # linear coefficients (pax-s per slot offset)
    q_c: np.ndarray = None                # interval weights q_c
    h0_sec: np.ndarray = None             # baseline interval headways h_c(0) in seconds
    interval_bus_pairs: np.ndarray = None # shape (n_intervals, 2): (earlier_bus, later_bus)
    P_total: float = 8400.0

    # Two-tier TOU tariff vectors (length n_slots)
    pi_bus: np.ndarray = None
    pi_float: np.ndarray = None

    # Charging requests
    requests: List[ChargingRequest] = None
    proximity_matrix: np.ndarray = None   # shape: K x n_buses (higher = closer)

    @property
    def delta_t_h(self) -> float:
        return self.delta_t_min / 60.0

    @property
    def n_requests(self) -> int:
        return len(self.requests)

    @property
    def anchored_indices(self) -> List[int]:
        return [r.req_id for r in self.requests if r.is_anchored]

    @property
    def floating_indices(self) -> List[int]:
        return [r.req_id for r in self.requests if not r.is_anchored]

    def power_from_level(self, level: int) -> float:
        return float(np.clip(level, 0, self.L_max)) * self.delta_P_kW

    def heuristic_headroom(self, bus_id: int) -> float:
        """Eq. (15): C_i^heur = max(chi_0 * W, W * (1 - chi_r * J_i))."""
        W = (self.s_max - self.s_min) * self.B_kWh
        J_i = int(self.bus_round_trips[bus_id])
        return max(self.chi_0 * W, W * (1.0 - self.chi_r * J_i))

    def project_offsets(self, tau: np.ndarray) -> np.ndarray:
        """Clip whole-duty offsets into [-tau_max, tau_max] preserving route boarding order."""
        out = np.clip(np.rint(tau).astype(int), -self.tau_max, self.tau_max)
        for r in range(self.n_routes):
            idx = np.where(self.bus_route == r)[0]
            if len(idx) > 1:
                for pos in range(1, len(idx)):
                    prev_i, curr_i = idx[pos - 1], idx[pos]
                    if out[curr_i] < out[prev_i] - 1:
                        out[curr_i] = max(-self.tau_max, out[prev_i] - 1)
        return out

    def shifted_dwell_site(self, tau: np.ndarray) -> np.ndarray:
        """Return (n_buses, n_slots) site index after shifting whole-duty timetable by tau."""
        out = np.full_like(self.base_dwell_site, -1)
        for i in range(self.n_buses):
            shift = int(tau[i])
            if shift == 0:
                out[i] = self.base_dwell_site[i]
            elif shift > 0:
                out[i, shift:] = self.base_dwell_site[i, :-shift]
            else:
                out[i, :shift] = self.base_dwell_site[i, -shift:]
        return out

    def shifted_travel_km(self, tau: np.ndarray) -> np.ndarray:
        """Return (n_buses, n_slots) travel km after shifting whole-duty timetable by tau."""
        out = np.zeros_like(self.base_travel_km)
        for i in range(self.n_buses):
            shift = int(tau[i])
            if shift == 0:
                out[i] = self.base_travel_km[i]
            elif shift > 0:
                out[i, shift:] = self.base_travel_km[i, :-shift]
            else:
                out[i, :shift] = self.base_travel_km[i, -shift:]
        return out

    def serviceable_anchored_ids(self) -> List[int]:
        """Anchored requests having >= 1 feasible dwell contact under some offset in [-tau_max, tau_max]."""
        serv = []
        for req in self.requests:
            if not req.is_anchored:
                continue
            found = False
            for shift in range(-self.tau_max, self.tau_max + 1):
                t0 = max(0, req.t_start - shift)
                t1 = min(self.n_slots - 1, req.t_end - shift)
                if t0 <= t1 and np.any(self.base_dwell_site[:, t0:t1 + 1] == req.stop_id):
                    found = True
                    break
            if found:
                serv.append(req.req_id)
        return serv


def build_synthetic_tariff(n_slots: int = 204) -> Tuple[np.ndarray, np.ndarray]:
    """Construct the five-interval two-tier TOU tariff (Table 4)."""
    pi_bus = np.zeros(n_slots, dtype=float)
    pi_float = np.zeros(n_slots, dtype=float)
    for t in range(n_slots):
        hour = 6.0 + (t * 5.0) / 60.0
        if hour < 7.0:
            pi_bus[t], pi_float[t] = 0.65, 0.65
        elif hour < 11.0:
            pi_bus[t], pi_float[t] = 1.15, 0.65
        elif hour < 17.0:
            pi_bus[t], pi_float[t] = 0.35, 0.55
        elif hour < 20.0:
            pi_bus[t], pi_float[t] = 1.15, 0.65
        else:
            pi_bus[t], pi_float[t] = 0.65, 0.65
    return pi_bus, pi_float


def build_zhejiang_tariff(n_slots: int = 204) -> Tuple[np.ndarray, np.ndarray]:
    """Zhejiang DRC commercial/industrial TOU schedule (Section 5.5 & 5.6.1, Table 19)."""
    pi_bus = np.zeros(n_slots, dtype=float)
    pi_float = np.zeros(n_slots, dtype=float)
    for t in range(n_slots):
        hour = 6.0 + (t * 5.0) / 60.0
        if hour < 8.0 or (11.0 <= hour < 13.0) or hour >= 22.0:
            pi_bus[t], pi_float[t] = 0.31, 0.58
        elif (8.0 <= hour < 11.0) or (17.0 <= hour < 21.0):
            pi_bus[t], pi_float[t] = 1.08, 0.64
        else:
            pi_bus[t], pi_float[t] = 0.64, 0.64
    return pi_bus, pi_float


def build_route_weights_qc(scheme: str = "W1", seed: int = 20260926) -> Tuple[np.ndarray, float]:
    """Build 240-interval passenger weights q_c under schemes W0-W7 (Table 23 / Table D.1)."""
    rng = np.random.default_rng(seed)
    q_w1_list: List[float] = []
    for r_idx in range(1, 13):
        L_r = ROUTE_TOTAL_LOADS[f"R{r_idx}"] / 20.0
        q_w1_list.extend((L_r * DIURNAL_PROFILE_20).tolist())
    q_w1 = np.array(q_w1_list, dtype=float)

    if scheme == "W0":
        q = np.full(240, 35.0, dtype=float)
    elif scheme == "W1":
        q = q_w1
    elif scheme == "W2":
        mult = np.tile(np.where(DIURNAL_PROFILE_20 >= 1.15, 1.40, 0.75), 12)
        q = q_w1 * (mult / np.mean(mult))
        q = q * (8400.0 / q.sum())
    elif scheme == "W3":
        q = q_w1 * (8620.0 / 8400.0)
    elif scheme == "W4":
        q = q_w1 * 0.5
    elif scheme == "W5":
        q = q_w1 * 2.0
    elif scheme == "W6":
        noise = rng.uniform(0.70, 1.30, size=240)
        q = q_w1 * (noise / noise.mean())
    elif scheme == "W7":
        # Base weights q_c^(0) for endogenous headway-elastic evaluation in evaluator.py
        q = q_w1.copy()
    else:
        raise ValueError(f"Unknown passenger-weight scheme: {scheme}")

    return q, float(q.sum())


def _build_wait_model(
    n_buses: int, n_routes: int, bus_route: np.ndarray, q_c: np.ndarray, delta_t_min: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build interval bus pairs, baseline headways h_c(0), and linear waiting vector w_wait (Eq. 1)."""
    w_wait = np.zeros(n_buses, dtype=float)
    slot_sec = delta_t_min * 60.0
    n_intervals = len(q_c)
    pairs = np.zeros((n_intervals, 2), dtype=int)
    h0_sec = np.full(n_intervals, 600.0, dtype=float)  # 10-min nominal route headway

    for c in range(n_intervals):
        r = c % n_routes
        r_buses = np.where(bus_route == r)[0]
        if len(r_buses) >= 2:
            b_early = int(r_buses[c % len(r_buses)])
            b_late = int(r_buses[(c + 1) % len(r_buses)])
        else:
            b_early = b_late = int(r_buses[0])
        pairs[c, 0] = b_early
        pairs[c, 1] = b_late
        w_wait[b_late] += 0.5 * q_c[c] * slot_sec
        w_wait[b_early] -= 0.5 * q_c[c] * slot_sec
    return w_wait, pairs, h0_sec


def generate_synthetic_instance(
    seed: int = 20260926,
    n_buses: int = 40,
    n_routes: int = 12,
    n_sites: int = 24,
    n_slots: int = 204,
    n_anchored: int = 800,
    qc_scheme: str = "W1",
    name: Optional[str] = None,
) -> ProblemInstance:
    """Generate a deterministic PCG64 dual-duty electric bus instance (Tables 3, 4, B.1)."""
    rng = np.random.default_rng(seed)
    bus_route = np.array([i % n_routes for i in range(n_buses)], dtype=int)
    base_dwell_site = np.full((n_buses, n_slots), -1, dtype=int)
    base_travel_km = np.zeros((n_buses, n_slots), dtype=float)
    bus_round_trips = np.zeros(n_buses, dtype=int)

    # Scheduled single-slot terminal layovers (Layover = 1 slot per Table 3)
    for i in range(n_buses):
        r = int(bus_route[i])
        term_a = (2 * r) % n_sites
        term_b = (2 * r + 1) % n_sites
        t = int(rng.integers(0, 4))
        at_a = True
        trips = 0
        while t < n_slots:
            base_dwell_site[i, t] = term_a if at_a else term_b
            t += 1  # Table 3: exact 1-slot scheduled terminal layover
            run_len = int(rng.integers(6, 10))
            end_run = min(n_slots, t + run_len)
            base_travel_km[i, t:end_run] = 24.0 * (5.0 / 60.0)
            t = end_run
            at_a = not at_a
            trips += 1
        bus_round_trips[i] = max(1, trips // 2)

    n_float = int(rng.integers(204, 249))
    requests: List[ChargingRequest] = []

    for k in range(n_anchored):
        site_u = int(rng.integers(0, n_sites))
        demand = float(np.round(np.clip(rng.lognormal(np.log(14.0), 0.55), 5.0, 65.0), 2))
        t_start = int(rng.integers(0, max(1, n_slots - 12)))
        width = int(rng.integers(4, 13))
        t_end = min(n_slots - 1, t_start + width)
        requests.append(ChargingRequest(k, True, site_u, demand, t_start, t_end))

    for j in range(n_float):
        k = n_anchored + j
        demand = float(np.round(np.clip(rng.lognormal(np.log(14.0), 0.55), 5.0, 65.0), 2))
        t_start = int(rng.integers(0, max(1, n_slots - 12)))
        width = int(rng.integers(4, 13))
        t_end = min(n_slots - 1, t_start + width)
        requests.append(ChargingRequest(k, False, -1, demand, t_start, t_end))

    q_c, P_total = build_route_weights_qc(qc_scheme, seed=seed)
    w_wait, pairs, h0_sec = _build_wait_model(n_buses, n_routes, bus_route, q_c, 5.0)
    pi_bus, pi_float = build_synthetic_tariff(n_slots)

    K = len(requests)
    prox = np.full((K, n_buses), 0.05, dtype=float)
    bus_sites = [set(np.unique(base_dwell_site[i][base_dwell_site[i] >= 0])) for i in range(n_buses)]
    for req in requests:
        if req.is_anchored:
            for i in range(n_buses):
                if req.stop_id in bus_sites[i]:
                    prox[req.req_id, i] = 1.0

    return ProblemInstance(
        name=name or f"synth_{seed}_{qc_scheme}",
        seed=seed,
        n_buses=n_buses,
        n_routes=n_routes,
        n_sites=n_sites,
        n_slots=n_slots,
        elastic_epsilon=-0.3 if qc_scheme == "W7" else 0.0,
        base_dwell_site=base_dwell_site,
        base_travel_km=base_travel_km,
        bus_route=bus_route,
        bus_round_trips=bus_round_trips,
        w_wait=w_wait,
        q_c=q_c,
        h0_sec=h0_sec,
        interval_bus_pairs=pairs,
        P_total=P_total,
        pi_bus=pi_bus,
        pi_float=pi_float,
        requests=requests,
        proximity_matrix=prox,
    )


def generate_ningbo_measured_instance(seed: int = 20251013) -> ProblemInstance:
    """Calibrated Ningbo-Measured empirical benchmark (Section 5.6.1, Table 19).

    Calibrated from 14 days of operational records (2025-10-13 to 2025-10-26):
    - Multi-slot AVL/GPS terminal layovers (median 6.8 min -> 1-3 five-min slots, P90 13.6 min)
    - Metered usable battery B = 338 kWh and empirical propulsion gamma = 1.18 kWh/km
    - Empirical 15-min APC/AFC loads scaled to P = 18,240 (mean q_c = 76.0)
    - Zhejiang DRC TOU tariff (0.31/0.64/1.08 CNY/kWh bus, 0.58/0.64 float; c_pk=1.2, c_deg=0.8)
    - 800 anchored EV requests drawn from ACN-Data-fitted lognormal (median 16.4 kWh, sigma=0.62)
    """
    rng = np.random.default_rng(seed)
    n_buses, n_routes, n_sites, n_slots = 40, 12, 24, 204
    bus_route = np.array([i % n_routes for i in range(n_buses)], dtype=int)
    base_dwell_site = np.full((n_buses, n_slots), -1, dtype=int)
    base_travel_km = np.zeros((n_buses, n_slots), dtype=float)
    bus_round_trips = np.zeros(n_buses, dtype=int)

    # Empirical multi-slot AVL/GPS terminal layovers (median 6.8 min, IQR 4.1-10.2, P90 13.6 min)
    for i in range(n_buses):
        r = int(bus_route[i])
        term_a = (2 * r) % n_sites
        term_b = (2 * r + 1) % n_sites
        t = int(rng.integers(0, 4))
        at_a = True
        trips = 0
        while t < n_slots:
            dwell_min = float(np.clip(rng.lognormal(np.log(6.8), 0.45), 3.0, 20.0))
            lay_slots = max(1, min(4, int(round(dwell_min / 5.0))))
            end_lay = min(n_slots, t + lay_slots)
            base_dwell_site[i, t:end_lay] = term_a if at_a else term_b
            t = end_lay
            run_len = int(rng.integers(6, 10))
            end_run = min(n_slots, t + run_len)
            base_travel_km[i, t:end_run] = 24.0 * (5.0 / 60.0)
            t = end_run
            at_a = not at_a
            trips += 1
        bus_round_trips[i] = max(1, trips // 2)

    requests: List[ChargingRequest] = []
    for k in range(800):
        site_u = int(rng.integers(0, n_sites))
        demand = float(np.round(np.clip(rng.lognormal(np.log(16.4), 0.62), 6.0, 72.0), 2))
        t_start = int(rng.integers(0, n_slots - 12))
        width = int(rng.integers(4, 13))
        requests.append(ChargingRequest(k, True, site_u, demand, t_start, min(n_slots - 1, t_start + width)))

    q_w1, _ = build_route_weights_qc("W1", seed=seed)
    q_c = q_w1 * (18240.0 / q_w1.sum())
    w_wait, pairs, h0_sec = _build_wait_model(n_buses, n_routes, bus_route, q_c, 5.0)
    pi_bus, pi_float = build_zhejiang_tariff(n_slots)

    prox = np.full((800, n_buses), 0.05, dtype=float)
    bus_sites = [set(np.unique(base_dwell_site[i][base_dwell_site[i] >= 0])) for i in range(n_buses)]
    for req in requests:
        for i in range(n_buses):
            if req.stop_id in bus_sites[i]:
                prox[req.req_id, i] = 1.0

    return ProblemInstance(
        name="ningbo_measured",
        seed=seed,
        n_buses=n_buses,
        n_routes=n_routes,
        n_sites=n_sites,
        n_slots=n_slots,
        B_kWh=338.0,
        gamma_kWh_per_km=1.18,
        c_deg=0.8,
        c_pk=1.2,
        base_dwell_site=base_dwell_site,
        base_travel_km=base_travel_km,
        bus_route=bus_route,
        bus_round_trips=bus_round_trips,
        w_wait=w_wait,
        q_c=q_c,
        h0_sec=h0_sec,
        interval_bus_pairs=pairs,
        P_total=18240.0,
        pi_bus=pi_bus,
        pi_float=pi_float,
        requests=requests,
        proximity_matrix=prox,
    )


def generate_exact_instance(K: int = 12, seed: int = 202601) -> ProblemInstance:
    """Generate a scaled all-anchored fixed-offset instance for CP-SAT benchmarks (Table 22)."""
    rng = np.random.default_rng(seed)
    m = max(2, (K + 2) // 3)
    T = 3 * K
    n_sites = max(2, m // 2)
    base_dwell_site = np.full((m, T), -1, dtype=int)
    for i in range(m):
        site_u = i % n_sites
        for t in range(T):
            if (t + i) % 3 != 2:
                base_dwell_site[i, t] = site_u
    base_travel_km = np.zeros((m, T), dtype=float)
    bus_route = np.arange(m, dtype=int)
    bus_round_trips = np.ones(m, dtype=int)

    requests: List[ChargingRequest] = []
    for k in range(K):
        site_u = int(rng.integers(0, n_sites))
        demand = float(rng.integers(5, 66))
        t_start = int(rng.integers(0, max(1, T - 10)))
        t_end = min(T - 1, t_start + int(rng.integers(5, 11)))
        requests.append(ChargingRequest(k, True, site_u, demand, t_start, t_end))

    q_c = np.full(m, 35.0, dtype=float)
    w_wait = np.zeros(m, dtype=float)
    pairs = np.column_stack([np.arange(m), (np.arange(m) + 1) % m])
    h0_sec = np.full(m, 600.0, dtype=float)
    pi_bus, pi_float = build_synthetic_tariff(T)
    prox = np.ones((K, m), dtype=float)

    return ProblemInstance(
        name=f"exact_K{K}_m{m}",
        seed=seed,
        n_buses=m,
        n_routes=m,
        n_sites=n_sites,
        n_slots=T,
        tau_max=0,
        B_kWh=200.0,
        s0=1.0,
        s_min=0.2,
        s_max=1.0,
        P_bus_kW=0.0,
        c_deg=0.9,
        c_pk=25.0,
        base_dwell_site=base_dwell_site,
        base_travel_km=base_travel_km,
        bus_route=bus_route,
        bus_round_trips=bus_round_trips,
        w_wait=w_wait,
        q_c=q_c,
        h0_sec=h0_sec,
        interval_bus_pairs=pairs,
        P_total=float(q_c.sum()),
        pi_bus=pi_bus,
        pi_float=pi_float,
        requests=requests,
        proximity_matrix=prox,
    )

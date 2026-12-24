"""Contextual operator selection (Section 4.3, Eqs. 35-42) and comparison selectors.

Implements:
- DuelingNeuralSelector: 6-dim context, ReLU width d_h = 32, dueling value/advantage
  heads, epsilon-greedy + late steering, actual-path replay gate (excluding BE/IE),
  summed Huber loss, momentum SGD (eta_lr = 2e-3, momentum = 0.9)
- Comparison selectors evaluated in Table E10.1: Uniform, FixedOP2, ProbabilityMatching,
  EXP3, UCB1, LinearContextualBandit, and ShallowMLPSelector.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple
import numpy as np


class BaseSelector:
    """Common interface for adaptive operator selectors over |P| = 4 actions."""

    def __init__(self, n_actions: int = 4, seed: int = 10201) -> None:
        self.n_actions = n_actions
        self.rng = np.random.default_rng(np.random.PCG64(seed))

    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        raise NotImplementedError

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        pass


class UniformSelector(BaseSelector):
    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        return int(self.rng.integers(0, self.n_actions))


class FixedOP2Selector(BaseSelector):
    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        return 2


class ProbabilityMatchingSelector(BaseSelector):
    def __init__(self, n_actions: int = 4, seed: int = 10201, window: int = 100, p_min: float = 0.05) -> None:
        super().__init__(n_actions, seed)
        self.p_min = p_min
        self.hist: List[Deque[float]] = [deque(maxlen=window) for _ in range(n_actions)]

    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        rates = np.array([
            float(np.mean(h)) if len(h) > 0 else 0.5 for h in self.hist
        ], dtype=np.float64)
        rates = np.maximum(rates, 1e-6)
        probs = self.p_min + (1.0 - self.n_actions * self.p_min) * (rates / np.sum(rates))
        return int(self.rng.choice(self.n_actions, p=probs))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if path_eligible:
            self.hist[action].append(1.0 if reward > 0.0 else 0.0)


class EXP3Selector(BaseSelector):
    def __init__(self, n_actions: int = 4, seed: int = 10201, gamma: float = 0.95) -> None:
        super().__init__(n_actions, seed)
        self.gamma = gamma
        self.weights = np.ones(n_actions, dtype=np.float64)
        self._last_probs = np.full(n_actions, 1.0 / n_actions)

    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        w_sum = float(np.sum(self.weights))
        probs = (1.0 - (1.0 - self.gamma)) * (self.weights / w_sum) + (1.0 - self.gamma) / self.n_actions
        probs = probs / np.sum(probs)
        self._last_probs = probs
        return int(self.rng.choice(self.n_actions, p=probs))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if not path_eligible:
            return
        r_norm = float(np.clip(0.5 * (reward + 1.0), 0.0, 1.0))
        est = r_norm / max(self._last_probs[action], 1e-6)
        self.weights[action] *= np.exp(0.05 * est / self.n_actions)
        self.weights = np.clip(self.weights, 1e-6, 1e6)


class UCB1Selector(BaseSelector):
    """UCB1 adaptive operator selector (Auer et al., 2002; c = 1.4)."""

    def __init__(self, n_actions: int = 4, seed: int = 10201, c: float = 1.4) -> None:
        super().__init__(n_actions, seed)
        self.c = c
        self.counts = np.zeros(n_actions, dtype=np.float64)
        self.values = np.zeros(n_actions, dtype=np.float64)
        self.total = 0

    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        for a in range(self.n_actions):
            if self.counts[a] == 0:
                return a
        bonus = self.c * np.sqrt(np.log(max(2, self.total)) / self.counts)
        return int(np.argmax(self.values + bonus))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if not path_eligible:
            return
        r_norm = float(np.clip(0.5 * (reward + 1.0), 0.0, 1.0))
        self.total += 1
        self.counts[action] += 1.0
        n = self.counts[action]
        self.values[action] += (r_norm - self.values[action]) / n


class LinearContextualSelector(BaseSelector):
    """Ridge-regularized linear contextual bandit over the 6-dim search state."""

    def __init__(self, d_s: int = 6, n_actions: int = 4, seed: int = 10201, eps: float = 0.15, lr: float = 0.02) -> None:
        super().__init__(n_actions, seed)
        self.eps = eps
        self.lr = lr
        self.W = np.zeros((n_actions, d_s + 1), dtype=np.float64)

    def _feat(self, s: np.ndarray) -> np.ndarray:
        return np.append(s, 1.0)

    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.n_actions))
        scores = self.W @ self._feat(state)
        return int(np.argmax(scores))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if not path_eligible:
            return
        x = self._feat(state)
        pred = float(np.dot(self.W[action], x))
        err = np.clip(pred - reward, -1.0, 1.0)
        self.W[action] -= self.lr * (err * x + 1e-4 * self.W[action])


class DuelingNeuralSelector(BaseSelector):
    """Dueling neural operator selector (Section 4.3, Eqs. 35-42)."""

    def __init__(
        self,
        d_s: int = 6,
        d_h: int = 32,
        n_actions: int = 4,
        seed: int = 10201,
        eps_0: float = 0.30,
        eps_min: float = 0.15,
        q_steer: float = 0.80,
        b_2: float = 0.30,
        b_3: float = 0.20,
        C_train: int = 10000,
        C_start: int = 64,
        batch_size: int = 32,
        delta_H: float = 1.0,
        eta_lr: float = 2e-3,
        momentum: float = 0.9,
        dueling: bool = True,
        path_gate: bool = True,
    ) -> None:
        super().__init__(n_actions, seed)
        self.d_s = d_s
        self.d_h = d_h
        self.eps_0 = eps_0
        self.eps_min = eps_min
        self.q_steer = q_steer
        self.C_train = C_train
        self.C_start = C_start
        self.batch_size = batch_size
        self.delta_H = delta_H
        self.eta_lr = eta_lr
        self.momentum = momentum
        self.dueling = dueling
        self.path_gate = path_gate

        # Weights initialized with SD 0.35 (Section 5.1.2)
        self.W1 = self.rng.normal(0.0, 0.35, size=(d_s, d_h))
        self.b1 = np.zeros(d_h, dtype=np.float64)
        self.Wv = self.rng.normal(0.0, 0.35, size=(d_h, 1))
        self.bv = np.zeros(1, dtype=np.float64)
        self.Wa = self.rng.normal(0.0, 0.35, size=(d_h, n_actions))
        self.ba = np.array([0.0, 0.0, b_2, b_3], dtype=np.float64)[:n_actions]

        # Momentum velocity buffers
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vWv = np.zeros_like(self.Wv)
        self.vbv = np.zeros_like(self.bv)
        self.vWa = np.zeros_like(self.Wa)
        self.vba = np.zeros_like(self.ba)

        self.replay: Deque[Tuple[np.ndarray, int, float]] = deque(maxlen=C_train)
        self.train_steps = 0

    def forward(self, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass computing Eq. (36): Q(s, c) = V(s) + A(s, c) - mean_c' A(s, c')."""
        z1 = S @ self.W1 + self.b1
        h = np.maximum(0.0, z1)
        A = h @ self.Wa + self.ba
        if self.dueling:
            V = h @ self.Wv + self.bv
            Q = V + A - np.mean(A, axis=1, keepdims=True)
        else:
            Q = A
        return Q, h, z1

    def select(self, state: np.ndarray, eval_frac: float, late_phase: bool = False) -> int:
        """Select action via epsilon-greedy policy (Eq. 44) with late steering (Eq. 44)."""
        Q, _, _ = self.forward(state.reshape(1, -1))
        c_star = int(np.argmax(Q[0]))
        eps = self.eps_min + (self.eps_0 - self.eps_min) * max(0.0, 1.0 - eval_frac)
        probs = np.full(self.n_actions, eps / self.n_actions, dtype=np.float64)
        probs[c_star] += 1.0 - eps

        if late_phase and self.n_actions == 4:
            # Eq. (38): redirect q_steer share of OP0/OP1 probability to OP2/OP3
            p01_sum = probs[0] + probs[1]
            probs[0] *= (1.0 - self.q_steer)
            probs[1] *= (1.0 - self.q_steer)
            probs[2] += 0.5 * self.q_steer * p01_sum
            probs[3] += 0.5 * self.q_steer * p01_sum
            probs = probs / np.sum(probs)

        return int(self.rng.choice(self.n_actions, p=probs))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        """Path-gated replay insertion (Eqs. 40-41) and summed-Huber momentum SGD step (Eq. 44)."""
        if self.path_gate and not path_eligible:
            return
        self.replay.append((state.copy(), int(action), float(reward)))
        if len(self.replay) < self.C_start:
            return

        # Mini-batch sampled with replacement
        idx = self.rng.integers(0, len(self.replay), size=self.batch_size)
        S = np.stack([self.replay[i][0] for i in idx], axis=0)
        C = np.array([self.replay[i][1] for i in idx], dtype=np.int32)
        Y = np.array([self.replay[i][2] for i in idx], dtype=np.float64)

        Q, h, z1 = self.forward(S)
        pred = Q[np.arange(self.batch_size), C]
        u = pred - Y
        # Summed Huber derivative (Eq. 42; Remark 2): clip(u, -delta_H, delta_H)
        d_pred = np.clip(u, -self.delta_H, self.delta_H)

        dQ = np.zeros_like(Q)
        dQ[np.arange(self.batch_size), C] = d_pred

        if self.dueling:
            dV = np.sum(dQ, axis=1, keepdims=True)
            dA = dQ - np.mean(dQ, axis=1, keepdims=True)
            gWv = h.T @ dV
            gbv = np.sum(dV, axis=0)
            dh = dV @ self.Wv.T + dA @ self.Wa.T
        else:
            dA = dQ
            gWv = np.zeros_like(self.Wv)
            gbv = np.zeros_like(self.bv)
            dh = dA @ self.Wa.T

        gWa = h.T @ dA
        gba = np.sum(dA, axis=0)
        dz1 = dh * (z1 > 0.0)
        gW1 = S.T @ dz1
        gb1 = np.sum(dz1, axis=0)

        # Momentum SGD (without dividing summed loss by batch size, Section 4.3)
        for param, vel, grad in [
            (self.W1, self.vW1, gW1),
            (self.b1, self.vb1, gb1),
            (self.Wa, self.vWa, gWa),
            (self.ba, self.vba, gba),
            (self.Wv, self.vWv, gWv),
            (self.bv, self.vbv, gbv),
        ]:
            vel[:] = self.momentum * vel - self.eta_lr * grad
            param[:] += vel

        self.train_steps += 1


def create_selector(name: str, seed: int = 10201) -> BaseSelector:
    """Factory for all eight selectors compared in Table E10.1."""
    key = name.lower()
    if key == "dueling_neural":
        return DuelingNeuralSelector(d_h=32, seed=seed, dueling=True, path_gate=True)
    if key == "shallow_mlp":
        return DuelingNeuralSelector(d_h=16, seed=seed, dueling=False, path_gate=True)
    if key == "uniform":
        return UniformSelector(seed=seed)
    if key == "fixed_op2":
        return FixedOP2Selector(seed=seed)
    if key == "prob_matching":
        return ProbabilityMatchingSelector(seed=seed)
    if key == "exp3":
        return EXP3Selector(seed=seed)
    if key == "ucb1":
        return UCB1Selector(seed=seed)
    if key == "linear_contextual":
        return LinearContextualSelector(seed=seed)
    raise ValueError(f"Unknown selector: {name}")

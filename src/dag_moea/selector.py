"""Contextual dueling neural operator selector and seven alternative selectors (Section 4.3, Table 13).

Implements Eqs. (36)-(44) of the revised manuscript:
- 6-dimensional search context s_{i,g} (Eq. 36)
- Dueling value/advantage network Q_theta(s, c) with hidden width d_h = 32 (Eq. 37)
- Linearly decaying epsilon-greedy base policy pi^0 (Eq. 38); late-phase steering (Eq. 39)
  is applied uniformly in solver.py across all adaptive selectors so no selector is confounded
- Actual-path replay gate chi_e excluding BE/IE elite overrides (Eq. 42)
- FIFO replay buffer (C_train = 10^4, warm-up C_start = 64, batch b = 32) and
  summed Huber loss (delta_H = 1) with momentum SGD (lr = 2e-3, mu = 0.9) (Eqs. 43-44)
- Seven alternative selectors benchmarked in Table 13:
  Fixed OP2, Uniform, Probability Matching, EXP3 (Auer et al., 2002b),
  Linear Contextual Bandit, UCB1 (Auer et al., 2002a), and Shallow MLP (16).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple
import numpy as np


@dataclass
class SelectorConfig:
    n_actions: int = 4
    state_dim: int = 6
    hidden_dim: int = 32
    eps_0: float = 0.30
    eps_min: float = 0.15
    q_steer: float = 0.80
    lr: float = 2e-3
    momentum: float = 0.90
    huber_delta: float = 1.0
    replay_cap: int = 10000
    warmup: int = 64
    batch_size: int = 32
    init_biases: Tuple[float, float, float, float] = (0.0, 0.0, 0.30, 0.20)
    use_path_gate: bool = True


def apply_late_steering(
    probs: np.ndarray,
    q_steer: float = 0.80,
    allowed_actions: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    """Eq. (39): redirect q_steer of OP0/OP1 mass equally to allowed exploitation ops (OP2/OP3)."""
    out = np.asarray(probs, dtype=float).copy()
    if allowed_actions is not None:
        mask = np.zeros(len(out), dtype=bool)
        mask[list(allowed_actions)] = True
        out[~mask] = 0.0
        s0 = out.sum()
        if s0 > 0:
            out /= s0
        else:
            out[mask] = 1.0 / len(allowed_actions)
        exploit_ops = [a for a in (2, 3) if a in allowed_actions]
    else:
        exploit_ops = [2, 3]
    if exploit_ops:
        shift = q_steer * (out[0] + out[1])
        out[0] *= (1.0 - q_steer)
        out[1] *= (1.0 - q_steer)
        for a in exploit_ops:
            out[a] += shift / len(exploit_ops)
    s = out.sum()
    return out / s if s > 0 else np.full(len(out), 1.0 / len(out))


class BaseOperatorSelector:
    _last_base_probs: np.ndarray = np.full(4, 0.25, dtype=float)
    _last_steered_probs: np.ndarray = np.full(4, 0.25, dtype=float)

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        raise NotImplementedError

    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        """Return base probability distribution over OP0..OP3 before symmetric late steering."""
        raise NotImplementedError

    def select_with_steering(
        self,
        state: np.ndarray,
        eval_frac: float,
        late_phase: bool,
        q_steer: float,
        rng: np.random.Generator,
        allowed_actions: Optional[Tuple[int, ...]] = None,
    ) -> int:
        base_probs = np.asarray(self.action_probs(state, eval_frac), dtype=float).copy()
        if allowed_actions is not None:
            mask = np.zeros(len(base_probs), dtype=bool)
            mask[list(allowed_actions)] = True
            base_probs[~mask] = 0.0
            s0 = base_probs.sum()
            if s0 > 0:
                base_probs /= s0
            else:
                base_probs[mask] = 1.0 / len(allowed_actions)
        self._last_base_probs = base_probs.copy()
        probs = (
            apply_late_steering(base_probs, q_steer=q_steer, allowed_actions=allowed_actions)
            if late_phase
            else base_probs
        )
        self._last_steered_probs = probs.copy()
        return int(rng.choice(len(probs), p=probs))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        pass


class FixedOP2Selector(BaseOperatorSelector):
    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=float)

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        self._last_base_probs = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)
        self._last_steered_probs = self._last_base_probs.copy()
        return 2

    def select_with_steering(
        self,
        state: np.ndarray,
        eval_frac: float,
        late_phase: bool,
        q_steer: float,
        rng: np.random.Generator,
        allowed_actions: Optional[Tuple[int, ...]] = None,
    ) -> int:
        if allowed_actions is not None and 2 not in allowed_actions:
            return super().select_with_steering(state, eval_frac, late_phase, q_steer, rng, allowed_actions)
        self._last_base_probs = np.array([0.0, 0.0, 1.0, 0.0], dtype=float)
        self._last_steered_probs = self._last_base_probs.copy()
        return 2  # Fixed OP2 always executes OP2 by definition


class UniformSelector(BaseOperatorSelector):
    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        return np.full(4, 0.25, dtype=float)

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        return int(rng.integers(0, 4))


class ProbabilityMatchingSelector(BaseOperatorSelector):
    """Exponentially weighted probability matching with exploration floor p_min."""

    def __init__(self, alpha: float = 0.15, p_min: float = 0.08) -> None:
        self.alpha = alpha
        self.p_min = p_min
        self.q = np.array([0.0, 0.0, 0.1, 0.05], dtype=float)

    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        pos = np.maximum(self.q - np.min(self.q) + 1e-4, 1e-4)
        return self.p_min + (1.0 - 4.0 * self.p_min) * (pos / np.sum(pos))

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        return int(rng.choice(4, p=self.action_probs(state, eval_frac)))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if path_eligible:
            self.q[action] = (1.0 - self.alpha) * self.q[action] + self.alpha * reward


class EXP3Selector(BaseOperatorSelector):
    """EXP3 adversarial bandit (Auer et al., 2002b) with standard exploration rate gamma."""

    def __init__(self, gamma: float = 0.10, eta: float = 0.12) -> None:
        self.gamma = float(np.clip(gamma, 0.01, 0.50))
        self.eta = float(eta)
        self.log_weights = np.zeros(4, dtype=float)
        self._last_probs = np.full(4, 0.25, dtype=float)

    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        shifted = self.log_weights - np.max(self.log_weights)
        w = np.exp(np.clip(shifted, -30.0, 0.0))
        w_norm = w / np.sum(w)
        probs = (1.0 - self.gamma) * w_norm + (self.gamma / 4.0)
        self._last_probs = probs
        return probs

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        probs = self.action_probs(state, eval_frac)
        self._last_base_probs = probs.copy()
        self._last_steered_probs = probs.copy()
        return int(rng.choice(4, p=probs))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if not path_eligible:
            return
        r01 = float(np.clip(0.5 * (reward + 1.0), 0.0, 1.0))
        # Use actual sampling probability (post-steering in late phase) for unbiased importance weighting
        p_a = max(float(self._last_steered_probs[action]), 1e-4)
        est_reward = r01 / p_a
        self.log_weights[action] += (self.eta * self.gamma / 4.0) * est_reward
        self.log_weights -= np.max(self.log_weights)


class UCB1Selector(BaseOperatorSelector):
    """UCB1 multi-armed bandit (Auer et al., 2002a)."""

    def __init__(self, c_ucb: float = 0.8) -> None:
        self.c_ucb = c_ucb
        self.counts = np.zeros(4, dtype=float)
        self.means = np.zeros(4, dtype=float)
        self.total = 0

    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        unvisited = np.where(self.counts == 0)[0]
        if len(unvisited) > 0:
            probs = np.zeros(4, dtype=float)
            probs[int(unvisited[0])] = 1.0
            return probs
        bonus = self.c_ucb * np.sqrt(np.log(max(self.total, 1)) / self.counts)
        best = int(np.argmax(self.means + bonus))
        probs = np.zeros(4, dtype=float)
        probs[best] = 1.0
        return probs

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        return int(np.argmax(self.action_probs(state, eval_frac)))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if not path_eligible:
            return
        self.total += 1
        self.counts[action] += 1.0
        self.means[action] += (reward - self.means[action]) / self.counts[action]


class LinearContextualSelector(BaseOperatorSelector):
    """Online ridge-regression contextual bandit (LinUCB-style) over the 6-dim search context."""

    def __init__(self, state_dim: int = 6, alpha: float = 0.25, lam: float = 1.0) -> None:
        self.d = state_dim + 1
        self.alpha = alpha
        self.A_inv = [np.eye(self.d) / lam for _ in range(4)]
        self.b = [np.zeros(self.d) for _ in range(4)]

    def _feat(self, state: np.ndarray) -> np.ndarray:
        return np.concatenate([state, [1.0]])

    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        x = self._feat(state)
        scores = np.zeros(4, dtype=float)
        for a in range(4):
            theta = self.A_inv[a] @ self.b[a]
            unc = float(np.sqrt(max(1e-12, x @ self.A_inv[a] @ x)))
            scores[a] = float(theta @ x) + self.alpha * unc
        best = int(np.argmax(scores))
        probs = np.zeros(4, dtype=float)
        probs[best] = 1.0
        return probs

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        return int(np.argmax(self.action_probs(state, eval_frac)))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        if not path_eligible:
            return
        x = self._feat(state)
        Ainv = self.A_inv[action]
        Ax = Ainv @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv[action] = Ainv - np.outer(Ax, Ax) / max(denom, 1e-12)
        self.b[action] += reward * x


class DuelingNeuralSelector(BaseOperatorSelector):
    """Dueling MLP contextual selector (Eqs. 36-44, momentum SGD, summed Huber loss)."""

    def __init__(
        self,
        cfg: Optional[SelectorConfig] = None,
        seed: int = 0,
        dueling: bool = True,
    ) -> None:
        self.cfg = cfg or SelectorConfig()
        self.dueling = dueling
        self.rng = np.random.default_rng(seed)

        d_s = self.cfg.state_dim
        d_h = self.cfg.hidden_dim
        n_a = self.cfg.n_actions

        self.W1 = self.rng.normal(0.0, np.sqrt(2.0 / d_s), size=(d_s, d_h))
        self.b1 = np.zeros(d_h, dtype=float)

        self.W_adv = self.rng.normal(0.0, np.sqrt(1.0 / d_h), size=(d_h, n_a))
        self.b_adv = np.array(self.cfg.init_biases, dtype=float)

        self.W_val = self.rng.normal(0.0, np.sqrt(1.0 / d_h), size=(d_h, 1))
        self.b_val = np.zeros(1, dtype=float)

        self._v = {
            name: np.zeros_like(arr)
            for name, arr in [
                ("W1", self.W1), ("b1", self.b1),
                ("W_adv", self.W_adv), ("b_adv", self.b_adv),
                ("W_val", self.W_val), ("b_val", self.b_val),
            ]
        }
        self.replay: Deque[Tuple[np.ndarray, int, float]] = deque(maxlen=self.cfg.replay_cap)
        self.n_updates = 0

    def forward(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = states @ self.W1 + self.b1
        h = np.maximum(0.0, z1)
        adv = h @ self.W_adv + self.b_adv
        if self.dueling:
            val = h @ self.W_val + self.b_val
            q = val + adv - np.mean(adv, axis=1, keepdims=True)
        else:
            q = adv
        return q, h, z1

    def action_probs(self, state: np.ndarray, eval_frac: float) -> np.ndarray:
        """Eq. (38): base epsilon-greedy policy pi^0."""
        q, _, _ = self.forward(state.reshape(1, -1))
        best = int(np.argmax(q[0]))
        eps = self.cfg.eps_min + (self.cfg.eps_0 - self.cfg.eps_min) * (1.0 - float(np.clip(eval_frac, 0.0, 1.0)))
        n_a = self.cfg.n_actions
        probs = np.full(n_a, eps / n_a, dtype=float)
        probs[best] += 1.0 - eps
        return probs

    def select(self, state: np.ndarray, eval_frac: float, rng: np.random.Generator) -> int:
        return int(rng.choice(self.cfg.n_actions, p=self.action_probs(state, eval_frac)))

    def observe(self, state: np.ndarray, action: int, reward: float, path_eligible: bool = True) -> None:
        """Actual-path replay gate (Eq. 42) + FIFO insertion (Eq. 43) + Huber SGD (Eq. 44)."""
        if self.cfg.use_path_gate and not path_eligible:
            return
        self.replay.append((state.astype(float).copy(), int(action), float(reward)))
        if len(self.replay) < self.cfg.warmup:
            return

        idx = self.rng.integers(0, len(self.replay), size=self.cfg.batch_size)
        batch = [self.replay[int(k)] for k in idx]
        states = np.stack([b[0] for b in batch], axis=0)
        actions = np.array([b[1] for b in batch], dtype=int)
        targets = np.array([b[2] for b in batch], dtype=float)

        q, h, z1 = self.forward(states)
        preds = q[np.arange(len(batch)), actions]
        err = preds - targets
        d_err = np.clip(err, -self.cfg.huber_delta, self.cfg.huber_delta)

        dq = np.zeros_like(q)
        dq[np.arange(len(batch)), actions] = d_err

        if self.dueling:
            dval = np.sum(dq, axis=1, keepdims=True)
            dadv = dq - np.mean(dq, axis=1, keepdims=True)
            gW_val = h.T @ dval
            gb_val = np.sum(dval, axis=0)
            dh = dadv @ self.W_adv.T + dval @ self.W_val.T
        else:
            dadv = dq
            gW_val = np.zeros_like(self.W_val)
            gb_val = np.zeros_like(self.b_val)
            dh = dadv @ self.W_adv.T

        gW_adv = h.T @ dadv
        gb_adv = np.sum(dadv, axis=0)
        dz1 = dh * (z1 > 0.0)
        gW1 = states.T @ dz1
        gb1 = np.sum(dz1, axis=0)

        lr = self.cfg.lr
        mu = self.cfg.momentum
        for name, param, grad in [
            ("W1", self.W1, gW1), ("b1", self.b1, gb1),
            ("W_adv", self.W_adv, gW_adv), ("b_adv", self.b_adv, gb_adv),
            ("W_val", self.W_val, gW_val), ("b_val", self.b_val, gb_val),
        ]:
            self._v[name] = mu * self._v[name] + grad
            param -= lr * self._v[name]

        self.n_updates += 1


def build_selector(name: str, seed: int = 0, cfg: Optional[SelectorConfig] = None) -> BaseOperatorSelector:
    """Factory for all eight selectors compared in Table 13."""
    key = name.lower()
    if key == "fixed_op2":
        return FixedOP2Selector()
    if key == "uniform":
        return UniformSelector()
    if key == "prob_matching":
        return ProbabilityMatchingSelector()
    if key == "exp3":
        return EXP3Selector()
    if key == "linear_contextual":
        return LinearContextualSelector()
    if key == "ucb1":
        return UCB1Selector()
    if key == "shallow_mlp":
        scfg = cfg or SelectorConfig(hidden_dim=16)
        scfg = SelectorConfig(**{**scfg.__dict__, "hidden_dim": 16})
        return DuelingNeuralSelector(scfg, seed=seed, dueling=False)
    if key == "dueling_neural":
        return DuelingNeuralSelector(cfg or SelectorConfig(hidden_dim=32), seed=seed, dueling=True)
    raise ValueError(f"Unknown selector: {name}")

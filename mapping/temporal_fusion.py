"""Temporal fusion rules for per-cell class evidence.

Each rule keeps an (N,K) state and consumes, per frame, a per-cell class
distribution ``p`` (N,K), a per-cell confidence ``c`` (N,) and a mask of cells
observed in that frame.
"""
from __future__ import annotations

import numpy as np


class TemporalFusion:
    name = "base"

    def init_state(self, shape):
        return np.zeros(shape, np.float64)

    def update(self, state, p, c, seen, frame):  # pragma: no cover
        raise NotImplementedError

    def probabilities(self, state):
        s = state.sum(-1, keepdims=True)
        return np.divide(state, s, out=np.full_like(state, 1.0 / state.shape[-1]), where=s > 0)


class LatestWins(TemporalFusion):
    """Overwrite with the most recent observation (no temporal fusion)."""
    name = "latest"

    def update(self, state, p, c, seen, frame):
        state[seen] = p[seen]
        return state


class MajorityVote(TemporalFusion):
    """Count arg-max votes per cell."""
    name = "majority"

    def update(self, state, p, c, seen, frame):
        idx = np.flatnonzero(seen)
        state[idx, p[idx].argmax(-1)] += 1
        return state


class ConfidenceWeighted(TemporalFusion):
    """Accumulate confidence-weighted probability mass."""
    name = "confidence_weighted"

    def update(self, state, p, c, seen, frame):
        state[seen] += c[seen, None] * p[seen]
        return state


class BayesianLogOdds(TemporalFusion):
    """Recursive Bayesian fusion in log space with a uniform prior.

    log P(k | z_1..t) = sum_t w_t log p_t(k) (+ const). Measurements are tempered by
    the per-frame confidence (w_t = c_t ** gamma) and clipped at ``p_min`` so a single
    over-confident wrong frame cannot veto a class forever. ``decay`` < 1 forgets old
    evidence (useful for dynamic scenes).
    """
    name = "bayesian"

    def __init__(self, p_min: float = 0.02, gamma: float = 1.0, decay: float = 1.0, max_abs: float = 50.0):
        self.p_min, self.gamma, self.decay, self.max_abs = p_min, gamma, decay, max_abs

    def update(self, state, p, c, seen, frame):
        if self.decay < 1.0:
            state *= self.decay
        pc = np.clip(p[seen], self.p_min, 1.0)
        pc /= pc.sum(-1, keepdims=True)
        lp = np.log(pc)
        lp -= lp.max(-1, keepdims=True)
        state[seen] = np.clip(state[seen] + (c[seen, None] ** self.gamma) * lp, -self.max_abs, 0)
        state[seen] -= state[seen].max(-1, keepdims=True)
        return state

    def probabilities(self, state):
        e = np.exp(state - state.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)


FUSION_RULES = {cls.name: cls for cls in (LatestWins, MajorityVote, ConfidenceWeighted, BayesianLogOdds)}

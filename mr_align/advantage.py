"""Transition-matrix advantage weights relative to a reference distribution."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .space import Space

logger = logging.getLogger(__name__)


class Advantage:
    def __init__(
        self,
        global_space: Space,
        positive_space: Space,
        negative_space: Space,
        log: bool = False,
        em: bool = True,
        reference_mode: str = "global",
    ) -> None:
        self.global_space = global_space
        self.positive_space = positive_space
        self.negative_space = negative_space
        self.log = log
        self.em = em
        if reference_mode not in ("global", "average"):
            raise ValueError(
                f"reference_mode must be 'global' or 'average', got {reference_mode!r}"
            )
        self.reference_mode = reference_mode
        self.state_to_index = global_space.state_to_index
        logger.info(
            "Advantage initialized: log=%s, em=%s, reference_mode=%s",
            log,
            em,
            reference_mode,
        )
        self.chosen_transfer = self.compute_advantage(True, log, em)
        self.rejected_transfer = self.compute_advantage(False, log, em)

    def _matrices(self, chosen: bool, em: bool) -> tuple[np.ndarray, np.ndarray]:
        attr = "transfer_matrix_with_em" if em else "transfer_matrix"
        positive = getattr(self.positive_space, attr)
        negative = getattr(self.negative_space, attr)
        reference = (getattr(self.global_space, attr) if self.reference_mode == "global"
                     else (positive + negative) / 2)
        return (positive if chosen else negative), reference

    def _clip_ratio(self, numerator, denominator, log):
        # A forbidden edge (e.g. into start) has zero mass in both spaces.
        # Keep it neutral in the diagnostic matrices.
        bound = 1.0 if self.reference_mode == "global" else 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.divide(numerator, denominator)
        ratio = np.where((numerator == 0) & (denominator == 0), 1.0, ratio)
        clipped = np.clip(ratio, np.exp(-bound), np.exp(bound))
        return np.log(clipped) if log else clipped

    def compute_advantage(self, tag: bool, log: bool | None = None, em: bool | None = None) -> np.ndarray:
        """Edge weights for visualization and singleton transitions."""
        matrices = self._matrices(tag, self.em if em is None else em)
        return self._clip_ratio(*matrices, self.log if log is None else log)

    def _indices(self, labels):
        if isinstance(labels, str) or len(labels) not in (1, 2):
            raise ValueError(f"Expected a set of one or two labels, got {labels!r}")
        names = [self.global_space._normalize_state_name(s) for s in labels]
        if len(set(names)) != len(names) or any(s not in self.state_to_index for s in names):
            raise ValueError(f"Invalid transition labels: {labels!r}")
        return [self.state_to_index[s] for s in names]

    def transition_weight(self, previous, current, chosen: bool) -> float:
        """Eqs. 7 and 10. Average each probability over the set before division."""
        src, dst = self._indices(previous), self._indices(current)
        if (self.state_to_index["stop"] in src or self.state_to_index["start"] in dst
                or self.state_to_index["stop"] in dst
                or (self.state_to_index["start"] in src and len(src) != 1)):
            raise ValueError("Expected start or a thought followed by a thought")
        edges = np.ix_(src, dst)
        subset, reference = self._matrices(chosen, self.em)
        return float(self._clip_ratio(subset[edges].mean(), reference[edges].mean(), self.log))

    def segment_reward(self, policy_logps, reference_logps, steps, chosen: bool):
        """Eq. 9. Preserve autograd on the input log probabilities."""
        if len(policy_logps) != len(steps) + 1 or len(reference_logps) != len(policy_logps):
            raise ValueError("Expected one log probability per thought and one final answer")
        reward = policy_logps[-1] - reference_logps[-1]
        previous = ["start"]
        for i, current in enumerate(steps):
            delta = policy_logps[i] - reference_logps[i]
            weight = self.transition_weight(previous, current, chosen)
            # Additive log weights are an optional ablation.
            reward = reward + (delta + weight if self.log else delta * weight)
            previous = current
        return reward

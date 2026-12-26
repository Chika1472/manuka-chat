"""Physical layer order and independent KV cache slots for the v5 decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


class LoopStep(NamedTuple):
    layer: int  # One-based index into the existing role table.
    pass_index: int  # Zero for every original block, positive only on repeats.


def _check_depth(n_layers: int, matching_layer: int) -> None:
    if type(n_layers) is not int or n_layers < 1:
        raise ValueError("n_layers must be a positive integer")
    if type(matching_layer) is not int or not 1 <= matching_layer <= n_layers:
        raise ValueError("matching_layer must be inside the decoder")


@dataclass(frozen=True)
class LoopConfig:
    """Repeat an inclusive one-based span. The first pass counts toward passes."""

    start: int
    end: int
    passes: int = 2

    def __post_init__(self) -> None:
        if any(type(i) is not int or i < 1 for i in (self.start, self.end, self.passes)):
            raise ValueError("Loop start, end and passes must be positive integers")
        if self.start > self.end:
            raise ValueError("Loop start cannot exceed end")

    @classmethod
    def default(cls, n_layers: int, matching_layer: int) -> LoopConfig:
        _check_depth(n_layers, matching_layer)
        if matching_layer == n_layers:
            return cls(n_layers, n_layers, passes=1)
        return cls(matching_layer + 1, min(matching_layer + 2, n_layers))

    def validate(self, n_layers: int, matching_layer: int) -> None:
        _check_depth(n_layers, matching_layer)
        if self.end > n_layers:
            raise ValueError("Loop end cannot exceed n_layers")
        # The frozen retrieval encoder executes the original prefix exactly once.
        if self.passes > 1 and self.start <= matching_layer:
            raise ValueError("Loop repeats must start after the matching layer")

    def schedule(self, n_layers: int) -> tuple[LoopStep, ...]:
        """Build once. Each tuple position owns a KV slot, even for shared layers."""
        if type(n_layers) is not int or n_layers < self.end:
            raise ValueError("n_layers must be an integer covering the loop span")
        steps = [LoopStep(i, 0) for i in range(1, self.end + 1)]
        for p in range(1, self.passes):
            steps.extend(LoopStep(i, p) for i in range(self.start, self.end + 1))
        steps.extend(LoopStep(i, 0) for i in range(self.end + 1, n_layers + 1))
        return tuple(steps)

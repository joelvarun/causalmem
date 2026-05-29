"""Time-based relevance decay functions for memory scoring."""

import math
import time


def exponential_decay(timestamp: float, half_life: float = 3600.0) -> float:
    """Exponential decay based on wall-clock age. Returns value in [0, 1]."""
    age = max(0.0, time.time() - timestamp)
    return math.exp(-0.693 * age / half_life)


class SimulatedDecay:
    """Decay function that uses a synthetic clock for reproducible benchmarks."""

    def __init__(self, current_time: float, half_life: float = 900.0):
        self.current_time = current_time
        self.half_life = half_life

    def __call__(self, timestamp: float) -> float:
        age = max(0.0, self.current_time - timestamp)
        return math.exp(-0.693 * age / self.half_life)

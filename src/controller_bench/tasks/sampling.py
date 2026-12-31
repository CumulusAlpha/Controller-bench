"""Seed scheduling and tabletop placement for procedural task plugins."""

from collections.abc import Iterable, Iterator
from itertools import islice
from math import hypot, isfinite
from random import Random


class SeedManager:
    """Schedule a fixed range of episode seeds, optionally skipping known seeds."""

    def __init__(self, seed: int, num_episodes: int, *, skip_seeds: Iterable[int] = ()):
        if num_episodes < 1:
            raise ValueError("num_episodes must be positive")
        self.seeds = range(seed, seed + num_episodes)
        self.skip_seeds = frozenset(skip_seeds)

    def __iter__(self) -> Iterator[int]:
        return (seed for seed in self.seeds if seed not in self.skip_seeds)

    def batches(self, size: int) -> Iterator[list[int]]:
        """Yield each scheduled seed once, including a short final batch."""
        if size < 1:
            raise ValueError("batch size must be positive")
        seeds = iter(self)
        while batch := list(islice(seeds, size)):
            yield batch


class LayoutManager:
    """Sample world-space XY centres in metres for one episode."""

    def __init__(self, seed: int):
        self.rng = Random(seed)
        self._footprints: list[tuple[float, float, float]] = []

    def sample_xy(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        radius: float = 0.0,
        max_attempts: int = 100,
    ) -> tuple[float, float]:
        """Reserve a circular footprint. Ranges constrain the centre, not the edges."""
        for low, high in (x_range, y_range):
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError("Expected finite, ordered XY bounds")
        if not isfinite(radius) or radius < 0 or max_attempts < 1:
            raise ValueError("Expected a nonnegative finite radius and positive attempt limit")
        for _ in range(max_attempts):
            x = self.rng.uniform(*x_range)
            y = self.rng.uniform(*y_range)
            if all(hypot(x - px, y - py) >= radius + r for px, py, r in self._footprints):
                self._footprints.append((x, y, radius))
                return x, y
        raise ValueError(f"No free placement found in {max_attempts} attempts")

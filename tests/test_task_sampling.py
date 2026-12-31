from random import Random

import pytest

from controller_bench.tasks import LayoutManager, SeedManager


def test_seed_range_and_partial_batch():
    seeds = SeedManager(4, 6, skip_seeds=[5, 20])
    assert list(seeds) == [4, 6, 7, 8, 9]
    assert list(seeds.batches(2)) == [[4, 6], [7, 8], [9]]
    with pytest.raises(ValueError):
        list(seeds.batches(0))


def test_layout_replays_previous_xy_sampling_order():
    layout = LayoutManager(7)
    rng = Random(7)
    for _ in range(3):
        assert layout.sample_xy((-1, 1), (1, 2)) == (rng.uniform(-1, 1), rng.uniform(1, 2))


def test_footprint_clearance_and_exhaustion():
    layout = LayoutManager(0)
    layout.sample_xy((0, 0), (0, 0), radius=1)
    with pytest.raises(ValueError, match="No free placement"):
        layout.sample_xy((1, 1), (0, 0), radius=0.5, max_attempts=2)
    assert layout.sample_xy((1.5, 1.5), (0, 0), radius=0.5) == (1.5, 0)

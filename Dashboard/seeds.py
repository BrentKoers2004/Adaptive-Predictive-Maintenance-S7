"""
One experiment seed is split into independent child seeds, one per purpose.
Every model, stream and (later) detector in a run gets the same SeedPlan for a seed,
so differences between methods come from the method, never from the data.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeedPlan:
    seed: int           # experiment seed chosen in the dashboard
    base_order: int     # order of the base engines
    intro_order: int    # order of the intro engines
    mixing: int         # base or intro choice per position in gradual drift
    model: int          # randomness inside a model (e.g. Forest)
    detector: int       # randomness inside a drift detector (e.g. KSWIN)


def seed_plan(seed: int) -> SeedPlan:
    # SeedSequence children are statistically independent; child i only depends on (seed, i),
    # so adding a purpose at the end later keeps all existing child seeds the same
    children = np.random.SeedSequence(seed).spawn(5)
    base_order, intro_order, mixing, model, detector = (int(child.generate_state(1)[0]) for child in children)
    return SeedPlan(seed=seed, base_order=base_order, intro_order=intro_order, mixing=mixing,
                    model=model, detector=detector)


def seed_range(first: int, count: int) -> tuple[int, ...]:
    # Consecutive seeds; stored explicitly in the config so a run can be reproduced exactly
    return tuple(range(first, first + count))

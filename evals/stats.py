"""Small-sample statistics for the evals: so "+1 question" is reported as what it is.

wilson(k, n)          95% interval of a share (better than +-1.96*SE when n is small or the share is near 0 or 1)
mcnemar_exact(b, c)   paired test of two systems on the same questions: b = only A right, c = only B right
paired_bootstrap(..)  95% interval of B's share minus A's, resampling questions
"""

import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value: under 'no difference', each discordant question is a coin flip."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def paired_bootstrap(a: list[bool], b: list[bool], rounds: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval of mean(b) - mean(a); a[i] and b[i] are the same question."""
    assert len(a) == len(b) and a, "the same questions, at least one"
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(
        sum(b[i] - a[i] for i in (rng.randrange(n) for _ in range(n))) / n for _ in range(rounds)
    )
    return (round(diffs[int(0.025 * rounds)], 3), round(diffs[int(0.975 * rounds) - 1], 3))

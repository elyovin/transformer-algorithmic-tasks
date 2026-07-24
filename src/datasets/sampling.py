"""Operand sampling shared by the dataset and the evaluation module.

Keeping a single sampler here guarantees the deterministic eval sets used by
the training monitor and by the length-generalization curve are generated
identically.
"""

from __future__ import annotations


def sample_operand(length: int, randint) -> int:
    """Sample a ``length``-digit non-negative integer.

    Args:
        length: number of digits.
        randint: a ``randint(low, high)`` callable returning an int in
            ``[low, high)`` (numpy convention: ``np.random.randint`` or
            ``np.random.Generator.integers``).

    A length ``> 1`` operand has a non-zero leading digit so the length is
    genuine; length ``1`` allows ``0``.

    Built digit-by-digit (Python big int) rather than ``randint(10**(length-1),
    10**length)`` because the numpy integer bound is int64-limited, so ``10 **
    length`` overflows past ~18 digits. The distribution is identical: a non-zero
    leading digit followed by uniform digits is uniform over all ``length``-digit
    numbers.
    """
    if length <= 1:
        return int(randint(0, 10))
    n = int(randint(1, 10))  # leading digit 1-9 keeps the length genuine
    for _ in range(length - 1):
        n = n * 10 + int(randint(0, 10))
    return n

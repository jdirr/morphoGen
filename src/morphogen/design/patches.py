"""Designs of patchy polygons: patches at the sites of the edges of a regular polygon, and
the designs that differ by more than a rotation (Burnside's lemma, as in Lin et al. 2026).

A polygon of ``n`` edges has ``k`` sites per edge, numbered clockwise around it from the first
site of its first edge: the site ``e k + s`` is the site ``s`` of the edge ``e`` (``s``
counted clockwise too). A design gives each site a kind of patch, ``0`` for none and ``1``
to ``l`` for the ``l`` kinds: a word of ``n k`` digits. Turning the polygon by one edge shifts
the word cyclically by ``k`` digits; a reflection reverses it (and turns it). Two designs are
the same tile when a rotation (and, if mirror images are not told apart, a reflection) maps
one onto the other.

By Burnside's lemma, the number of distinct designs is the mean over the group of the
designs each element keeps, ``(l + 1)`` to the power of its cycles on the sites. A rotation
by ``i`` edges has ``k gcd(i, n)`` cycles, so that under rotations alone

    N(n, k, l) = (1/n) Σ_{i=1}^{n} (l + 1)^(k gcd(i, n))

(Lin et al. 2026, eq. 9; the count of necklaces of ``n`` beads of ``(l + 1)^k`` colours). For
the square with three sites per edge and one kind, ``N = (2^12 + 2^3 + 2^6 + 2^3) / 4 =
1044``: the paper's 1043 leaves out the tile without patches. With the reflections too (the
dihedral group, bracelets), their cycles are counted on the sites.

:func:`patch_designs` lists one representative of each class, the smallest word of its orbit;
:func:`canonical_design` gives the representative of a design.
"""

from __future__ import annotations

import math

import numpy as np

#: Largest number of words that :func:`patch_designs` enumerates
MAX_WORDS = 1 << 24


def _check(n: int, sites: int, kinds: int) -> tuple[int, int, int]:
    n, sites, kinds = int(n), int(sites), int(kinds)
    if n < 1 or sites < 1 or kinds < 1:
        raise ValueError("designs: at least one edge, one site per edge and one kind of patch")
    return n, sites, kinds


def site_permutations(n: int = 4, sites: int = 3, reflections: bool = False) -> np.ndarray:
    """The elements of the group acting on the sites, as permutations (rows): ``w'[j] =
    w[perm[j]]``; the ``n`` rotations (by ``i`` edges clockwise, ``i = 0..n-1``), then, with
    ``reflections``, the ``n`` reflections (the word reversed, then turned)."""
    n, sites, _ = _check(n, sites, 1)
    m = n * sites
    j = np.arange(m)
    rows = [(j - i * sites) % m for i in range(n)]
    if reflections:
        rows += [(m - 1 - j - i * sites) % m for i in range(n)]
    return np.array(rows, dtype=np.int64)


def _cycles(perm: np.ndarray) -> int:
    seen = np.zeros(len(perm), dtype=bool)
    count = 0
    for start in range(len(perm)):
        if seen[start]:
            continue
        count += 1
        j = start
        while not seen[j]:
            seen[j] = True
            j = int(perm[j])
    return count


def count_designs(n: int = 4, sites: int = 3, kinds: int = 1, *, reflections: bool = False,
                  empty: bool = True) -> int:  # fmt: skip
    """The number of distinct designs of a polygon of ``n`` edges and ``sites`` sites per
    edge, with ``kinds`` kinds of patches, under its rotations (and reflections); without
    the polygon bare of patches if not ``empty``. Exact integers (Burnside's lemma)."""
    n, sites, kinds = _check(n, sites, kinds)
    states = kinds + 1
    if not reflections:
        total = sum(states ** (sites * math.gcd(i, n)) for i in range(1, n + 1))
        count = total // n
    else:
        perms = site_permutations(n, sites, True)
        total = sum(states ** _cycles(p) for p in perms)
        count = total // len(perms)
    return count - (0 if empty else 1)


def canonical_design(design, n: int = 4, sites: int = 3, *,
                     reflections: bool = False) -> np.ndarray:  # fmt: skip
    """The representative of a design (its digits, one per site): the smallest word, in
    the lexicographic order, among its images by the group."""
    word = np.asarray(design, dtype=np.int64).reshape(-1)
    perms = site_permutations(n, sites, reflections)
    if word.size != perms.shape[1]:
        raise ValueError(f"design: {perms.shape[1]} digits, one per site")
    images = word[perms]
    order = np.lexsort(images.T[::-1])
    return images[order[0]].copy()


def patch_designs(n: int = 4, sites: int = 3, kinds: int = 1, *, reflections: bool = False,
            empty: bool = True) -> np.ndarray:  # fmt: skip
    """One representative of each class of designs (rows of digits, in increasing order of
    their words): :func:`count_designs` rows."""
    n, sites, kinds = _check(n, sites, kinds)
    m = n * sites
    states = kinds + 1
    if states**m > MAX_WORDS:
        raise ValueError(f"designs: {states}^{m} words, more than {MAX_WORDS} to enumerate")
    codes = np.arange(states**m, dtype=np.int64)
    weights = states ** np.arange(m - 1, -1, -1, dtype=np.int64)  # the first site leads
    digits = (codes[:, None] // weights[None, :]) % states
    best = codes.copy()
    for perm in site_permutations(n, sites, reflections)[1:]:
        best = np.minimum(best, digits[:, perm] @ weights)
    reps = np.unique(best)
    if not empty:
        reps = reps[reps != 0]
    return (reps[:, None] // weights[None, :]) % states


def parse_design(text, n: int = 4, sites: int = 3) -> np.ndarray:
    """The bits of a design of one kind of patch: a word of ``n sites`` binary digits, or
    ``n`` edge codes (``0`` to ``2^sites - 1``, the first site of the edge the leading bit),
    such as ``"6461"`` for the square with three sites per edge."""
    s = "".join(str(text).split()).replace("_", "").replace(",", "")
    m = int(n) * int(sites)
    if len(s) == m and set(s) <= {"0", "1"}:
        return np.array([c == "1" for c in s], dtype=bool)
    top = 2 ** int(sites) - 1
    if len(s) == int(n) and s.isdigit() and all(int(c) <= top for c in s):
        bits = [(int(c) >> (int(sites) - 1 - b)) & 1 for c in s for b in range(int(sites))]
        return np.array(bits, dtype=bool)
    raise ValueError(
        f"design: {m} bits (0 or 1, one per site, clockwise) or {n} edge codes from 0 to "
        f"{top} (e.g. '{'6461'[:n] if n == 4 else '0' * n}'), got {text!r}"
    )


def edge_codes(bits, n: int = 4, sites: int = 3) -> str:
    """The edge codes of a design of one kind (the inverse of :func:`parse_design`)."""
    b = np.asarray(bits, dtype=np.int64).reshape(int(n), int(sites))
    weights = 2 ** np.arange(int(sites) - 1, -1, -1)
    return "".join(str(int(v)) for v in b @ weights)

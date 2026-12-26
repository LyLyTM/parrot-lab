"""Exact small-space laboratory for Pareto-guided compositional
perturbation testing, inspired by Parrot (arXiv:2612.41227).

Model (the lab's own formalisation; only the abstract of the paper was
read): a configuration assigns each of ``n`` perturbation types a level
in ``{0, 1, 2}`` (off / mild / strong), giving ``3**n`` configurations.
Each configuration has two exact rational objectives, both maximised:

* degradation ``D`` -- how much model performance drops, and
* fidelity ``F = 1 - loss`` -- how faithful the perturbed input stays.

Both objectives are sums of per-type terms plus pairwise interaction
terms (synergy / antagonism between co-occurring corruptions), all
``Fraction`` coefficients, so the true Pareto front of the whole space
is computable exactly by census.  Search strategies are then scored
against that census front under an evaluation budget: config-level
recall, objective-point recall, exact hypervolume ratio, and the
fraction of the space evaluated ("space cost").

Standard library only.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from fractions import Fraction

Config = tuple  # tuple[int, ...], one level per perturbation type
Point = tuple  # tuple[Fraction, Fraction] = (degradation, fidelity)


@dataclass(frozen=True)
class Instance:
    """One synthetic robustness-testing landscape.

    ``deg[i][level]`` / ``loss[i][level]`` / ``loss2[i][level]`` are the
    per-type contributions (level 0 is always 0).  ``pair_deg`` /
    ``pair_loss`` map ``(i, j)`` with ``i < j`` to an interaction
    coefficient scaled by ``level_i * level_j / 4``.  ``loss2`` is a
    second fidelity metric over the same configurations (the paper
    uses two fidelity metrics per benchmark).
    """

    deg: tuple
    loss: tuple
    loss2: tuple
    pair_deg: dict = field(default_factory=dict)
    pair_loss: dict = field(default_factory=dict)

    @property
    def n_types(self) -> int:
        return len(self.deg)

    def evaluate(self, cfg: Config, fidelity: int = 1) -> Point:
        """Exact (degradation, fidelity), both clipped to [0, 1]."""
        losses = self.loss if fidelity == 1 else self.loss2
        d = sum((self.deg[i][cfg[i]] for i in range(len(cfg))), Fraction(0))
        loss = sum((losses[i][cfg[i]] for i in range(len(cfg))), Fraction(0))
        for (i, j), v in self.pair_deg.items():
            if cfg[i] and cfg[j]:
                d += v * cfg[i] * cfg[j] / 4
        for (i, j), v in self.pair_loss.items():
            if cfg[i] and cfg[j]:
                loss += v * cfg[i] * cfg[j] / 4
        return (min(Fraction(1), max(Fraction(0), d)),
                min(Fraction(1), max(Fraction(0), 1 - loss)))

    def all_configs(self):
        return itertools.product(range(3), repeat=self.n_types)

    def census(self, fidelity: int = 1) -> dict:
        """Evaluate every configuration exactly."""
        return {cfg: self.evaluate(cfg, fidelity) for cfg in self.all_configs()}


def generate(seed: int, n_types: int = 5,
             interaction: Fraction = Fraction(1, 2)) -> Instance:
    """Deterministic synthetic instance with rational coefficients.

    ``interaction`` scales the pairwise degradation terms: 0 removes
    synergy/antagonism entirely (purely additive landscape).
    """
    rng = random.Random(seed)
    deg, loss, loss2 = [], [], []
    for _ in range(n_types):
        d1 = Fraction(rng.randint(2, 9), 100)
        deg.append((Fraction(0), d1, d1 + Fraction(rng.randint(1, 8), 100)))
        l1 = Fraction(rng.randint(1, 7), 100)
        loss.append((Fraction(0), l1, l1 + Fraction(rng.randint(1, 9), 100)))
        m1 = Fraction(rng.randint(1, 7), 100)
        loss2.append((Fraction(0), m1, m1 + Fraction(rng.randint(1, 9), 100)))
    pair_deg, pair_loss = {}, {}
    for i, j in itertools.combinations(range(n_types), 2):
        pair_deg[(i, j)] = Fraction(rng.randint(-4, 8), 100) * interaction
        pair_loss[(i, j)] = Fraction(rng.randint(-2, 6), 200)
    return Instance(tuple(deg), tuple(loss), tuple(loss2), pair_deg, pair_loss)


# ----------------------------------------------------------------------
# Pareto machinery (exact)
# ----------------------------------------------------------------------

def dominates(p: Point, q: Point) -> bool:
    """p weakly dominates q and is strictly better somewhere."""
    return p[0] >= q[0] and p[1] >= q[1] and p != q


def pareto_configs(points: dict) -> set:
    """Configs whose point is nondominated within ``points``.

    Ties keep every config attaining a nondominated point.
    """
    # Sort by degradation desc, then fidelity desc; a point is
    # nondominated iff its fidelity exceeds every fidelity seen at
    # strictly higher degradation, or equals the best fidelity at its
    # own degradation while that best is itself nondominated.
    items = sorted(points.items(), key=lambda kv: (kv[1][0], kv[1][1]),
                   reverse=True)
    out = set()
    best_f_higher_d = None  # max fidelity among strictly larger D
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and items[j][1][0] == items[i][1][0]:
            j += 1
        group = items[i:j]
        group_best_f = group[0][1][1]
        if best_f_higher_d is None or group_best_f > best_f_higher_d:
            for cfg, p in group:
                if p[1] == group_best_f:
                    out.add(cfg)
        if best_f_higher_d is None or group_best_f > best_f_higher_d:
            best_f_higher_d = group_best_f
        i = j
    return out


def pareto_points(points: dict) -> list:
    """Distinct nondominated points, sorted by degradation ascending."""
    cfgs = pareto_configs(points)
    return sorted({points[c] for c in cfgs})


def hypervolume(front_pts, ref=(Fraction(0), Fraction(0))) -> Fraction:
    """Exact dominated hypervolume (maximisation) w.r.t. ``ref``."""
    pts = sorted({p for p in front_pts if p[0] > ref[0] and p[1] > ref[1]})
    # keep only nondominated, fidelity strictly decreasing in D
    nd = []
    best_f = None
    for p in reversed(pts):
        if best_f is None or p[1] > best_f:
            nd.append(p)
            best_f = p[1]
    nd.reverse()
    hv = Fraction(0)
    prev_d = ref[0]
    for d, f in nd:
        hv += (d - prev_d) * (f - ref[1])
        prev_d = d
    return hv


def unsupported_points(front_pts) -> list:
    """Pareto points no weighted-sum scalarisation can ever return.

    A point is unsupported iff it lies strictly below the chord between
    two other front points (exact rational interpolation): every linear
    functional then prefers an endpoint of the chord.
    """
    pts = sorted(set(front_pts))
    out = []
    for p in pts:
        below = False
        for a, b in itertools.combinations(pts, 2):
            if a[0] < p[0] < b[0]:
                t = (p[0] - a[0]) / (b[0] - a[0])
                if a[1] + t * (b[1] - a[1]) > p[1]:
                    below = True
                    break
        if below:
            out.append(p)
    return out


def local_front(points: dict, predicate) -> set:
    """Pareto configs of the sub-space selected by ``predicate(cfg)``
    (a structural query in the paper's sense)."""
    return pareto_configs({c: p for c, p in points.items() if predicate(c)})


# ----------------------------------------------------------------------
# Search strategies under an evaluation budget
# ----------------------------------------------------------------------

class Evaluator:
    """Counts unique evaluations; repeat queries are free (cache reuse)."""

    def __init__(self, instance: Instance, budget: int):
        self.instance = instance
        self.budget = budget
        self.cache = {}

    def __call__(self, cfg: Config):
        if cfg in self.cache:
            return self.cache[cfg]
        if len(self.cache) >= self.budget:
            return None
        p = self.instance.evaluate(cfg)
        self.cache[cfg] = p
        return p

    @property
    def used(self) -> int:
        return len(self.cache)

    @property
    def exhausted(self) -> bool:
        return len(self.cache) >= self.budget


def neighbours(cfg: Config):
    """Configs differing in one type by one level step."""
    for i, lvl in enumerate(cfg):
        for nl in (lvl - 1, lvl + 1):
            if 0 <= nl <= 2:
                yield cfg[:i] + (nl,) + cfg[i + 1:]


def random_search(ev: Evaluator, seed: int) -> dict:
    rng = random.Random(seed)
    n = ev.instance.n_types
    space = list(ev.instance.all_configs())
    rng.shuffle(space)
    for cfg in space:
        if ev.exhausted:
            break
        ev(cfg)
    return ev.cache


def scalar_greedy(ev: Evaluator, weights=None) -> dict:
    """Hill-climb a grid of weighted sums w*D + (1-w)*F from the zero
    config, sharing one cache across weights (evaluation reuse)."""
    if weights is None:
        weights = [Fraction(k, 20) for k in range(21)]
    start = tuple(0 for _ in range(ev.instance.n_types))
    for w in weights:
        if ev.exhausted:
            break
        cur = start
        cur_p = ev(cur)
        if cur_p is None:
            break
        improved = True
        while improved and not ev.exhausted:
            improved = False
            best, best_score = cur, w * cur_p[0] + (1 - w) * cur_p[1]
            for nb in neighbours(cur):
                p = ev(nb)
                if p is None:
                    break
                score = w * p[0] + (1 - w) * p[1]
                if score > best_score:
                    best, best_score, best_p = nb, score, p
            if best != cur:
                cur, cur_p, improved = best, best_p, True
    return ev.cache


def pareto_local_search(ev: Evaluator, seed: int, restarts: int = 8) -> dict:
    """Expand the neighbourhood of the current nondominated archive;
    restart from a fresh random config when the archive is locally
    closed.  This is the deterministic archive analogue of NSGA-II."""
    rng = random.Random(seed)
    n = ev.instance.n_types
    space = list(ev.instance.all_configs())
    tried_starts = 0
    while not ev.exhausted and tried_starts < restarts:
        start = tuple(rng.randrange(3) for _ in range(n))
        if ev(start) is None:
            break
        tried_starts += 1
        while not ev.exhausted:
            archive = pareto_configs(ev.cache)
            frontier = [nb for cfg in archive for nb in neighbours(cfg)
                        if nb not in ev.cache]
            if not frontier:
                break
            rng.shuffle(frontier)
            for nb in frontier:
                if ev(nb) is None:
                    break
    return ev.cache


def _nondominated_sort(cfgs, points):
    """NSGA-II fast nondominated sort (float-free comparisons)."""
    fronts = []
    remaining = list(cfgs)
    while remaining:
        front = [c for c in remaining
                 if not any(dominates(points[o], points[c])
                            for o in remaining if o != c)]
        fronts.append(front)
        chosen = set(front)
        remaining = [c for c in remaining if c not in chosen]
    return fronts


def _crowding(front, points):
    """Crowding distance (float; only guides selection)."""
    dist = {c: 0.0 for c in front}
    if len(front) <= 2:
        return {c: float("inf") for c in front}
    for obj in (0, 1):
        ordered = sorted(front, key=lambda c: points[c][obj])
        lo, hi = points[ordered[0]][obj], points[ordered[-1]][obj]
        span = float(hi - lo) or 1.0
        dist[ordered[0]] = dist[ordered[-1]] = float("inf")
        for k in range(1, len(ordered) - 1):
            gap = float(points[ordered[k + 1]][obj]
                        - points[ordered[k - 1]][obj])
            if dist[ordered[k]] != float("inf"):
                dist[ordered[k]] += gap / span
    return dist


def nsga2(ev: Evaluator, seed: int, pop_size: int = 16,
          mutation: float = 0.15) -> dict:
    """Reduced NSGA-II: binary tournament on (rank, crowding), uniform
    crossover, per-gene mutation.  Budget counts unique evaluations."""
    rng = random.Random(seed)
    n = ev.instance.n_types
    pop = []
    while len(pop) < pop_size and not ev.exhausted:
        cfg = tuple(rng.randrange(3) for _ in range(n))
        if cfg not in pop and ev(cfg) is not None:
            pop.append(cfg)
    while not ev.exhausted and pop:
        points = ev.cache
        fronts = _nondominated_sort(pop, points)
        rank = {}
        crowd = {}
        for r, front in enumerate(fronts):
            cd = _crowding(front, points)
            for c in front:
                rank[c] = r
                crowd[c] = cd[c]

        def tournament():
            a, b = rng.choice(pop), rng.choice(pop)
            if (rank[a], -crowd[a]) <= (rank[b], -crowd[b]):
                return a
            return b

        children = []
        while len(children) < pop_size and not ev.exhausted:
            p1, p2 = tournament(), tournament()
            child = tuple(p1[i] if rng.random() < 0.5 else p2[i]
                          for i in range(n))
            child = tuple(rng.randrange(3) if rng.random() < mutation else g
                          for g in child)
            if ev(child) is None:
                break
            children.append(child)
        if not children:
            break
        combined = list(dict.fromkeys(pop + children))
        fronts = _nondominated_sort(combined, ev.cache)
        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(front)
            else:
                cd = _crowding(front, ev.cache)
                front = sorted(front, key=lambda c: -cd[c])
                new_pop.extend(front[:pop_size - len(new_pop)])
                break
        pop = new_pop
    return ev.cache


STRATEGIES = {
    "random": lambda ev, seed: random_search(ev, seed),
    "scalar-greedy": lambda ev, seed: scalar_greedy(ev),
    "pareto-local": lambda ev, seed: pareto_local_search(ev, seed),
    "nsga2": lambda ev, seed: nsga2(ev, seed),
}


def score(found: dict, census_points: dict) -> dict:
    """Exact quality of a search result against the census front."""
    true_cfgs = pareto_configs(census_points)
    true_pts = {census_points[c] for c in true_cfgs}
    found_front = pareto_configs(found)
    found_pts = {found[c] for c in found_front}
    hv_true = hypervolume(true_pts)
    nadir = (Fraction(0), min(p[1] for p in true_pts))
    hv_nadir_true = hypervolume(true_pts, nadir)
    return {
        "evaluated": len(found),
        "space": Fraction(len(found), len(census_points)),
        "recall_cfg": Fraction(len(found_front & true_cfgs), len(true_cfgs)),
        "recall_pt": Fraction(len(found_pts & true_pts), len(true_pts)),
        "hv_ratio": (hypervolume(found_pts) / hv_true
                     if hv_true else Fraction(1)),
        "hv_ratio_nadir": (hypervolume(found_pts, nadir) / hv_nadir_true
                           if hv_nadir_true else Fraction(1)),
        "front_found": len(found_front),
        "front_true": len(true_cfgs),
    }

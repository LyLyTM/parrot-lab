import itertools
import unittest
from fractions import Fraction

from parrot.core import (
    Evaluator, Instance, dominates, generate, hypervolume, local_front,
    neighbours, nsga2, pareto_configs, pareto_points, pareto_local_search,
    random_search, scalar_greedy, score, unsupported_points,
)


def brute_front(points):
    return {c for c, p in points.items()
            if not any(dominates(q, p) for q in points.values())}


class TestModel(unittest.TestCase):
    def test_zero_config_is_origin(self):
        inst = generate(3)
        self.assertEqual(inst.evaluate((0, 0, 0, 0, 0)),
                         (Fraction(0), Fraction(1)))

    def test_evaluate_exact_fractions_and_bounds(self):
        inst = generate(7)
        for cfg in inst.all_configs():
            d, f = inst.evaluate(cfg)
            self.assertIsInstance(d, Fraction)
            self.assertIsInstance(f, Fraction)
            self.assertTrue(0 <= d <= 1 and 0 <= f <= 1)

    def test_additive_when_no_interaction(self):
        inst = generate(5, interaction=Fraction(0))
        self.assertTrue(all(v == 0 for v in inst.pair_deg.values()))
        cfg = (2, 1, 0, 2, 1)
        expect_d = sum(inst.deg[i][cfg[i]] for i in range(5))
        self.assertEqual(inst.evaluate(cfg)[0], min(Fraction(1), expect_d))

    def test_interaction_term_formula(self):
        deg = ((Fraction(0), Fraction(1, 10), Fraction(1, 5)),) * 2
        loss = ((Fraction(0), Fraction(1, 20), Fraction(1, 10)),) * 2
        inst = Instance(deg, loss, loss,
                        pair_deg={(0, 1): Fraction(1, 10)},
                        pair_loss={(0, 1): Fraction(1, 20)})
        d, f = inst.evaluate((2, 2))
        self.assertEqual(d, Fraction(1, 5) * 2 + Fraction(1, 10))
        self.assertEqual(f, 1 - (Fraction(1, 10) * 2 + Fraction(1, 20)))

    def test_deterministic_generation(self):
        self.assertEqual(generate(11), generate(11))
        self.assertNotEqual(generate(11), generate(12))

    def test_neighbours(self):
        self.assertEqual(len(list(neighbours((0, 0, 0)))), 3)
        self.assertEqual(len(list(neighbours((1, 1, 1)))), 6)
        self.assertEqual(len(list(neighbours((2, 2, 2)))), 3)


class TestPareto(unittest.TestCase):
    def test_front_matches_brute_force(self):
        for seed in range(8):
            cen = generate(seed).census()
            self.assertEqual(pareto_configs(cen), brute_front(cen))

    def test_front_points_antichain(self):
        pts = pareto_points(generate(2).census())
        for a, b in itertools.combinations(pts, 2):
            self.assertFalse(dominates(a, b) or dominates(b, a))
        ds = [p[0] for p in pts]
        fs = [p[1] for p in pts]
        self.assertEqual(ds, sorted(ds))
        self.assertEqual(fs, sorted(fs, reverse=True))

    def test_ties_keep_all_configs(self):
        pts = {(0,): (Fraction(1, 2), Fraction(1, 2)),
               (1,): (Fraction(1, 2), Fraction(1, 2)),
               (2,): (Fraction(1, 4), Fraction(1, 4))}
        self.assertEqual(pareto_configs(pts), {(0,), (1,)})

    def test_hypervolume_exact(self):
        pts = [(Fraction(1, 2), Fraction(1, 2)),
               (Fraction(1), Fraction(1, 4))]
        # 1/2*1/2 + 1/2*1/4 = 3/8
        self.assertEqual(hypervolume(pts), Fraction(3, 8))
        self.assertEqual(hypervolume([]), Fraction(0))
        # dominated points do not change it
        self.assertEqual(hypervolume(pts + [(Fraction(1, 4), Fraction(1, 4))]),
                         Fraction(3, 8))

    def test_unsupported_points(self):
        convex = [(Fraction(0), Fraction(1)), (Fraction(1, 2), Fraction(3, 4)),
                  (Fraction(1), Fraction(0))]
        self.assertEqual(unsupported_points(convex), [])
        dented = [(Fraction(0), Fraction(1)), (Fraction(1, 2), Fraction(1, 4)),
                  (Fraction(1), Fraction(0))]
        self.assertEqual(unsupported_points(dented),
                         [(Fraction(1, 2), Fraction(1, 4))])

    def test_weighted_sum_never_returns_unsupported(self):
        # exact check on census fronts: argmax of any of 41 weights is
        # always a supported point (or a tie at a supported point)
        for seed in range(6):
            cen = generate(seed).census()
            pts = pareto_points(cen)
            unsup = set(unsupported_points(pts))
            for k in range(41):
                w = Fraction(k, 40)
                best = max(w * p[0] + (1 - w) * p[1] for p in pts)
                winners = {p for p in pts if w * p[0] + (1 - w) * p[1] == best}
                self.assertFalse(winners <= unsup and winners)

    def test_local_front_subset_of_subspace(self):
        cen = generate(4).census()
        lf = local_front(cen, lambda c: c[0] == 0)
        self.assertTrue(all(c[0] == 0 for c in lf))
        sub = {c: p for c, p in cen.items() if c[0] == 0}
        self.assertEqual(lf, brute_front(sub))


class TestStrategies(unittest.TestCase):
    def test_budget_never_exceeded(self):
        inst = generate(1)
        for name, fn in [("random", lambda ev: random_search(ev, 9)),
                         ("scalar", scalar_greedy),
                         ("pls", lambda ev: pareto_local_search(ev, 9)),
                         ("nsga2", lambda ev: nsga2(ev, 9))]:
            ev = Evaluator(inst, 40)
            fn(ev)
            self.assertLessEqual(ev.used, 40, name)
            self.assertTrue(all(c in ev.cache for c in ev.cache))

    def test_cache_reuse_is_free(self):
        ev = Evaluator(generate(1), 5)
        cfg = (1, 2, 0, 1, 2)
        self.assertEqual(ev(cfg), ev(cfg))
        self.assertEqual(ev.used, 1)

    def test_full_budget_recovers_front(self):
        inst = generate(6)
        cen = inst.census()
        ev = Evaluator(inst, len(cen))
        random_search(ev, 3)
        s = score(ev.cache, cen)
        self.assertEqual(s["recall_cfg"], 1)
        self.assertEqual(s["hv_ratio"], 1)
        self.assertEqual(s["space"], 1)

    def test_score_of_empty_is_zero(self):
        cen = generate(6).census()
        s = score({}, cen)
        self.assertEqual(s["recall_cfg"], 0)
        self.assertEqual(s["hv_ratio"], 0)

    def test_scalar_greedy_saturates_below_full_recall(self):
        # with an effectively unlimited budget scalar-greedy still stops
        # (finite weights, finite climbs) and uses far less than census
        inst = generate(1000)
        ev = Evaluator(inst, 10 ** 6)
        scalar_greedy(ev)
        self.assertLess(ev.used, 243)

    def test_strategies_beat_random_on_average(self):
        # small deterministic check on held-out seeds
        totals = {"random": Fraction(0), "nsga2": Fraction(0),
                  "scalar": Fraction(0)}
        for seed in range(2000, 2012):
            inst = generate(seed)
            cen = inst.census()
            for name, fn in [("random", lambda ev: random_search(ev, seed)),
                             ("nsga2", lambda ev: nsga2(ev, seed)),
                             ("scalar", scalar_greedy)]:
                ev = Evaluator(inst, 96)
                fn(ev)
                totals[name] += score(ev.cache, cen)["recall_cfg"]
        self.assertGreater(totals["nsga2"], totals["random"])
        self.assertGreater(totals["scalar"], totals["random"])


if __name__ == "__main__":
    unittest.main()

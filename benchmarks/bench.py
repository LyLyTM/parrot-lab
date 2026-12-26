"""Benchmark tables for parrot-lab.  All fronts are census-exact;
strategies are scored against them.  Seeds 1000+ are held out from the
seeds used to pick NSGA-II population/mutation defaults."""

import statistics
from fractions import Fraction

from parrot.core import (
    STRATEGIES, Evaluator, generate, local_front, pareto_configs,
    pareto_points, scalar_greedy, score, unsupported_points,
)

SEEDS = range(1000, 1030)


def mean(xs):
    return statistics.mean(xs)


def table1_front_census():
    print("== 1. Census front size vs interaction strength (30 instances) ==")
    print(f"{'interaction':>11} {'front cfg':>9} {'front pts':>9} "
          f"{'unsupported':>11} {'dominated%':>10}")
    for inter in [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1)]:
        fc, fp, un = [], [], []
        for seed in SEEDS:
            cen = generate(seed, interaction=inter).census()
            fr = pareto_configs(cen)
            pts = pareto_points(cen)
            fc.append(len(fr))
            fp.append(len(pts))
            un.append(len(unsupported_points(pts)) / len(pts))
        print(f"{float(inter):>11.2f} {mean(fc):>9.1f} {mean(fp):>9.1f} "
              f"{mean(un):>11.3f} {100 * (1 - mean(fc) / 243):>9.1f}%")


def table2_budget_sweep():
    print("\n== 2. Recall / hypervolume vs evaluation budget (30 instances) ==")
    print(f"{'budget':>6} {'strategy':>14} {'recall':>7} {'hv(0,0)':>8} "
          f"{'hv nadir':>8} {'space':>6}")
    censuses = {}
    for budget in [24, 48, 96, 160]:
        for name, fn in STRATEGIES.items():
            rc, hv, hvn, sp = [], [], [], []
            for seed in SEEDS:
                inst = generate(seed)
                cen = censuses.setdefault(seed, inst.census())
                ev = Evaluator(inst, budget)
                fn(ev, seed * 7 + 1)
                s = score(ev.cache, cen)
                rc.append(float(s["recall_cfg"]))
                hv.append(float(s["hv_ratio"]))
                hvn.append(float(s["hv_ratio_nadir"]))
                sp.append(float(s["space"]))
            print(f"{budget:>6} {name:>14} {mean(rc):>7.3f} {mean(hv):>8.3f} "
                  f"{mean(hvn):>8.3f} {mean(sp):>6.3f}")


def table3_scalar_ceiling():
    print("\n== 3. Scalar-greedy saturation: unlimited budget (30 instances) ==")
    used, rc, hv = [], [], []
    for seed in SEEDS:
        inst = generate(seed)
        cen = inst.census()
        ev = Evaluator(inst, 10 ** 6)
        scalar_greedy(ev)
        s = score(ev.cache, cen)
        used.append(ev.used)
        rc.append(float(s["recall_cfg"]))
        hv.append(float(s["hv_ratio_nadir"]))
    print(f"evaluations used: mean {mean(used):.1f} of 243 "
          f"(space {mean(used) / 243:.3f}); recall ceiling {mean(rc):.3f}; "
          f"hv-nadir {mean(hv):.3f}")
    print("21 weights x hill-climb simply stops: the missing front configs "
          "are never visited, mostly unsupported points.")


def table4_local_fronts():
    print("\n== 4. Structural queries: local fronts (30 instances) ==")
    queries = [
        ("type0 off", lambda c: c[0] == 0),
        ("type0 strong", lambda c: c[0] == 2),
        ("at most 2 active", lambda c: sum(1 for x in c if x) <= 2),
        ("no strong level", lambda c: all(x <= 1 for x in c)),
        ("at least 3 active", lambda c: sum(1 for x in c if x) >= 3),
    ]
    print(f"{'query':>18} {'subspace':>8} {'local front':>11} "
          f"{'globally dom.':>13} {'share':>6}")
    for label, pred in queries:
        sub_n, lf_n, extra = [], [], []
        for seed in SEEDS:
            cen = generate(seed).census()
            fr = pareto_configs(cen)
            lf = local_front(cen, pred)
            sub_n.append(sum(1 for c in cen if pred(c)))
            lf_n.append(len(lf))
            extra.append(len(lf - fr))
        print(f"{label:>18} {mean(sub_n):>8.0f} {mean(lf_n):>11.1f} "
              f"{mean(extra):>13.1f} {mean(extra) / mean(lf_n):>6.3f}")


def table5_fidelity_metrics():
    print("\n== 5. Two fidelity metrics, same configs (30 instances) ==")
    jac, only1, only2, both = [], [], [], []
    for seed in SEEDS:
        inst = generate(seed)
        fr1 = pareto_configs(inst.census(1))
        fr2 = pareto_configs(inst.census(2))
        jac.append(len(fr1 & fr2) / len(fr1 | fr2))
        both.append(len(fr1 & fr2))
        only1.append(len(fr1 - fr2))
        only2.append(len(fr2 - fr1))
    print(f"front Jaccard between metrics: {mean(jac):.3f}; shared configs "
          f"{mean(both):.1f}, only metric1 {mean(only1):.1f}, "
          f"only metric2 {mean(only2):.1f}")
    print("Choosing the fidelity metric changes most of the front: a "
          "config optimal under one metric is usually dominated under "
          "the other.")


def table6_scaling_types():
    print("\n== 6. Scaling in perturbation types (20 instances each) ==")
    print(f"{'types':>5} {'space':>6} {'front':>7} {'front%':>7} "
          f"{'unsupported':>11} {'nsga2 recall@40%':>16}")
    for n in [4, 5, 6, 7]:
        fc, un, rc = [], [], []
        for seed in range(1000, 1020):
            inst = generate(seed, n_types=n)
            cen = inst.census()
            fr = pareto_configs(cen)
            pts = pareto_points(cen)
            fc.append(len(fr))
            un.append(len(unsupported_points(pts)) / len(pts))
            ev = Evaluator(inst, int(0.4 * len(cen)))
            STRATEGIES["nsga2"](ev, seed)
            rc.append(float(score(ev.cache, cen)["recall_cfg"]))
        print(f"{n:>5} {3 ** n:>6} {mean(fc):>7.1f} "
              f"{100 * mean(fc) / 3 ** n:>6.1f}% {mean(un):>11.3f} "
              f"{mean(rc):>16.3f}")


def table7_reuse():
    print("\n== 7. Evaluation reuse (30 instances) ==")
    shared, fresh, local_extra = [], [], []
    for seed in SEEDS:
        inst = generate(seed)
        ev = Evaluator(inst, 10 ** 6)
        scalar_greedy(ev)
        shared.append(ev.used)
        total = 0
        for k in range(21):
            evk = Evaluator(inst, 10 ** 6)
            scalar_greedy(evk, [Fraction(k, 20)])
            total += evk.used
        fresh.append(total)
        # after a 96-budget NSGA-II run, answering the local query
        # "type0 off" exactly needs only the unevaluated part
        ev2 = Evaluator(inst, 96)
        STRATEGIES["nsga2"](ev2, seed)
        sub = [c for c in inst.all_configs() if c[0] == 0]
        local_extra.append(sum(1 for c in sub if c not in ev2.cache))
    print(f"scalar-greedy 21 weights: shared cache {mean(shared):.1f} evals "
          f"vs {mean(fresh):.1f} fresh per weight "
          f"(saving {100 * (1 - mean(shared) / mean(fresh)):.0f}%)")
    print(f"local query 'type0 off' after NSGA-II(96): "
          f"{mean(local_extra):.1f} extra evals of 81 subspace configs")


def table8_front_composition():
    print("\n== 8. What front configs look like (30 instances) ==")
    active, strong, deg, fid = [], [], [], []
    for seed in SEEDS:
        cen = generate(seed).census()
        for c in pareto_configs(cen):
            active.append(sum(1 for x in c if x))
            strong.append(sum(1 for x in c if x == 2))
            deg.append(float(cen[c][0]))
            fid.append(float(cen[c][1]))
    print(f"front config: {mean(active):.2f} active types of 5, "
          f"{mean(strong):.2f} at strong level; degradation "
          f"{min(deg):.3f}..{max(deg):.3f}, fidelity "
          f"{min(fid):.3f}..{max(fid):.3f}")


def table9_budget_for_recall():
    print("\n== 9. Budget needed for recall >= 0.90 (30 instances, "
          "grid search) ==")
    budgets = [24, 36, 48, 64, 80, 96, 120, 144, 168, 192, 216, 243]
    censuses = {seed: generate(seed).census() for seed in SEEDS}
    for name, fn in STRATEGIES.items():
        needed, reached = [], 0
        for seed in SEEDS:
            inst = generate(seed)
            hit = None
            for b in budgets:
                ev = Evaluator(inst, b)
                fn(ev, seed * 7 + 1)
                if score(ev.cache, censuses[seed])["recall_cfg"] >= Fraction(9, 10):
                    hit = b
                    break
            if hit is not None:
                needed.append(hit)
                reached += 1
        if needed:
            print(f"{name:>14}: reached in {reached}/30 instances, "
                  f"median budget {statistics.median(needed):.0f} "
                  f"({statistics.median(needed) / 243:.2f} of space)")
        else:
            print(f"{name:>14}: never reached recall 0.90 on the grid")


def table10_epsilon_cover():
    print("\n== 10. Epsilon-cover of the true front (30 instances) ==")
    print("Greedy smallest subset of front points covering every front "
          "point within eps in both objectives:")
    for eps in [Fraction(1, 100), Fraction(1, 50), Fraction(1, 20),
                Fraction(1, 10)]:
        sizes, fracs = [], []
        for seed in SEEDS:
            pts = pareto_points(generate(seed).census())
            uncovered = set(pts)
            chosen = 0
            while uncovered:
                best = max(pts, key=lambda p: sum(
                    1 for q in uncovered
                    if p[0] >= q[0] - eps and p[1] >= q[1] - eps))
                uncovered = {q for q in uncovered
                             if not (best[0] >= q[0] - eps
                                     and best[1] >= q[1] - eps)}
                chosen += 1
            sizes.append(chosen)
            fracs.append(chosen / len(pts))
        print(f"eps={float(eps):.2f}: cover {mean(sizes):.1f} points "
              f"({mean(fracs):.3f} of front)")


if __name__ == "__main__":
    table1_front_census()
    table2_budget_sweep()
    table3_scalar_ceiling()
    table4_local_fronts()
    table5_fidelity_metrics()
    table6_scaling_types()
    table7_reuse()
    table8_front_composition()
    table9_budget_for_recall()
    table10_epsilon_cover()

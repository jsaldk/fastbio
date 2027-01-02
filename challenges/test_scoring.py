"""Synthetic arithmetic fixtures only. No submitted FastBio results."""
from copy import deepcopy
from math import inf, nan
import unittest

from scoring import score


TOOLS = {"fixture-a", "fixture-b"}


def exact(pr=1, **changes):
    row = dict(id="fixture-a", lane="exact", by="tester", pr=pr,
               date="2026-01-01", result="Synthetic unit test",
               benchmark="sort, fixture, CPU, build A, --sort, cold",
               base="a" * 40, times=[[0.11, 0.10] for _ in range(7)],
               error=0, identical=True, invariants=True, field="", scale=0)
    row.update(changes)
    return row


def pareto(pr=1, **changes):
    row = exact(pr, lane="pareto", times=[[0.15, 0.10] for _ in range(7)],
                identical=False, error=1e-6, field="duration (s)", scale=0.25)
    row.update(changes)
    return row


class ScoringTests(unittest.TestCase):
    def reject(self, *rows):
        with self.assertRaises(ValueError):
            score(TOOLS, list(rows))

    def test_empty_and_sorted_without_mutating_sources(self):
        self.assertEqual(score(TOOLS, []), [])
        rows = [exact(), pareto(2, date="2026-02-02"), exact(3)]
        before = deepcopy(rows)
        out = score(TOOLS, rows)
        self.assertEqual(rows, before)
        self.assertEqual([r["pr"] for r in out], [2, 1, 3])
        self.assertEqual([r["speed"] for r in out], [1.50, 1.10, 1.10])
        self.assertTrue(all(r["frontier"] is True for r in out))

    def test_median_of_paired_ratios_including_even_counts(self):
        # Median ratio is 3.5. The ratio of medians would be about 2.02.
        times = [[4, 1]] * 4 + [[200, 100]] * 3 + [[300, 100]]
        self.assertEqual(score(TOOLS, [exact(times=times)])[0]["speed"], 3.5)

    def test_six_sevenths_uses_ceiling_and_excludes_ties(self):
        for n, wins in ((7, 6), (8, 7), (13, 12), (14, 12), (15, 13)):
            with self.subTest(n=n):
                times = [[2, 1]] * wins + [[1, 1]] * (n - wins)
                self.assertEqual(score(TOOLS, [exact(times=times)])[0]["speed"], 2)
                times[0] = [1, 3]
                self.reject(exact(times=times))

    def test_bad_pair_cannot_hide_behind_good_median(self):
        for pair in (None, [], [1], [1, 2, 3], "12", [1, True], [0, 1],
                     [1, -1], [1, "1"], [nan, 1], [1, inf], [1, 10**400]):
            with self.subTest(pair=pair):
                self.reject(exact(times=[[2, 1]] * 6 + [pair]))
        for times in (None, [], [[2, 1]] * 6, [[1e308, 1e-308]] * 7):
            self.reject(exact(times=times))

    def test_exact_gate(self):
        for change in (dict(identical=False), dict(error=1e-15), dict(field="value"),
                       dict(times=[[1.09999, 1]] * 7)):
            with self.subTest(change=change):
                self.reject(exact(**change))

    def test_pareto_gate(self):
        for change in (dict(identical=True), dict(error=0), dict(error=-1e-7),
                       dict(error=1.00001e-6), dict(field=" "), dict(scale=0),
                       dict(times=[[1.49999, 1]] * 7)):
            with self.subTest(change=change):
                self.reject(pareto(**change))

    def test_schema_metadata_and_attestations(self):
        with self.assertRaises(ValueError):
            score(TOOLS, {})
        self.reject(None)
        for field in exact():
            row = exact()
            del row[field]
            self.reject(row)
        for make in (exact, pareto):
            for change in (dict(id="no-such-tool"), dict(id=[]), dict(lane="fastest"),
                           dict(by="@tester"), dict(pr=True), dict(pr=0),
                           dict(date="2026-02-30"), dict(date="20260101"), dict(result=""),
                           dict(benchmark=" "), dict(base="a" * 39), dict(base="z" * 40),
                           dict(invariants=False), dict(invariants=1), dict(identical=0),
                           dict(identical=1), dict(error=False), dict(error=nan),
                           dict(scale=-1), dict(scale=inf), dict(scale=True), dict(field=None),
                           dict(frontier=True), dict(speed=50)):
                with self.subTest(make=make.__name__, change=change):
                    self.reject(make(**change))
        self.reject(exact(), pareto())

    def test_fixed_error_definition_per_group(self):
        self.reject(pareto(), pareto(2, field="distance (m)"))
        self.reject(pareto(), pareto(2, scale=10))
        self.assertEqual(len(score(TOOLS, [pareto(), pareto(2, scale=10, base="b"*40)])), 2)

    def test_frontier_across_lanes_with_ties_and_tradeoffs(self):
        rows = [exact(1), exact(2, times=[[2, 1]] * 7), pareto(3),
                pareto(4, times=[[2, 1]] * 7),
                pareto(5, times=[[3, 1]] * 7, error=1e-6),
                pareto(6, times=[[3, 1]] * 7, error=5e-7),
                pareto(7, times=[[3, 1]] * 7, error=5e-7),
                pareto(8, times=[[4, 1]] * 7, error=8e-7)]
        for ordered in (rows, rows[::-1]):
            out = score(TOOLS, ordered)
            self.assertEqual({r["pr"] for r in out if r["frontier"]}, {2, 6, 7, 8})
            self.assertEqual(len(out), len(rows))

    def test_only_matched_workloads_compete(self):
        rows = [exact(1, times=[[10, 1]] * 7), pareto(2, id="fixture-b"),
                pareto(3, benchmark="sort, fixture, CPU, build A, --sort, warm"),
                pareto(4, base="b" * 40), pareto(5, base="A" * 40)]
        out = score(TOOLS, rows)
        self.assertEqual([r["frontier"] for r in out], [True, True, True, True, False])


if __name__ == "__main__":
    unittest.main()

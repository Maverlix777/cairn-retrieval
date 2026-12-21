import unittest

from cairn.fusion import rrf
from cairn.router import RouteConfig, route


class RRFTests(unittest.TestCase):
    def test_agreement_beats_single_list(self):
        fused = [i for i, _ in rrf([[1, 2, 3], [3, 2, 9], [2, 7]])]
        self.assertEqual(fused[0], 2)          # present high in all three lists
        self.assertEqual(set(fused), {1, 2, 3, 7, 9})

    def test_deterministic_ties(self):
        self.assertEqual(rrf([[5], [4]]), rrf([[5], [4]]))
        self.assertEqual([i for i, _ in rrf([[5], [4]])], [4, 5])

    def test_empty(self):
        self.assertEqual(rrf([]), [])
        self.assertEqual(rrf([[], []]), [])


class RouterTests(unittest.TestCase):
    cfg = RouteConfig()                        # min -6, confident 1, 4 for agents, 20 for humans

    def items(self, n, top=0.0):
        out = [dict(id=i, text=f"t{i}", score=0.0 - i * 0.01) for i in range(n)]
        if out:
            out[0]["score"] = top
        return out

    def test_human_gets_twenty_without_selector(self):
        items = self.items(40)
        chosen, used = route("q", items, "human", None, self.cfg)
        self.assertEqual((chosen, used), (items[:20], False))

    def test_confident_agent_gets_four_without_selector(self):
        items = self.items(40, top=1.0)
        self.assertEqual(route("q", items, "agent", None, self.cfg), (items[:4], False))

    def test_borderline_agent_uses_selector_and_puts_pick_first(self):
        items = self.items(40)
        chosen, used = route("q", items, "agent", lambda q, texts: len(texts), self.cfg)
        self.assertTrue(used)
        self.assertEqual([c["id"] for c in chosen], [9, 0, 1, 2])

    def test_selector_abstains(self):
        self.assertEqual(route("q", self.items(40), "agent", lambda q, t: 0, self.cfg), ([], True))

    def test_below_floor_is_no_evidence(self):
        self.assertEqual(route("q", [dict(id=1, text="x", score=-7)], "agent", None, self.cfg), ([], False))
        self.assertEqual(route("q", [], "human", None, self.cfg), ([], False))

    def test_invalid_selector_output_is_an_error(self):
        with self.assertRaises(ValueError):
            route("q", self.items(5), "agent", lambda q, t: 99, self.cfg)

    def test_unknown_audience(self):
        with self.assertRaises(ValueError):
            route("q", self.items(5), "robot", None, self.cfg)


if __name__ == "__main__":
    unittest.main()

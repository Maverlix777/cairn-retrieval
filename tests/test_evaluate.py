import unittest

from cairn.evaluate import format_report, load_questions, run
from tests.common import QUESTIONS, demo_pipeline


class EvaluateTests(unittest.TestCase):
    def test_demo_benchmark_does_not_regress(self):
        """Floors, not a showcase: the demo corpus is tiny, so top-1 is the cut-off that discriminates."""
        pipe = demo_pipeline()
        r = run(pipe, load_questions(QUESTIONS), top=1)
        self.assertEqual((r["answerable"], r["unanswerable"]), (24, 10))
        hits = r["top_hits"]
        self.assertGreaterEqual(hits["all channels + rerank"], 20)
        self.assertGreaterEqual(hits["all channels + rerank"], hits["all channels, fused"])
        self.assertGreaterEqual(r["agent_correct"], 18)
        self.assertLessEqual(r["agent_false_answers"], 3)
        self.assertIn("all channels + rerank", format_report(r))


if __name__ == "__main__":
    unittest.main()

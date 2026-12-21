import unittest

from cairn.store import Store
from tests.common import demo_pipeline


class StoreTests(unittest.TestCase):
    def test_add_replace_remove(self):
        s = Store()
        self.assertEqual(s.add_document("a.md", "# Alpha\n\nfirst version about gardens"), 1)
        self.assertEqual(s.fts('"garden"', 5), [1])
        s.add_document("a.md", "# Alpha\n\nsecond version about boats")
        self.assertEqual(s.fts('"garden"', 5), [])
        self.assertEqual(s.count(), 1)
        s.remove_document("a.md")
        self.assertEqual(s.count(), 0)
        self.assertEqual(s.fts('"boat"', 5), [])

    def test_changed_chunk_loses_its_vector_until_reembedded(self):
        from cairn.models import HashingEmbedder
        s, emb = Store(), HashingEmbedder()
        s.add_document("a.md", "# A\n\nhello world")
        self.assertEqual(s.embed_all("c", emb), 1)
        self.assertEqual(s.embed_all("c", emb), 0)               # nothing new
        self.assertEqual(len(s.matrix("c")[0]), 1)
        s.add_document("a.md", "# A\n\nhello brand new world")    # new chunk id and hash
        self.assertEqual(len(s.matrix("c")[0]), 0)               # old vector is not served
        self.assertEqual(s.embed_all("c", emb), 1)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = demo_pipeline()

    def test_answerable_question_finds_the_document(self):
        res = self.pipe.search("How many scans can the driver app store offline?")
        self.assertEqual(res["status"], "FOUND")
        self.assertEqual(res["items"][0]["ref"].split("#")[0], "mobile-app-offline-mode.md")
        self.assertLessEqual(len(res["items"]), 4)

    def test_unanswerable_question_abstains(self):
        res = self.pipe.search("Which cloud provider hosts the production cluster?")
        self.assertEqual((res["status"], res["items"]), ("NO_EVIDENCE", []))

    def test_human_audience_gets_more_context(self):
        res = self.pipe.search("delivery window", "human")
        self.assertEqual(res["status"], "FOUND")
        self.assertGreaterEqual(len(res["items"]), 2)
        self.assertFalse(res["selector_used"])

    def test_empty_and_oversized_queries(self):
        self.assertEqual(self.pipe.search("   ")["status"], "NO_EVIDENCE")
        self.assertEqual(self.pipe.search("???")["status"], "NO_EVIDENCE")
        self.assertEqual(self.pipe.search("x " * 300)["status"], "SEARCH_ERROR")

    def test_trace_counts_each_stage(self):
        c = self.pipe.search("What does the Plus plan cost per parcel?")["counts"]
        for key in ("bm25", "catalog", "char", "word", "merged", "reranked", "selected"):
            self.assertIn(key, c)
        self.assertLessEqual(c["selected"], 4)

    def test_output_is_scrubbed(self):
        s = Store()
        s.add_document("n.md", "# Notes\n\nContact ops@example.org or open https://example.org/panel to restart the demo widget.")
        from cairn.pipeline import Pipeline
        out = Pipeline.demo(s).search("how do I restart the demo widget", "human")
        text = out["items"][0]["text"]
        self.assertNotIn("ops@example.org", text)
        self.assertNotIn("https://example.org", text)


if __name__ == "__main__":
    unittest.main()

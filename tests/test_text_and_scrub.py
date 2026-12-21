import unittest

from cairn.scrub import scrub
from cairn.textutil import chunk_text, tokens


class TextTests(unittest.TestCase):
    def test_tokens_drop_stopwords_and_merge_plurals(self):
        self.assertEqual(tokens("How many Scans are stored?"), ["many", "scan", "stor"])
        self.assertEqual(tokens("the photos"), tokens("photo"))

    def test_chunking_respects_limit_and_keeps_text(self):
        text = "\n\n".join(f"paragraph {i} " + "word " * 30 for i in range(10))
        chunks = chunk_text(text, 400)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 800 for c in chunks))
        self.assertEqual(" ".join(" ".join(chunks).split()), " ".join(text.split()))


class ScrubTests(unittest.TestCase):
    def test_secrets_removed_in_both_modes(self):
        fake_key = "sk" + "-" + "a1b2c3d4e5f6g7h8"
        text = f"mail bob@example.org see https://example.org/x key {fake_key} password: hunter2"
        for mode in ("wide", "strict"):
            out = scrub(text, mode)
            for leaked in ("bob@example.org", "https://example.org", fake_key, "hunter2"):
                self.assertNotIn(leaked, out)

    def test_wide_keeps_paths_and_numbers_strict_hides_them(self):
        text = "config lives in /etc/tern/app.conf and the batch id is 1234567"
        self.assertIn("/etc/tern/app.conf", scrub(text, "wide"))
        self.assertIn("1234567", scrub(text, "wide"))
        strict = scrub(text, "strict")
        self.assertNotIn("/etc/tern/app.conf", strict)
        self.assertNotIn("1234567", strict)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            scrub("x", "loud")


if __name__ == "__main__":
    unittest.main()

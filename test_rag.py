import unittest

from data import DOCS, QUERIES
from evaluate import metrics
from rag import HybridRAG, chunk, rrf


class TestRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = HybridRAG(DOCS, "lite")

    def test_chunks_overlap_and_cover_everything(self):
        words = [str(i) for i in range(250)]
        parts = chunk(" ".join(words), 100, 20)
        self.assertEqual(parts[0].split()[-20:], parts[1].split()[:20])
        self.assertEqual(set(words), set(" ".join(parts).split()))

    def test_bad_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk("a b c", 10, 10)

    def test_rrf_prefers_agreement(self):
        self.assertEqual(rrf([[1, 2, 3], [2, 4, 1]])[0], 2)

    def test_error_code_found_by_every_method(self):
        for method in self.rag.METHODS:
            self.assertEqual(self.rag.search("VPN-809", method)[0][0], "vpn", method)

    def test_metrics(self):
        self.assertEqual(metrics(["a", "a", "b"], "b")["mrr@5"], 0.5)
        self.assertEqual(metrics(["a"], "z")["ndcg@5"], 0.0)

    def test_labels_point_to_real_docs(self):
        self.assertTrue(all(doc in DOCS for _, doc, _ in QUERIES))


if __name__ == "__main__":
    unittest.main()

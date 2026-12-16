import unittest
from score import amounts, tokens, edits, audit


class Checks(unittest.TestCase):
    def test_budget(self):
        for t in ["two thousand", "२,०००", "₹2,000", "दोन हजार", "दो हजार"]:
            self.assertEqual(amounts(tokens(t)), [2000])
        self.assertNotEqual(amounts(tokens("500 or 2000")), [2000])
        self.assertEqual(amounts(tokens("unclear")), [])

    def test_edit(self):
        self.assertEqual(edits(["a", "b"], ["a", "c", "d"]), 2)
        self.assertEqual(edits([], ["a"]), 1)

    def test_archive(self):
        audit()

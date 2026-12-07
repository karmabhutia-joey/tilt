import random
import unittest

from tilt.__main__ import DEFAULT_MODEL, load_handwritten, split_clauses
from tilt.data import TEMPLATES, generate, realize
from tilt.model import TiltModel, canonical_tokens, diff_vector, evaluate, swap


class FeatureTests(unittest.TestCase):
    def test_party_names_become_placeholders(self):
        toks = canonical_tokens("Vendor may audit Customer's records.", "Vendor", "Customer")
        self.assertEqual(toks[:3], ["PARTY", "may", "audit"])
        self.assertIn("OTHER", toks)
        self.assertNotIn("vendor", toks)

    def test_symmetric_clause_has_zero_difference(self):
        self.assertEqual(diff_vector("Each party shall bear its own costs.", "A", "B"), {})

    def test_short_party_names_only_match_whole_words(self):
        toks = canonical_tokens("A shall pay all amounts to B.", "A", "B")
        self.assertEqual(toks, ["PARTY", "shall", "pay", "all", "amounts", "to", "OTHER"])

    def test_swap_negates_difference(self):
        d1 = diff_vector("Vendor may terminate at any time.", "Vendor", "Customer")
        d2 = diff_vector("Vendor may terminate at any time.", "Customer", "Vendor")
        self.assertEqual(set(d1), set(d2))
        for k in d1:
            self.assertAlmostEqual(d1[k], -d2[k])

    def test_templates_expand_fully(self):
        rng = random.Random(0)
        for _, _, tpl in TEMPLATES:
            self.assertNotIn("{", realize(tpl, rng, "Seller", "Buyer"))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = TiltModel.load(str(DEFAULT_MODEL))

    def test_antisymmetry_is_exact(self):
        c = "Landlord may enter the premises at any time without notice to Tenant."
        self.assertAlmostEqual(self.model.score(c, "Landlord", "Tenant"),
                               -self.model.score(c, "Tenant", "Landlord"))

    def test_balanced_clause_scores_zero(self):
        self.assertEqual(self.model.score("Either party may terminate on 30 days' notice.", "X Corp", "Y Ltd"), 0.0)

    def test_in_distribution_accuracy(self):
        self.assertGreaterEqual(evaluate(self.model, generate(500, seed=777))["accuracy"], 0.97)

    def test_handwritten_accuracy_floor(self):
        # 30 hand-written clauses in wording the generator never produces; currently 0.833.
        self.assertGreaterEqual(evaluate(self.model, load_handwritten())["accuracy"], 0.75)

    def test_training_is_deterministic_and_learns(self):
        a = TiltModel.train(generate(800, seed=5), epochs=5)
        b = TiltModel.train(generate(800, seed=5), epochs=5)
        self.assertEqual(a.score("Seller may assign without Buyer's consent.", "Seller", "Buyer"),
                         b.score("Seller may assign without Buyer's consent.", "Seller", "Buyer"))
        self.assertGreater(evaluate(a, generate(300, seed=6))["accuracy"], 0.8)

    def test_explain_names_the_party(self):
        grams = [g for g, _ in self.model.explain("Licensee may not assign this Agreement without "
                                                    "Licensor's prior written consent.", "Licensee", "Licensor")]
        self.assertTrue(any("Licensor" in g or "Licensee" in g for g in grams))

    def test_split_clauses(self):
        parts = split_clauses("1. Vendor shall ship the goods. 2. Customer shall pay the price on time.")
        self.assertEqual(parts, ["Vendor shall ship the goods.", "Customer shall pay the price on time."])


if __name__ == "__main__":
    unittest.main()

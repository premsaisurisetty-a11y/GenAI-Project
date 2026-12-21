import unittest
from engine import parse_questions, parse_outcomes, audit, baseline

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.cos = parse_outcomes("CO1: Understand cloud computing models\nCO2: Apply network subnetting")
    def test_parse(self):
        self.assertEqual(len(parse_questions("1. Define cloud computing.\n2. Calculate the subnet mask.")), 2)
    def test_baseline(self):
        self.assertEqual(baseline("Define cloud computing.", self.cos)["baseline_co"], "CO1")
        self.assertEqual(baseline("Define cloud computing.", self.cos)["baseline_btl"], "Remember")
    def test_disagreement(self):
        result = audit({"id": "1", "text": "Define cloud computing."}, self.cos,
                       {"co": "CO2", "btl": "Apply", "evidence": "Test"})
        self.assertEqual(result["Review status"], "Needs review")
    def test_ambiguous(self):
        self.assertIn("Ambiguous or missing Bloom verb", baseline("Explain and design a cloud service.", self.cos)["reasons"])
    def test_outcomes(self):
        self.assertEqual(list(self.cos), ["CO1", "CO2"])

if __name__ == "__main__":
    unittest.main()


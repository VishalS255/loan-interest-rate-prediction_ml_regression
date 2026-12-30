"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402

GOOD = dict(
    loan_amnt=15000, annual_inc=65000, fico=700, dti=18, revol_util=42,
    credit_history_years=14, delinq_2yrs=0, inq_last_6mths=0, term="36",
    emp_length="5", home_ownership="RENT", purpose="debt_consolidation",
    verification_status="Not Verified", application_type="Individual",
    disbursement_method="Cash")


class AppTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def rate(self, **changes):
        r = self.client.post("/api/predict", json={**GOOD, **changes})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json["interest_rate"]

    def test_pages(self):
        self.assertEqual(self.client.get("/health").json, {"status": "ok"})
        self.assertIn("Predict rate", self.client.get("/").text)

    def test_form_matches_api(self):
        r = self.client.post("/", data=GOOD)
        self.assertEqual(r.status_code, 200)
        self.assertIn(f"{self.rate():.2f}%", r.text)

    def test_risk_direction(self):
        self.assertTrue(5 < self.rate() < 31)
        self.assertLess(self.rate(fico=800), self.rate(fico=665))
        self.assertLess(self.rate(term="36"), self.rate(term="60"))

    def test_bad_input(self):
        for bad in (dict(fico=300), dict(annual_inc=0), dict(dti="nan"),
                    dict(loan_amnt="abc"), dict(fico=700.5), dict(purpose="x"),
                    dict(term=None)):
            with self.subTest(bad):
                r = self.client.post("/api/predict", json={**GOOD, **bad})
                self.assertEqual(r.status_code, 400)
                self.assertEqual(list(r.json["errors"]), list(bad))
        self.assertEqual(self.client.post("/api/predict", data="x").status_code, 400)
        r = self.client.post("/", data={**GOOD, "fico": '"><script>'})
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("<script>", r.text)


if __name__ == "__main__":
    unittest.main()

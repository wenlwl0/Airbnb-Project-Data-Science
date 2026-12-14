import unittest

import pandas as pd

import text_analysis


class BaselineFollowupCohortTests(unittest.TestCase):
    def test_labels_baseline_listings_by_september_presence(self):
        baseline = pd.DataFrame(
            {
                "id": ["retained", "disappeared"],
                "host_id": ["host-1", "host-2"],
                "description": ["Still here", "No longer listed"],
            }
        )

        for baseline_name in ("Dec 2025", "Mar 2026", "Jun 2026"):
            with self.subTest(baseline=baseline_name):
                cohort = text_analysis.build_baseline_followup_cohort(
                    baseline,
                    pd.Series(["retained"], dtype="string"),
                    baseline_name=baseline_name,
                )
                self.assertEqual(cohort["id"].tolist(), ["retained", "disappeared"])
                self.assertEqual(cohort["churn"].tolist(), [0, 1])

    def test_rejects_duplicate_baseline_listing_ids(self):
        baseline = pd.DataFrame(
            {
                "id": ["duplicate", "duplicate"],
                "host_id": ["host-1", "host-2"],
                "description": ["One", "Two"],
            }
        )

        with self.assertRaisesRegex(ValueError, "duplicate listing IDs"):
            text_analysis.build_baseline_followup_cohort(
                baseline,
                pd.Series(["duplicate"], dtype="string"),
                baseline_name="March 2026",
            )


if __name__ == "__main__":
    unittest.main()

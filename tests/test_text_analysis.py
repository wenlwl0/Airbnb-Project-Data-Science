import unittest

import pandas as pd

import text_analysis


class JuneSeptemberCohortTests(unittest.TestCase):
    def test_labels_june_listings_by_september_presence(self):
        june = pd.DataFrame(
            {
                "id": ["retained", "disappeared"],
                "host_id": ["host-1", "host-2"],
                "description": ["Still here", "No longer listed"],
            }
        )

        cohort = text_analysis.build_june_september_cohort(
            june,
            pd.Series(["retained"], dtype="string"),
        )

        self.assertEqual(cohort["id"].tolist(), ["retained", "disappeared"])
        self.assertEqual(cohort["churn"].tolist(), [0, 1])

    def test_rejects_duplicate_june_listing_ids(self):
        june = pd.DataFrame(
            {
                "id": ["duplicate", "duplicate"],
                "host_id": ["host-1", "host-2"],
                "description": ["One", "Two"],
            }
        )

        with self.assertRaisesRegex(ValueError, "duplicate listing IDs"):
            text_analysis.build_june_september_cohort(
                june,
                pd.Series(["duplicate"], dtype="string"),
            )


if __name__ == "__main__":
    unittest.main()

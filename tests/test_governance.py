import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from yukti.governance import assess, compute_content_hash, _calculate_token_repetition_ratio


class TestGovernanceEngine(unittest.TestCase):
    def test_missing_source_flag(self):
        flags = assess(text="Water boils at 100 degrees Celsius at sea level.", source="")
        codes = [f["code"] for f in flags]
        self.assertIn("missing_source", codes)

    def test_missing_evidence_quote_flag(self):
        flags = assess(
            text="Water boils at 100 degrees Celsius at sea level.",
            source="https://en.wikipedia.org/wiki/Water",
            evidence="",
        )
        codes = [f["code"] for f in flags]
        self.assertIn("missing_evidence_quote", codes)

    def test_policy_can_require_evidence(self):
        flags = assess(
            text="Water boils at 100 degrees Celsius at sea level.",
            source="https://example.org/water",
            require_evidence=True,
        )
        flag = next(flag for flag in flags if flag["code"] == "missing_evidence_quote")
        self.assertEqual(flag["severity"], "blocker")

    def test_policy_can_block_unapproved_source_types(self):
        flags = assess(
            text="A sourced science claim has enough words to be triaged.",
            source="file://local-notes.txt", evidence="Section 1", allowed_source_schemes=("https", "doi"),
        )
        self.assertIn("source_type_not_allowed", [flag["code"] for flag in flags])

    def test_policy_can_require_https_instead_of_http(self):
        flags = assess(
            text="A sourced science claim has enough words to be triaged.",
            source="http://example.org/source", evidence="Section 1", allowed_source_schemes=("https", "doi"),
        )
        self.assertIn("source_type_not_allowed", [flag["code"] for flag in flags])

    def test_policy_can_block_possible_sensitive_content(self):
        flags = assess(
            text="A sourced science claim has enough words to be triaged.",
            source="https://example.org/source", evidence="Contact jane@example.org for the dataset.",
            block_sensitive_content=True,
        )
        self.assertIn("possible_sensitive_content", [flag["code"] for flag in flags])

    def test_low_source_trust_flag(self):
        flags = assess(
            text="Water boils at 100 degrees Celsius at sea level.",
            source="https://unverified-blog.xyz",
            evidence="Boiling point is 100C",
            trust=0.25,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("low_source_trust", codes)

    def test_degenerate_repetition_flag(self):
        # Reproducing the RM CS10 failure case where repetitive noise must be blocked
        noise_text = "apple apple apple 1 1 1 asdf apple apple apple 1 1 1"
        flags = assess(
            text=noise_text,
            source="https://example.org",
            evidence="noise data",
            trust=0.9,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("degenerate_repetition", codes)

    def test_ungrounded_speculation_flag(self):
        speculative_text = "It is rumored that the discovery will change physics completely."
        flags = assess(
            text=speculative_text,
            source="https://tech-rumors.org",
            evidence="",  # no evidence quote
            trust=0.8,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("ungrounded_speculation", codes)

    def test_exact_duplicate_detection(self):
        existing = [
            {
                "id": 1,
                "text": "The speed of light in vacuum is exactly 299,792,458 meters per second.",
                "source": "https://nist.gov/constants",
                "content_hash": compute_content_hash(
                    "The speed of light in vacuum is exactly 299,792,458 meters per second.",
                    "https://nist.gov/constants",
                ),
            }
        ]
        flags = assess(
            text="The speed of light in vacuum is exactly 299,792,458 meters per second.",
            source="https://nist.gov/constants",
            evidence="exact match",
            trust=0.95,
            existing=existing,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("exact_duplicate_of:1", codes)

    def test_near_duplicate_detection(self):
        existing = [
            {
                "id": 5,
                "text": "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight.",
                "source": "https://biology.org/photosynthesis",
            }
        ]
        # High overlap wording
        candidate = "Photosynthesis converts carbon dioxide and water into glucose and oxygen with sunlight energy."
        flags = assess(
            text=candidate,
            source="https://nature.org/cells",
            evidence="Plants convert sunlight into glucose",
            trust=0.9,
            existing=existing,
        )
        codes = [f["code"] for f in flags]
        self.assertTrue(any(c.startswith("possible_duplicate_of:5") for c in codes))

    def test_contradiction_detection_negation(self):
        existing = [
            {
                "id": 10,
                "text": "The gravitational constant G is invariant across time and space.",
                "source": "https://physics.org/gr",
            }
        ]
        candidate = "The gravitational constant G is not invariant across time and space."
        flags = assess(
            text=candidate,
            source="https://alt-physics.org/paper",
            evidence="G fluctuates over time",
            trust=0.8,
            existing=existing,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("possible_contradiction_of:10", codes)

    def test_contradiction_detection_antonyms(self):
        existing = [
            {
                "id": 12,
                "text": "Non-adiabatic mirror acceleration causes vacuum mode temperature to increase.",
                "source": "https://journals.aps.org/prl",
            }
        ]
        candidate = "Non-adiabatic mirror acceleration causes vacuum mode temperature to decrease."
        flags = assess(
            text=candidate,
            source="https://journals.aps.org/prd",
            evidence="mode temperature decreases",
            trust=0.85,
            existing=existing,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("possible_contradiction_of:12", codes)

    def test_source_history_rejected_flags_blocker(self):
        existing = [
            {
                "id": 15,
                "text": "Earlier bogus claim from this site.",
                "source": "https://unreliable-source.org/post1",
                "status": "rejected",
            }
        ]
        flags = assess(
            text="A completely new claim from the same rejected source.",
            source="https://unreliable-source.org/post1",
            evidence="New claim quote",
            trust=0.95,
            existing=existing,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("source_history_rejected", codes)

    def test_numerical_contradiction_detection(self):
        existing = [
            {
                "id": 20,
                "text": "The boiling point of water at 1 atm is 100 degrees Celsius.",
                "source": "https://chem.org/water",
            }
        ]
        flags = assess(
            text="The boiling point of water at 1 atm is 120 degrees Celsius.",
            source="https://alt-chem.org/water",
            evidence="Measured 120 C",
            trust=0.8,
            existing=existing,
        )
        codes = [f["code"] for f in flags]
        self.assertIn("possible_contradiction_of:20", codes)

    def test_importance_analysis_flags_low_learning_benefit(self):
        from yukti.governance import compute_importance
        existing = [{"id": 1, "text": "Water boils at 100 degrees.", "source": "https://chem.org"}]
        imp = compute_importance("Water boils at 100.", trust=0.0, existing=existing)
        self.assertLess(imp, 0.25)
        flags = assess(
            text="Water boils at 100.",
            source="https://chem.org",
            evidence="Water boils at 100",
            trust=0.0,
            existing=existing,
        )
        self.assertIn("low_learning_benefit", [f["code"] for f in flags])


if __name__ == "__main__":
    unittest.main()

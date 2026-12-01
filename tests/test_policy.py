import sys
import json
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest

from yukti.policy import PolicyError, load_policies


class TestPolicyCatalog(unittest.TestCase):
    def test_loads_default_policy(self):
        policies = load_policies(Path(__file__).resolve().parent.parent / "config" / "policies.json")
        self.assertEqual(policies["research-default-v1"].minimum_trust, 0.5)
        self.assertTrue(policies["research-default-v1"].require_evidence)
        self.assertTrue(policies["research-default-v1"].allow_training)
        self.assertEqual(policies["research-default-v1"].allowed_source_schemes, ())
        self.assertTrue(policies["research-default-v2"].block_sensitive_content)

    def test_rejects_string_boolean_instead_of_silently_enabling_it(self):
        policy = {
            "policies": [{
                "id": "unsafe-v1", "description": "test", "minimum_trust": 0.5,
                "require_source": True, "require_evidence": "false", "allow_training": True,
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policies.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policies(path)

    def test_rejects_non_catalog_json_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policies.json"
            path.write_text(json.dumps(["not a catalog"]), encoding="utf-8")
            with self.assertRaisesRegex(PolicyError, "policies.*list"):
                load_policies(path)

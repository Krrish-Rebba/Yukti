import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import os
import tempfile
import unittest
from yukti.datasets import load_curated_knowledge_into_store
from yukti.registry import ModelRegistry
from yukti.store import Store
from yukti.trainer import check_resource_envelope, run_adaptation


class TestTrainerWorkflow(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.reg_path = Path(self.tmp_dir.name) / "registry.json"
        self.db_path = Path(self.tmp_dir.name) / "test.sqlite3"
        self.registry = ModelRegistry(self.reg_path)
        self.store = Store(self.db_path)

    def tearDown(self):
        self.store.close()
        self.tmp_dir.cleanup()

    def test_check_resource_envelope(self):
        env = check_resource_envelope()
        self.assertIn("disk_free_gb", env)
        self.assertIn("storage_budget_gb", env)
        self.assertIn("torch_installed", env)
        self.assertIn("nvidia_driver_detected", env)
        self.assertIn(env["execution_backend"], {"cpu", "cuda"})
        self.assertTrue(env["storage_within_budget"])

    def test_adaptation_fails_without_approved_data(self):
        # Store is empty; adaptation must reject execution
        with self.assertRaises(ValueError):
            run_adaptation(
                store=self.store,
                registry=self.registry,
                version_id="v_empty",
                dry_run=True,
            )

    def test_dry_run_estimation(self):
        # Seed and approve data
        load_curated_knowledge_into_store(self.store, auto_review=True)
        
        result = run_adaptation(
            store=self.store,
            registry=self.registry,
            version_id="v_dry",
            dry_run=True,
        )
        self.assertEqual(result["status"], "dry_run_complete")
        self.assertIn(result["execution_backend"], {"cpu", "cuda"})
        self.assertGreater(result["approved_records_count"], 0)
        self.assertTrue(any(word in result["dry_run_verdict"] for word in ("CUDA", "PyTorch", "runtime")))

    def test_adaptation_requires_cuda_runtime(self):
        # Seed and approve data
        load_curated_knowledge_into_store(self.store, auto_review=True)
        
        from unittest.mock import patch
        with patch("yukti.trainer.check_resource_envelope") as mock_env:
            mock_env.return_value = {
                "cuda_available": False,
                "execution_backend": "cpu",
                "torch_installed": False,
                "nvidia_driver_detected": False,
                "device_name": "CPU",
                "gpu_vram_total_mb": 0.0,
                "gpu_vram_free_mb": 0.0,
                "disk_free_gb": 50.0,
                "storage_budget_gb": 20.0,
                "storage_within_budget": True,
            }
            with self.assertRaisesRegex(RuntimeError, "CUDA-enabled PyTorch is required"):
                run_adaptation(
                    store=self.store,
                    registry=self.registry,
                    version_id="v_test_1",
                    output_dir=str(Path(self.tmp_dir.name) / "checkpoints"),
                    dry_run=False,
                    actor="test_runner",
                )
        self.assertEqual(self.registry.list_versions(), [])
        self.assertFalse(any(d["action"] in ("model_smoke_trained", "model_adapted") for d in self.store.decisions()))

    def test_generate_response_requires_cuda_runtime(self):
        from unittest.mock import patch
        from yukti.trainer import generate_response
        with patch("yukti.trainer.check_resource_envelope") as mock_env:
            mock_env.return_value = {"cuda_available": False}
            with self.assertRaisesRegex(RuntimeError, "CUDA-enabled PyTorch is required"):
                generate_response("Hello", self.registry)


if __name__ == "__main__":
    unittest.main()

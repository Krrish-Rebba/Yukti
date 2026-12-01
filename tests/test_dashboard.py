import json
import os
import sys
import tempfile
import unittest
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from yukti.dashboard import create_handler
from yukti.datasets import load_curated_knowledge_into_store
from yukti.registry import ModelRegistry
from yukti.store import Store


class TestDashboard(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "test.sqlite3")
        self.reg_path = str(Path(self.tmp_dir.name) / "registry.json")
        self.pol_path = str(Path(__file__).resolve().parent.parent / "config" / "policies.json")

        self.store = Store(self.db_path)
        self.registry = ModelRegistry(self.reg_path)
        load_curated_knowledge_into_store(self.store, auto_review=True)

        handler_cls = create_handler(self.db_path, self.reg_path, self.pol_path)
        self.server = HTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.server.server_port
        self.server_thread = Thread(target=self.server.serve_forever)
        self.server_thread.daemon = True
        self.server_thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.store.close()
        self.tmp_dir.cleanup()

    def test_dashboard_html_served(self):
        url = f"http://127.0.0.1:{self.port}/"
        with urlopen(url) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Yukti", html)
            self.assertIn("Epistemic Memory", html)

    def test_dashboard_api_data_endpoint(self):
        url = f"http://127.0.0.1:{self.port}/api/data"
        with urlopen(url) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertIn("stats", data)
            self.assertIn("hardware", data)
            self.assertIn("items", data)
            self.assertIn("decisions", data)
            self.assertIn("models", data)
            self.assertIn("policies", data)
            self.assertGreaterEqual(len(data["items"]), 6)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from scripts.backend import app
from scripts.data_cleaning import clean_data
from scripts.pipeline import preprocess_frame


class PipelineTests(unittest.TestCase):
    def test_no_cross_origin_grant(self):
        response = TestClient(app).options("/clean", headers={
            "Origin": "https://example.org", "Access-Control-Request-Method": "POST"
        })
        self.assertNotIn("access-control-allow-origin", response.headers)
        self.assertNotIn("access-control-allow-credentials", response.headers)

    def test_csv_round_trip(self):
        client = TestClient(app)
        data = b"Order ID,Amount\n001,1\n002,1\n002,1\n003,\n"
        response = client.post("/ingest", files={"file": ("orders.csv", data)})
        rows = response.json()["records"]
        self.assertIsNone(rows[-1]["Amount"])
        result = client.post("/clean", json={"records": rows}).json()
        self.assertEqual([r["order_id"] for r in result["records"]], ["001", "002", "003"])
        self.assertEqual(result["metadata"]["audit"][1]["filled"], 1)

    def test_colliding_names(self):
        with self.assertRaises(ValueError):
            clean_data(pd.DataFrame({"Unit Price": [1], "unit_price": [2]}))

    def test_missing_values(self):
        frame, meta = clean_data(pd.DataFrame({"ID": ["001", None], "name": ["a", " NULL "],
                                              "empty": [None, None]}))
        self.assertEqual((meta["nulls_before"], meta["nulls_after"]), (4, 3))
        self.assertEqual(frame.name.tolist(), ["a", "a"])

    def test_protected_columns(self):
        raw = pd.DataFrame({"label": list("aaaaab"), "value": [1, 2, 3, 4, 5, 100],
                            "flag": [0, 0, 0, 0, 0, 1]})
        result, counts = preprocess_frame(raw, ["label", "value"])
        pd.testing.assert_frame_equal(raw, result[raw.columns])
        self.assertEqual(counts, {})

    def test_width_limit(self):
        with self.assertRaises(ValueError):
            preprocess_frame(pd.DataFrame({"comment": list(map(str, range(2100)))}))

    @patch.dict("os.environ", {"GROQ_API_KEY": "", "OPENAI_API_KEY": ""})
    def test_dashboard(self):
        ui = AppTest.from_file("app/app.py", default_timeout=15).run()
        for index in range(3):
            ui.button[index].click().run()
            self.assertFalse(ui.exception)
        self.assertEqual(ui.session_state["features"][1], {"order_value": 1})
        self.assertIn("Fallback", ui.session_state["report"][0])
        ui.multiselect[0].set_value([]).run()
        self.assertNotIn("features", ui.session_state)
        ui.radio[0].set_value("Upload CSV").run()
        self.assertNotIn("clean", ui.session_state)
        self.assertNotIn("report", ui.session_state)

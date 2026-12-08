import importlib.util
import json
import sys
import unittest
from pathlib import Path
APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))

@unittest.skipUnless(importlib.util.find_spec('flask'), 'Flask not installed')
class ApiTests(unittest.TestCase):
    def setUp(self):
        from main import app
        self.client = app.test_client()
        self.payload = json.loads((APP / 'query_example.txt').read_text(encoding='utf-8'))

    def test_routes(self):
        for path in ('/', '/health', '/api/categorical-options'):
            self.assertEqual(self.client.get(path).status_code, 200)

    def test_prediction(self):
        response = self.client.post('/api/predict', json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn('predictions', response.get_json())

    def test_invalid_payloads(self):
        for payload in ([], {}, {'numeric': [], 'categorical': {}}):
            self.assertEqual(self.client.post('/api/predict', json=payload).status_code, 400)
        self.payload['numeric']['year'] = 'bad'
        self.assertEqual(self.client.post('/api/predict', json=self.payload).status_code, 400)

    def test_numeric_ranges(self):
        for field, value in (("count_graduate", 0), ("count_graduate", 1.5), ("percent_combine_work_and_study", 101), ("average_age", -1), ("year", 2024.5)):
            with self.subTest(field=field, value=value):
                payload = json.loads((APP / 'query_example.txt').read_text(encoding='utf-8'))
                payload['numeric'][field] = value
                self.assertEqual(self.client.post('/api/predict', json=payload).status_code, 400)

    def test_categorical_type(self):
        self.payload['categorical']['okato'] = None
        self.assertEqual(self.client.post('/api/predict', json=self.payload).status_code, 400)

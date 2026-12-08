import json
import math
import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))
from inference import predict_all, get_categorical_options

class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads((APP / 'query_example.txt').read_text(encoding='utf-8'))

    def test_prediction(self):
        result = predict_all(**self.payload)
        self.assertEqual(set(result['predictions']), {'salary', 'employment'})
        self.assertTrue(all(math.isfinite(v) for v in result['predictions'].values()))
        self.assertAlmostEqual(result['predictions']['salary'], result['salary_base'] * (1 + result['inflation_rate']))

    def test_invalid_category(self):
        self.payload['categorical']['okato'] = '__invalid__'
        with self.assertRaises(ValueError):
            predict_all(**self.payload)

    def test_options(self):
        for key, value in self.payload['categorical'].items():
            self.assertIn(value, get_categorical_options()[key]['values'])

import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from inference import predict_all

with open(APP / "query_example.txt", encoding="utf-8") as f:
    data = json.load(f)

result = predict_all(data["numeric"], data["categorical"])
print(f"inflation_rate: {result['inflation_rate']:.4%}")
print(f"salary_base: {result['salary_base']:.2f}")
for name, value in result["predictions"].items():
    print(f"{name}: {value:.2f}")

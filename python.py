import requests
import random

random.seed(42)
URL = "http://127.0.0.1:8000/predict"

for i in range(100):
    customer = {
        "age": random.randint(18, 70),
        "tenure_months": random.randint(1, 60),
        "monthly_charges": round(random.uniform(20, 150), 2),
        "total_charges": round(random.uniform(100, 8000), 2),
        "num_support_calls": random.randint(0, 10)
    }

    response = requests.post(URL, json=customer)

    print(i + 1, response.status_code, response.json())
import os
import requests
from dotenv import load_dotenv

load_dotenv()

webhook_url = os.getenv("SLACK_WEBHOOK_URL")

response = requests.post(
    webhook_url,
    json={"text": "MLOps monitoring Slack integration test successful!"},
    timeout=10
)

response.raise_for_status()

print("Slack notification sent successfully!")
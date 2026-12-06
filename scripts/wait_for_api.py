import sys
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

health_url = f"{config.API_BASE_URL}/health"

for _ in range(40):
    try:
        response = requests.get(health_url, timeout=1.5)
        if response.ok:
            data = response.json()
            if data.get("service") == "NeuroRoute":
                models = data.get("models") or {}
                print(
                    f"Backend is ready (provider_configured={data.get('provider_configured')}, "
                    f"small={models.get('small')}, advanced={models.get('advanced')})."
                )
                sys.exit(0)
    except requests.RequestException:
        pass
    time.sleep(1)

print("Backend health check timed out.")
sys.exit(1)

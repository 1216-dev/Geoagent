import requests
import json
req = {"question": "What is near the bed?", "scene_id": "test_9ebd9c", "api_key": ""}
res = requests.post("http://localhost:8000/query", json=req)
print(json.dumps(res.json(), indent=2))

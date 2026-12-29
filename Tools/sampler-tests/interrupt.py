"""Run after make-app.sh. Only the disposable server on the test port receives interrupts."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model-catalog"))
from test_detection import server

PORT = 18348


def post(route, body):
    request = Request(f"http://127.0.0.1:{PORT}/api/{route}", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def submit(count):
    # No checkpoint or sampler progress callback. Stop must work between nodes.
    graph = {"1": dict(class_type="EmptyImage", inputs=dict(width=512, height=512, batch_size=1, color=count))}
    for i in range(2, count + 2):
        graph[str(i)] = dict(class_type="ImageScale", inputs=dict(
            image=[str(i - 1), 0], width=768 + i, height=768 + i, crop="disabled", upscale_method="bicubic"))
    graph[str(count + 2)] = dict(class_type="SaveImage", inputs=dict(
        images=[str(count + 1), 0], filename_prefix=f"Test{count}"))
    return post("prompt", dict(prompt=graph))["prompt_id"]


def wait(read):
    for _ in range(500):
        value = read()
        if value:
            return value
        time.sleep(0.01)
    raise TimeoutError("Queue failed to advance")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for sub in ["app", "models", "input", "output", "data", "temp/previews"]:
            (tmp / sub).mkdir(parents=True)
        os.environ["COMFYSWIFT_APP_DATA"] = str(tmp / "app")
        with server(tmp, port=PORT) as get:
            first = submit(18)
            wait(lambda: get("queue")["queue_running"])
            second = submit(1)
            post("interrupt", dict(prompt_id=first))
            stopped = wait(lambda: get("history/" + first).get(first))["status"]
            assert any(m[0] == "execution_interrupted" for m in stopped["messages"]), stopped
            completed = wait(lambda: get("history/" + second).get(second))["status"]
            assert completed["completed"] and completed["status_str"] == "success", completed
            print("PASS cancelled first job and completed the next")

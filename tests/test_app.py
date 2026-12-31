import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app import app  # noqa: E402
from backend.features import CLASSES  # noqa: E402

client = TestClient(app)
PHONE = {"brand": "Samsung", "ram": 8, "storage": 256, "chip": 4, "battery": 5000, "screen": 6.7}


def ask(**changes):
    reply = client.post("/api/predict", json=PHONE | changes)
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_pages():
    assert client.get("/").status_code == 200
    r = client.get("/api/report").json()
    assert r["facts"]["accuracy"] > r["facts"]["base"] + 15 and r["limits"] == sorted(r["limits"])


def test_direction():
    assert ask(brand="Tecno", ram=4, storage=64, chip=12)["group"] == "budget"
    assert ask(ram=16, storage=1024, chip=3)["group"] == "flagship"
    level = lambda a: sum(i * s for i, s in enumerate(a["share"]))  # noqa: E731
    assert level(ask(brand="Tecno")) < level(ask()) < level(ask(ram=12, storage=512, chip=3))


def test_answer_shape():
    a = ask()
    assert a["group"] in CLASSES and abs(sum(a["share"]) - 1) < 0.01
    assert len(a["similar"]) == 3 and len({s["name"] for s in a["similar"]}) == 3


def test_bad_input():
    assert client.post("/api/predict", json=PHONE | {"brand": "Banana"}).status_code == 404
    for wrong in ({"ram": 0}, {"storage": 5}, {"battery": 90_000}, {"screen": "big"}):
        assert client.post("/api/predict", json=PHONE | wrong).status_code == 422

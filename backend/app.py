"""Phone price class: API and page.   uvicorn backend.app:app"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .features import CLASSES, matrix

ROOT = Path(__file__).resolve().parent.parent
NEIGHBOURS = 9
# "async def" everywhere: requests run one after another, so a model is never loaded twice at the same time
app = FastAPI(title="Phone price class")


class Phone(BaseModel):
    brand: str = Field(max_length=30)
    ram: int = Field(ge=2, le=24)
    storage: int = Field(ge=32, le=2048)
    chip: int = Field(ge=2, le=28)
    battery: int = Field(ge=2500, le=12_000)
    screen: float = Field(ge=4.5, le=11)


@lru_cache(maxsize=1)
def report_data():
    return json.loads((ROOT / "model" / "report.json").read_text())


@lru_cache(maxsize=1)
def model():
    """KNN has nothing to train: it keeps the real phones and looks for the closest ones."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data = json.loads((ROOT / "model" / "phones.json").read_text())
    name, brand, ram, storage, chip, battery, screen, price, group = zip(*data["phones"])
    x = matrix(ram, storage, chip, battery, screen, [data["brands"][b] for b in brand])
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(NEIGHBOURS, weights="distance")).fit(x, group)
    return knn, data["brands"], list(zip(name, ram, storage, price))


@app.get("/api/report")
async def report():
    return report_data()


@app.post("/api/predict")
async def predict(phone: Phone):
    knn, brands, known = model()
    if phone.brand not in brands:
        raise HTTPException(404, "unknown_brand")
    x = matrix([phone.ram], [phone.storage], [phone.chip], [phone.battery], [phone.screen], [brands[phone.brand]])
    share = knn.predict_proba(x)[0]
    _, near = knn[-1].kneighbors(knn[0].transform(x))
    similar = [{"name": known[i][0], "ram": known[i][1], "storage": known[i][2], "price": known[i][3]} for i in near[0]]
    seen, unique = set(), []
    for s in similar:  # one phone can be there twice, with different memory
        if s["name"] not in seen:
            seen.add(s["name"])
            unique.append(s)
    return {"group": CLASSES[int(np.argmax(share))], "share": [round(float(s), 3) for s in share], "similar": unique[:3]}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))

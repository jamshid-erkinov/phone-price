"""Train the phone price class model on shop prices from Bangladesh.

    python train/train.py          # download (2 MB), clean, test, write model/

Data: Bangladesh laptop, phone and tablet prices, KotoPorbe, snapshot of 2 December 2026, Hugging Face, CC BY 4.0.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.features import CLASSES, matrix  # noqa: E402

URL = "https://huggingface.co/datasets/kotoporbe/bangladesh-laptop-phone-tablet-prices/resolve/756e47720362d18dc264cd8d77275bd5f526c862/"
NEIGHBOURS = 9


def read(name):
    path = ROOT / "data" / "raw" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + "releases/2026-12/" + name.replace("phones_", ""), path)
    return pd.read_csv(path)


def gigabytes(text):
    found = text.astype("str").str.upper().str.replace(" ", "").str.extract(r"(\d+)(TB|GB)")
    return found[0].astype(float) * found[1].map({"TB": 1024.0, "GB": 1.0}).astype(float)


def chip_size(names):
    """The size in nm is written for most chips. For the rest it is taken from another phone with the same chip."""
    size = names.str.extract(r"(\d+)\s*nm")[0].astype(float)
    family = names.str.lower().str.extract(r"(snapdragon [\w+]+(?: gen \d| elite(?: gen \d)?)?|helio \w+|dimensity \w+|tensor g?\d*|exynos \d+|kirin \w+|a\d\d(?: bionic| pro)?|t\d{3,4})")[0]
    return size.fillna(family.map(size.groupby(family).median()))


def load():
    phones, offers = read("phones_models.csv"), read("phones_offers.csv")
    phones = phones[phones.category == "phone"]
    offers = offers.assign(ram=gigabytes(offers.variant_ram), storage=gigabytes(offers.variant_storage))
    # one row = one phone with one memory size; the price is the middle of all shops
    d = offers.dropna(subset=["ram", "storage"]).groupby(["slug", "ram", "storage"]).price_bdt.agg(price="median", shops="size").reset_index()
    d = d.merge(phones[["slug", "brand", "model", "processor", "display_inch", "battery_mah"]], on="slug")
    d["chip"] = chip_size(d.processor.astype("str"))
    d = d.rename(columns={"display_inch": "screen", "battery_mah": "battery"}).dropna(subset=["chip", "screen", "battery"])
    d["group"] = pd.qcut(d.price, 4, labels=False)  # four price classes of equal size
    return d.reset_index(drop=True)


def brand_levels(d):
    """How expensive a brand is on average (log price). Brands with few phones are pulled to the middle."""
    price = np.log(d.price)
    g = price.groupby(d.brand)
    return (g.sum() + 5 * price.mean()) / (g.size() + 5), price.mean()


def fit(train, columns=slice(None)):
    levels, middle = brand_levels(train)
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(NEIGHBOURS, weights="distance"))
    return model.fit(inputs(train, levels, middle)[:, columns], train.group), levels, middle


def inputs(d, levels, middle):
    return matrix(d.ram, d.storage, d.chip, d.battery, d.screen, d.brand.map(levels).fillna(middle))


def cross_check(d, columns=slice(None)):
    """Five parts by phone model: all memory sizes of one phone are always on the same side."""
    guess = np.zeros(len(d), int)
    for train, test in GroupKFold(5, shuffle=True, random_state=0).split(d, groups=d.slug):
        model, levels, middle = fit(d.iloc[train], columns)
        guess[test] = model.predict(inputs(d.iloc[test], levels, middle)[:, columns])
    return guess


def main():
    d = load()
    guess, memory = cross_check(d), cross_check(d, [0, 1])
    right = lambda g: float((g == d.group).mean() * 100)  # noqa: E731
    facts = {"accuracy": right(guess), "base": right(memory), "chance": float(d.group.value_counts(normalize=True).max() * 100),
             "near": float((abs(guess - d.group) <= 1).mean() * 100), "phones": d.slug.nunique(), "rows": len(d), "offers": int(d.shops.sum())}
    facts |= {f"right_{name}": float((guess[d.group == i] == i).mean() * 100) for i, name in enumerate(CLASSES)}
    print(json.dumps(facts, indent=1))
    levels, middle = brand_levels(d)
    (ROOT / "model").mkdir(exist_ok=True)
    # a KNN model is its data: the app keeps the real phones themselves
    (ROOT / "model" / "phones.json").write_text(json.dumps({
        "brands": levels.round(4).to_dict(),
        "phones": d[["model", "brand", "ram", "storage", "chip", "battery", "screen", "price", "group"]].values.tolist()}, separators=(",", ":")))
    (ROOT / "model" / "report.json").write_text(json.dumps(
        {"facts": facts, "limits": d.price.quantile([0.25, 0.5, 0.75]).round(-2).astype(int).tolist(), "brands": sorted(levels.index)}, indent=1))


if __name__ == "__main__":
    main()

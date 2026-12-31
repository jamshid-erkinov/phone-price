# Cheap phone or flagship?

A phone's data sheet in; its price class and the most similar real phones out.

| Tested on 506 phones, five-fold, whole models held out | Right class of four |
|---|---|
| By luck | 25% |
| KNN with RAM and storage only | 47.0% |
| KNN with everything | **74.3%** (98.9% right or one class away) |

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To train again, run the tests or open the notebook:

```bash
pip install -r requirements-train.txt
python train/train.py            # downloads the data into data/raw
pytest
```

Training downloads 2 MB and takes a few seconds.

## Data

Bangladesh laptop, phone and tablet prices, KotoPorbe, snapshot of 2 December 2026, CC BY 4.0:
https://huggingface.co/datasets/kotoporbe/bangladesh-laptop-phone-tablet-prices. 3,761 shop offers of 506 phones.

The well-known "mobile price classification" table from Kaggle is not used: it has no source and no real prices.

## Limits

No release year and no camera quality in the data. The class limits are in Bangladeshi taka.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/phone-price

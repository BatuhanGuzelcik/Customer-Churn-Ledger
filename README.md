# Customer Churn Ledger

A small web report that estimates whether a SaaS customer will leave. A random forest trained on 3,500 subscription records scores one customer at a time. The same page shows how churn varies across the dataset and how the model performed on data it never saw during training.

The interface is in Turkish. The product title there is **Müşteri Kaybı Defteri**.

## What it does

The form takes eight fields: age, tenure in months, monthly fee, weekly logins, support tickets, contract type, payment method, and whether a bill is overdue.

The model returns a leave probability and a band:

| Probability | Band | Suggested action |
|---|---|---|
| Under 30% | Low | Keep the current relationship |
| 30% and above | Medium | Send a satisfaction check and watch support tickets |
| 70% and above | High | Assign a representative and offer a renewal discount |

## Model

Training data lives in `saas_musteri_verisi.xlsx`. About **17%** of customers churn. The split is 80/20 and stratified, with `random_state=42`: **2,800** rows for training and **700** for test.

The scorecard treats a probability of **30% or more** as “will leave.” That cutoff is the same line the page uses for medium risk. On the test set, of **118** customers who left, the forest catches **56** and misses **62**. It also flags **77** customers who stayed. Precision on the “will leave” label is **42%**.

| | Random forest | Logistic regression |
|---|---|---|
| Accuracy at the 30% cutoff | 80.1% | 80.3% |
| Precision, leave class | 42.1% | |
| Recall, leave class | 47.5% | |

Accuracy stays near 80% because most customers stay. A model that always says “stays” would land close to the same accuracy. The number that matters here is how many of the 118 leavers are caught.

`train.py` trains both models, keeps the forest, and writes it to `kaydedilen_modeller/`. The forest uses 150 trees and `max_depth=10`. scikit-learn is pinned in `requirements.txt` because the saved pickle must load with the same version.

## Run it

Python 3.9 or newer. `.python-version` in this repo is 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python app.py
```

On Windows, activate with `.venv\Scripts\activate`.

Open `http://127.0.0.1:5050`. When you start the app with `python app.py`, the username is **deneme**. There is no password. The login form only checks that name.

Skip `python train.py` if `kaydedilen_modeller/` is already present. Running it again rereads the workbook and replaces the saved model and metrics.

## Environment variables

| Variable | Role |
|---|---|
| `SITE_KULLANICI` | Username accepted at login. Defaults to `deneme` when `app.py` is run directly. |
| `SECRET_KEY` | Signs the session cookie. The development server generates a random key when this is unset. |

Set both when serving with Gunicorn. An unset username leaves the login page closed.

```bash
SITE_KULLANICI=deneme SECRET_KEY=replace-this gunicorn -b 127.0.0.1:5050 app:app
```

## Layout

| Path | Role |
|---|---|
| `train.py` | Cleans the data, trains the models, writes metrics |
| `app.py` | Serves the saved model |
| `saas_musteri_verisi.xlsx` | Training data |
| `kaydedilen_modeller/` | Model, scaler, encoders, and `metrikler.json` |
| `templates/`, `static/` | Report page |

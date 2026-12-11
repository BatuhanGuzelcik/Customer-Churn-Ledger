# Müşteri Kaybı Defteri — train.py ile eğitilen modeli web arayüzünde sunan Flask uygulaması
# Çalıştırmadan önce modeller yoksa: python train.py

# Giriş kullanıcı adı ortam değişkeninden okunur: SITE_KULLANICI

import hashlib
import hmac
import json
import os
import pickle
import time
from datetime import timedelta

import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session, url_for

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "kaydedilen_modeller")


def yukle(dosya):
    with open(os.path.join(MODEL_DIR, dosya), "rb") as f:
        return pickle.load(f)


model = yukle("rf_churn_model.pkl")
scaler = yukle("scaler.pkl")
encoders = yukle("encoders.pkl")
ozellikler = yukle("ozellikler.pkl")
with open(os.path.join(MODEL_DIR, "metrikler.json"), encoding="utf-8") as f:
    metrikler = json.load(f)

ETIKETLER = {
    "Yas": "Yaş",
    "Abonelik_Suresi_Ay": "Abonelik süresi",
    "Aylik_Ucret": "Aylık ücret",
    "Haftalik_Giris_Sayisi": "Haftalık giriş",
    "Destek_Talebi_Sayisi": "Destek talebi",
    "Sozlesme_Turu": "Sözleşme türü",
    "Odeme_Yontemi": "Ödeme yöntemi",
    "Gecikmis_Fatura_Var_Mi": "Gecikmiş fatura",
}

app = Flask(__name__)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


def giris_bilgileri():
    return os.environ.get("SITE_KULLANICI", "")


# Birden fazla sunucu işçisi aynı anahtarı kullanmalı; kullanıcı adı değişince tüm oturumlar kapanır.
app.secret_key = os.environ.get("SECRET_KEY") or hashlib.sha256(
    ("musteri-kaybi-defteri:" + giris_bilgileri()).encode()
).hexdigest()


def esit(a, b):
    return hmac.compare_digest(a.encode(), b.encode())


@app.before_request
def giris_kontrolu():
    if request.endpoint in ("giris", "static") or session.get("giris"):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"hata": "Oturum süresi doldu, sayfayı yenileyin."}), 401
    return redirect(url_for("giris"))


@app.route("/giris", methods=["GET", "POST"])
def giris():
    kullanici = giris_bilgileri()
    hata = None
    if not kullanici:
        hata = "Site kullanıcı adı henüz ayarlanmamış."
    elif request.method == "POST":
        if esit(request.form.get("kullanici", ""), kullanici):
            session.clear()
            session.permanent = True
            session["giris"] = True
            return redirect(url_for("anasayfa"))
        time.sleep(1)
        hata = "Kullanıcı adı hatalı."
    return render_template("giris.html", hata=hata), 401 if hata else 200


@app.route("/cikis")
def cikis():
    session.clear()
    return redirect(url_for("giris"))


def risk_hesapla(veri):
    satir = [
        float(veri["yas"]),
        float(veri["sure"]),
        float(veri["ucret"]),
        float(veri["giris"]),
        float(veri["destek"]),
        encoders["Sozlesme_Turu"].transform([veri["sozlesme"]])[0],
        encoders["Odeme_Yontemi"].transform([veri["odeme"]])[0],
        encoders["Gecikmis_Fatura_Var_Mi"].transform([veri["gecikme"]])[0],
    ]
    yeni_df = pd.DataFrame([satir], columns=ozellikler)
    return float(model.predict_proba(scaler.transform(yeni_df))[0][1])


ORTA_ESIK = 0.30
YUKSEK_ESIK = 0.70


def karar(risk):
    if risk >= YUKSEK_ESIK:
        return {
            "seviye": "yuksek",
            "baslik": "Yüksek risk",
            "oneri": "Müşteriye bugün bir temsilci atanmalı ve %20 indirimli yenileme teklifi sunulmalı.",
        }
    if risk >= ORTA_ESIK:
        return {
            "seviye": "orta",
            "baslik": "Orta risk",
            "oneri": "Düzenli memnuniyet anketi gönderilmeli; destek talepleri yakından izlenmeli.",
        }
    return {
        "seviye": "dusuk",
        "baslik": "Düşük risk",
        "oneri": "Sadık müşteri profili. Mevcut ilişki sürdürülmeli, ek aksiyon gerekmiyor.",
    }


@app.route("/")
def anasayfa():
    return render_template("index.html", m=metrikler, etiketler=ETIKETLER)


@app.route("/api/tahmin", methods=["POST"])
def tahmin():
    try:
        risk = risk_hesapla(request.get_json(force=True))
    except (KeyError, ValueError, TypeError) as hata:
        return jsonify({"hata": str(hata)}), 400
    return jsonify({"risk": risk, **karar(risk)})


if __name__ == "__main__":
    os.environ.setdefault("SITE_KULLANICI", "deneme")
    app.secret_key = os.environ.get("SECRET_KEY") or os.urandom(32)
    app.run(debug=True, port=5050)

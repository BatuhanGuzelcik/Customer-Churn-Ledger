
# 1. IMPORT EVERY REQUIRED LIBRARY
import pandas as pd # Used to read the Excel file
import numpy as np # Used for numeric array and matrix operations
import pickle # Used to save the models as pickle files
import os # Used for file and folder operations
import json # Used to save model metrics for the website
import warnings
warnings.filterwarnings("ignore") # Hide warnings so they do not clutter the output

from sklearn.model_selection import train_test_split # Split the data into train and test sets
from sklearn.preprocessing import LabelEncoder, StandardScaler # Turn text values into numbers
from sklearn.linear_model import LogisticRegression # Build the logistic regression model
from sklearn.ensemble import RandomForestClassifier # Build the random forest model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix # Measure model accuracy

# 2. LOAD THE DATA AND TAKE A FIRST LOOK
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dosya_yolu = os.path.join(BASE_DIR, "saas_musteri_verisi.xlsx")
df = pd.read_excel(dosya_yolu)

# 2.5 EXPLORATORY ANALYSIS FOR THE WEB REPORT, ON THE RAW DATA
def kirilim(sutun, sinirlar=None, etiketler=None):
    """Count customers and the churn rate for each group in a column."""
    gruplar = pd.cut(df[sutun], sinirlar, labels=etiketler) if sinirlar else df[sutun]
    tablo = df.groupby(gruplar, observed=True)["Churn"].agg(["count", "mean"])
    return [{"grup": str(g), "musteri": int(s["count"]), "oran": float(s["mean"])} for g, s in tablo.iterrows()]

sayisal_sutunlar = ["Yas", "Abonelik_Suresi_Ay", "Aylik_Ucret", "Haftalik_Giris_Sayisi", "Destek_Talebi_Sayisi"]
ortalamalar = df.groupby("Churn")[sayisal_sutunlar].mean()

# Group labels stay in Turkish: the report page prints them as-is.
veri_ozeti = {
    "ayrilan": int(df["Churn"].sum()),
    "eksik_ucret": int(df["Aylik_Ucret"].isnull().sum()),
    "kayip_gelir": float(df.loc[df["Churn"] == 1, "Aylik_Ucret"].sum()),
    "toplam_gelir": float(df["Aylik_Ucret"].sum()),
    "ortalamalar": {s: {"kalan": float(ortalamalar.loc[0, s]), "giden": float(ortalamalar.loc[1, s])} for s in sayisal_sutunlar},
    "sure": kirilim("Abonelik_Suresi_Ay", [0, 6, 12, 24, 36, 999], ["0–6 ay", "7–12 ay", "13–24 ay", "25–36 ay", "37 ay ve üzeri"]),
    "destek": kirilim("Destek_Talebi_Sayisi", [-1, 1, 3, 5, 7, 999], ["0–1 talep", "2–3 talep", "4–5 talep", "6–7 talep", "8 ve üzeri"]),
    "giris": kirilim("Haftalik_Giris_Sayisi", [0, 6, 10, 15, 999], ["6 ve altı", "7–10", "11–15", "16 ve üzeri"]),
    "ucret": kirilim("Aylik_Ucret", [0, 50, 100, 150, 9999], ["$50 ve altı", "$51–100", "$101–150", "$151 ve üzeri"]),
    "yas": kirilim("Yas", [0, 30, 40, 50, 999], ["30 ve altı", "31–40", "41–50", "51 ve üzeri"]),
    "sozlesme": kirilim("Sozlesme_Turu"),
    "odeme": kirilim("Odeme_Yontemi"),
    "gecikme": kirilim("Gecikmis_Fatura_Var_Mi"),
    "capraz": [
        {"sozlesme": s, "gecikme": g, "musteri": int(t["count"]), "oran": float(t["mean"])}
        for (s, g), t in df.groupby(["Sozlesme_Turu", "Gecikmis_Fatura_Var_Mi"])["Churn"].agg(["count", "mean"]).iterrows()
    ],
}

# 3. CLEAN THE DATA AND FILL MISSING VALUES (IMPUTATION)
eksik_sayisi = df.isnull().sum()
print(eksik_sayisi[eksik_sayisi > 0])

# Fill blanks (NaN) in the monthly fee column with the overall mean
ortalama_ucret = df["Aylik_Ucret"].mean()
df["Aylik_Ucret"] = df["Aylik_Ucret"].fillna(ortalama_ucret)
print(f"Filled empty values in 'Aylik_Ucret' with the column mean (${ortalama_ucret:.2f}).")

# 4. TURN TEXT COLUMNS INTO NUMBERS (LABEL ENCODING)
label_encoders = {}
kategorik_sutunlar = ["Sozlesme_Turu", "Odeme_Yontemi", "Gecikmis_Fatura_Var_Mi"] 

for sutun in kategorik_sutunlar: 
    le = LabelEncoder() 
    df[sutun] = le.fit_transform(df[sutun])
    label_encoders[sutun] = le # Keep the encoder so new rows can use the same codes
    print(f"Encoded '{sutun}' -> classes: {list(le.classes_)}")

# 5. SEPARATE INPUTS (X) FROM THE TARGET (y)
hedef_sutun = "Churn"
haric_tutulacaklar = ["Musteri_ID", hedef_sutun]

ozellikler = [col for col in df.columns if col not in haric_tutulacaklar]

X = df[ozellikler] # Inputs (features)
y = df[hedef_sutun] # Target (1: left, 0: stayed)

print(f"\nFeatures used by the model ({len(ozellikler)}):")
print(ozellikler)

# 6. SPLIT THE DATA INTO TRAIN AND TEST SETS
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

# 7. SCALE THE FEATURES (STANDARDIZATION)
scaler = StandardScaler() # Create the scaler
X_train_scaled = scaler.fit_transform(X_train) # Fit the scaler on the train set and transform it
X_test_scaled = scaler.transform(X_test) # Transform the test set with the same scaler

# 8. TRAIN THE MODELS AND COMPARE THEM
log_model = LogisticRegression(random_state=42, max_iter=1000)
log_model.fit(X_train_scaled, y_train)

# The scorecard and the live decision share one cutoff: 30% and above means "will leave" / medium risk.
# A 50% cutoff missed most leavers; 30% catches more of them with the same model.
KARAR_ESIGI = 0.30
YUKSEK_ESIK = 0.70

def esikle(model, X, esik=KARAR_ESIGI):
    return (model.predict_proba(X)[:, 1] >= esik).astype(int)

y_pred_log = esikle(log_model, X_test_scaled)
acc_log = accuracy_score(y_test, y_pred_log) # Compute accuracy
print(f"Logistic regression accuracy ({KARAR_ESIGI * 100:.0f}% threshold): {acc_log * 100:.2f}%")

# MODEL 2: Random Forest Classifier
print("\n" + "=" * 50)
print("2. MODEL: TRAINING THE RANDOM FOREST CLASSIFIER...")
print("=" * 50)
rf_model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
rf_model.fit(X_train_scaled, y_train)

y_pred_rf = esikle(rf_model, X_test_scaled)
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"Random forest accuracy ({KARAR_ESIGI * 100:.0f}% threshold): {acc_rf * 100:.2f}%")

# 9. DETAILED SCORECARD AND CONFUSION MATRIX
print("Detailed report for the random forest:")
print(classification_report(y_test, y_pred_rf, target_names=["Stayed (0)", "Left (1)"]))

cm = confusion_matrix(y_test, y_pred_rf) 
print("Confusion matrix:")
print(f"True stay: {cm[0][0]} | False leave: {cm[0][1]}")
print(f"False stay: {cm[1][0]} | True leave: {cm[1][1]}")

# 10. FEATURE IMPORTANCE, THE REPORT THE BUSINESS ASKED FOR
onem_dereceleri = rf_model.feature_importances_ # Importance of each feature
onem_tablosu = pd.DataFrame({ # Put the importances in a table
    "Feature": ozellikler,
    "Importance %": [round(x * 100, 2) for x in onem_dereceleri]
}).sort_values(by="Importance %", ascending=False) # Sort from most important to least

for sira, (_, satir) in enumerate(onem_tablosu.iterrows(), 1):
    print(f"{sira}. {satir['Feature']:<25} : {satir['Importance %']}%") # Print the ranking

# 11. LIVE PREDICTION FOR ONE NEW CUSTOMER
def yeni_musteri_risk_tahmini(yas, sure, ucret, giris, destek, sozlesme, odeme, gecikme): # Score one new customer
    """
    Live decision for a customer who was not in the training file.
    """
    # 1. Encode the text fields with the fitted encoders
    sozlesme_kod = label_encoders["Sozlesme_Turu"].transform([sozlesme])[0]
    odeme_kod = label_encoders["Odeme_Yontemi"].transform([odeme])[0]
    gecikme_kod = label_encoders["Gecikmis_Fatura_Var_Mi"].transform([gecikme])[0]
    
    # 2. Build a one-row table
    yeni_df = pd.DataFrame([[yas, sure, ucret, giris, destek, sozlesme_kod, odeme_kod, gecikme_kod]], 
                           columns=ozellikler)
    
    # 3. Scale it with the fitted scaler
    yeni_scaled = scaler.transform(yeni_df)
    
    # 4. Probability of class 1, meaning the customer leaves
    risk_olasiligi = rf_model.predict_proba(yeni_scaled)[0][1]
    
  
    print("LIVE RISK REPORT FOR A NEW CUSTOMER")
   
    print(f"Contract: {sozlesme} | Tenure: {sure} months | Support tickets: {destek} | Monthly fee: ${ucret}")
    print(f"Chance of leaving: {risk_olasiligi * 100:.2f}%")
    
    if risk_olasiligi >= YUKSEK_ESIK:
        print("DECISION: HIGH RISK. Assign a representative today and offer a 20% renewal discount.")
    elif risk_olasiligi >= KARAR_ESIGI:
        print("DECISION: MEDIUM RISK. Send a regular satisfaction survey.")
    else:
        print("DECISION: LOW RISK. Loyal customer profile.")
    print("-" * 50)

# Sample: a new monthly customer with many support tickets
yeni_musteri_risk_tahmini(
    yas=34,
    sure=3,              # Customer for 3 months (new)
    ucret=149.0,         # Pays $149
    giris=4,             # Logs in only 4 times a week (low use)
    destek=8,            # Opened 8 support tickets (a real problem)
    sozlesme="Aylık",    # Monthly contract; this value must match the spreadsheet
    odeme="Kredi Kartı",
    gecikme="Evet"       # Has an overdue bill
)

# 12. SAVE THE TRAINED MODEL AND ITS HELPERS (PICKLE)
kayit_klasoru = os.path.join(BASE_DIR, "kaydedilen_modeller")
os.makedirs(kayit_klasoru, exist_ok=True)

with open(f"{kayit_klasoru}/rf_churn_model.pkl", "wb") as f:
    pickle.dump(rf_model, f)

with open(f"{kayit_klasoru}/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open(f"{kayit_klasoru}/encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

with open(f"{kayit_klasoru}/ozellikler.pkl", "wb") as f:
    pickle.dump(ozellikler, f)
    
# 13. SAVE THE METRICS (JSON)
# Keys stay in Turkish because templates/index.html reads them by these names.
rapor = classification_report(y_test, y_pred_rf, output_dict=True)
metrikler = {
    "toplam_musteri": int(len(df)),
    "churn_orani": float(y.mean()),
    "egitim_sayisi": int(X_train.shape[0]),
    "test_sayisi": int(X_test.shape[0]),
    "karar_esigi": KARAR_ESIGI,
    "yuksek_esik": YUKSEK_ESIK,
    "dogruluk_log": float(acc_log),
    "dogruluk_rf": float(acc_rf),
    "hata_matrisi": cm.tolist(),
    "kesinlik_churn": float(rapor["1"]["precision"]),
    "duyarlilik_churn": float(rapor["1"]["recall"]),
    "onem": [
        {"ozellik": satir["Feature"], "yuzde": float(satir["Importance %"])}
        for _, satir in onem_tablosu.iterrows()
    ],
    "araliklar": {
        sutun: {"min": float(df[sutun].min()), "max": float(df[sutun].max()), "ort": float(df[sutun].mean())}
        for sutun in ["Yas", "Abonelik_Suresi_Ay", "Aylik_Ucret", "Haftalik_Giris_Sayisi", "Destek_Talebi_Sayisi"]
    },
    "siniflar": {sutun: list(le.classes_) for sutun, le in label_encoders.items()},
    "veri": veri_ozeti,
}
with open(f"{kayit_klasoru}/metrikler.json", "w", encoding="utf-8") as f:
    json.dump(metrikler, f, ensure_ascii=False, indent=2)

print(f"\nSaved the model, scaler, and encoders to '{kayit_klasoru}'.")
print("=" * 70)
print("TRAINING FINISHED. THE REPORT IS READY.")
print("=" * 70)

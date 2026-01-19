# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 22:21:29 2025

@author: yaren
"""

# PROJE: KALP YETMEZLİĞİ RİSK TAHMİNİ (ML + MCDM + OPTİMİZASYON)
# AKIŞ:  Veri -> 5-Fold CV ile Model Değerlendirme -> TOPSIS ile Seçim -> Eşik Değeri Ayarı + GRAFİKLER
# =======================================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 0. AŞAMA: VERİ YÜKLEME VE ÖN HAZIRLIK
# =============================================================================
print("### 0. AŞAMA: VERİ SETİ HAZIRLANIYOR... ###")

try:
    df = pd.read_csv('heart_failure_clinical_records_dataset.csv')
except FileNotFoundError:
    # OneDrive Desktop yolu
    df = pd.read_csv('C:/Users/yaren/OneDrive/Desktop/heart_failure_clinical_records_dataset.csv')

X = df.drop(['DEATH_EVENT'], axis=1)
y = df['DEATH_EVENT']

# Tüm veri için ölçeklendirme (CV bu X_scaled üzerinde yapılacak)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Veri başarıyla yüklendi ve ölçeklendi.")
print("-" * 60)

# Son aşamada kullanmak için train/test ayırıyoruz (sabit kalsın diye random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =============================================================================
# 1. AŞAMA: 5-FOLD CROSS VALIDATION İLE TÜM MODELLERİN DEĞERLENDİRİLMESİ
# =============================================================================
print("\n### 1. AŞAMA: 5-FOLD CV İLE MODELLERİN DEĞERLENDİRİLMESİ... ###")

models = {
    "SVM": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
cv_probas = {}  # Her model için CV olasılıklarını saklayacağız (threshold için kullanacağız)

for name, model in models.items():
    print(f"→ {name} için cross-validation çalışıyor...")
    
    # Her fold'da model yeniden eğitilir, tüm gözlemler için CV-tahmin döner
    y_pred_cv = cross_val_predict(model, X_scaled, y, cv=cv, method="predict")
    y_proba_cv = cross_val_predict(model, X_scaled, y, cv=cv, method="predict_proba")[:, 1]
    
    acc = accuracy_score(y, y_pred_cv)
    rec = recall_score(y, y_pred_cv)
    f1 = f1_score(y, y_pred_cv)
    auc = roc_auc_score(y, y_proba_cv)
    
    cv_probas[name] = y_proba_cv  # threshold aşamasında kullanmak için kaydediyoruz
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Recall": rec,
        "F1_Score": f1,
        "AUC": auc
    })

df_results = pd.DataFrame(results)

print("\n--- 5-FOLD CV SONUÇ TABLOSU (ORTALAMA METRİKLER) ---")
print(df_results.to_string(index=False))

# ====== GRAFİK 1: MODELLERE GÖRE ACCURACY ve RECALL KARŞILAŞTIRMASI ======
plt.figure(figsize=(10,5))
x = np.arange(len(df_results))
width = 0.35

plt.bar(x - width/2, df_results["Accuracy"], width, label="Accuracy")
plt.bar(x + width/2, df_results["Recall"],   width, label="Recall")

plt.xticks(x, df_results["Model"], rotation=30)
plt.ylim(0, 1.0)
plt.ylabel("Skor")
plt.title("Modellere Göre Accuracy ve Recall (5-Fold CV Ortalamaları)")
plt.legend()
plt.tight_layout()
plt.show()

# =============================================================================
# 2. AŞAMA: ÇKVV (TOPSIS) İLE EN İYİ MODEL SEÇİMİ
# =============================================================================
print("\n" + "#"*60)
print("### 2. AŞAMA: TOPSIS YÖNTEMİ İLE MODEL SEÇİMİ ###")
print("#"*60)

# Tıbbi önceliklere göre ağırlıklar
weights = {
    'Accuracy': 0.20,
    'Recall':   0.40,  # EN ÖNEMLİ KRİTER
    'F1_Score': 0.20,
    'AUC':      0.20
}

def calculate_topsis(df, weights):
    metrics = ['Accuracy', 'Recall', 'F1_Score', 'AUC']
    matrix = df[metrics].values.astype(float)
    
    # 1) Vektör normalizasyonu
    norm_matrix = matrix / np.sqrt((matrix**2).sum(axis=0))
    
    # 2) Ağırlıklandırma
    w_vector = np.array([weights[m] for m in metrics])
    weighted_matrix = norm_matrix * w_vector
    
    # 3) İdeal en iyi ve en kötü çözümler
    ideal_best = weighted_matrix.max(axis=0)
    ideal_worst = weighted_matrix.min(axis=0)
    
    # 4) Uzaklıklar
    dist_best = np.sqrt(((weighted_matrix - ideal_best)**2).sum(axis=1))
    dist_worst = np.sqrt(((weighted_matrix - ideal_worst)**2).sum(axis=1))
    
    # 5) Göreli yakınlık (TOPSIS skoru)
    scores = dist_worst / (dist_best + dist_worst)
    return scores

df_results['TOPSIS_Score'] = calculate_topsis(df_results, weights)

df_sorted = df_results.sort_values(by='TOPSIS_Score', ascending=False).reset_index(drop=True)

print(f"\nKriter Ağırlıkları: Recall=%{weights['Recall']*100}, Diğerleri=%20")
print("-" * 50)
print(df_sorted[['Model', 'Accuracy', 'Recall', 'F1_Score', 'AUC', 'TOPSIS_Score']].to_string(index=False))
print("-" * 50)

best_model_name = df_sorted.iloc[0]['Model']
print(f"\n>>> SEÇİLEN MODEL (TOPSIS'e göre): {best_model_name}")

# Seçilen model nesnesini tekrar eğitmek için alalım
best_model_object = models[best_model_name]
best_model_object.fit(X_train, y_train)  # final model train set üzerinde eğitiliyor

# =============================================================================
# 3. AŞAMA: SEÇİLEN MODEL İÇİN THRESHOLD (EŞİK) OPTİMİZASYONU
# =============================================================================
print("\n" + "#"*60)
print(f"### 3. AŞAMA: {best_model_name} İÇİN THRESHOLD OPTİMİZASYONU ###")
print("#"*60)

# Seçilen model için daha önce saklanan CV-olasılıklarını alıyoruz
y_cv_proba_best = cv_probas[best_model_name]

thresholds = np.arange(0.10, 0.95, 0.05)
thresh_rows = []

print(f"{'Threshold':<10} {'Accuracy':<10} {'Recall':<10} {'Denge':<10}")
print("-" * 45)

for t in thresholds:
    y_pred_t = (y_cv_proba_best >= t).astype(int)
    acc_t = accuracy_score(y, y_pred_t)
    rec_t = recall_score(y, y_pred_t)
    balance = (acc_t + rec_t) / 2  # basit denge skoru
    
    thresh_rows.append({
        "Threshold": t,
        "Accuracy": acc_t,
        "Recall": rec_t,
        "Balance": balance
    })
    
    print(f"{t:<10.2f} {acc_t:<10.3f} {rec_t:<10.3f} {balance:<10.3f}")

df_thresh = pd.DataFrame(thresh_rows)

# ====== GRAFİK 2: THRESHOLD'A GÖRE ACCURACY, RECALL ve DENGE ======
plt.figure(figsize=(10,5))
plt.plot(df_thresh["Threshold"], df_thresh["Accuracy"], marker="o", label="Accuracy")
plt.plot(df_thresh["Threshold"], df_thresh["Recall"],   marker="o", label="Recall")
plt.plot(df_thresh["Threshold"], df_thresh["Balance"],  marker="o", linewidth=3, label="Denge (Acc+Rec)/2")
plt.xlabel("Threshold")
plt.ylabel("Skor")
plt.ylim(0, 1.0)
plt.title(f"{best_model_name} İçin Threshold - Accuracy/Recall/Denge Grafiği")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# En yüksek denge skorunu veren eşiği seç
best_idx = df_thresh['Balance'].idxmax()
final_threshold = df_thresh.loc[best_idx, 'Threshold']
final_acc = df_thresh.loc[best_idx, 'Accuracy']
final_rec = df_thresh.loc[best_idx, 'Recall']

print("\n" + "="*60)
print(f"OTOMATİK SEÇİLEN EŞİK DEĞERİ: {final_threshold:.2f}")
print(f"Bu eşiğe göre CV üzerinde:")
print(f" -> Accuracy: %{final_acc*100:.2f}")
print(f" -> Recall  : %{final_rec*100:.2f}")
print("="*60)

# =============================================================================
# 4. AŞAMA: SEÇİLEN EŞİK ÖNCESİ / SONRASI KARŞILAŞTIRMA ve CONFUSION MATRIX
# =============================================================================
print("\n### 4. AŞAMA: TEST SETİ ÜZERİNDE FİNAL SONUÇLAR ###")

# 4.1 – Test setinde olasılıkları al
y_test_proba = best_model_object.predict_proba(X_test)[:, 1]

# Varsayılan eşik (0.50) ile sonuçlar
y_test_pred_default = (y_test_proba >= 0.50).astype(int)
acc_default = accuracy_score(y_test, y_test_pred_default)
rec_default = recall_score(y_test, y_test_pred_default)

# Optimize edilmiş eşik ile sonuçlar
y_test_pred_final = (y_test_proba >= final_threshold).astype(int)
test_acc = accuracy_score(y_test, y_test_pred_final)
test_rec = recall_score(y_test, y_test_pred_final)
test_f1 = f1_score(y_test, y_test_pred_final)

print(f"Varsayılan Eşik (0.50) -> Accuracy: %{acc_default*100:.2f}, Recall: %{rec_default*100:.2f}")
print(f"Optimizasyon Sonrası Threshold ({final_threshold:.2f}) -> Accuracy: %{test_acc*100:.2f}, Recall: %{test_rec*100:.2f}")

# ====== GRAFİK 3: OPTİMİZASYON ÖNCESİ / SONRASI ACCURACY & RECALL ======
plt.figure(figsize=(6,5))
metrics = ["Accuracy", "Recall"]
before = [acc_default, rec_default]
after  = [test_acc,   test_rec]

x = np.arange(len(metrics))
width = 0.35

plt.bar(x - width/2, before, width, label="Önce (0.50)")
plt.bar(x + width/2, after,  width, label=f"Sonra ({final_threshold:.2f})")

plt.xticks(x, metrics)
plt.ylim(0, 1.0)
plt.ylabel("Skor")
plt.title(f"{best_model_name} - Eşik Optimizasyonu Öncesi / Sonrası")
plt.legend()
plt.tight_layout()
plt.show()

# Confusion Matrix (optimizasyon sonrası)
cm = confusion_matrix(y_test, y_test_pred_final)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', cbar=False)
plt.title(f"Confusion Matrix\nModel: {best_model_name} | Threshold: {final_threshold:.2f}")
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek")
plt.tight_layout()
plt.show()

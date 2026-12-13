"""Latih, evaluasi, simpan model, lalu buat rekomendasi data uji. Jalankan: python latih_model.py"""
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sistem import DIR, FITUR_A, FITUR_B, rekomendasi

latih = pd.read_csv(DIR / 'data' / 'data_latih.csv')
uji = pd.read_csv(DIR / 'data' / 'data_uji.csv')
TARGET = 'kondisi_laut'
SKENARIO = {'A': FITUR_A, 'B': FITUR_B}   # A: dengan gelombang, B: tanpa gelombang
cv = StratifiedKFold(5, shuffle=True, random_state=42)

def kandidat():
    return {
        'Baseline': (DummyClassifier(strategy='most_frequent'), {}),
        'Random Forest': (RandomForestClassifier(class_weight='balanced', random_state=42),
                          {'n_estimators': [100, 300], 'max_depth': [2, 4, None], 'min_samples_leaf': [1, 3]}),
        'KNN': (Pipeline([('skala', StandardScaler()), ('knn', KNeighborsClassifier())]),
                {'knn__n_neighbors': [3, 5, 7, 9], 'knn__weights': ['uniform', 'distance']}),
    }

(DIR / 'hasil').mkdir(exist_ok=True)
(DIR / 'model').mkdir(exist_ok=True)
model, hasil, laporan = {}, [], []
for s, fitur in SKENARIO.items():
    for nama, (est, grid) in kandidat().items():
        g = GridSearchCV(est, grid, scoring='f1_macro', cv=cv).fit(latih[fitur], latih[TARGET])
        p = g.predict(uji[fitur])
        model[s, nama] = g.best_estimator_
        hasil.append({'skenario': s, 'model': nama, 'f1_cv': g.best_score_,
                      'akurasi': accuracy_score(uji[TARGET], p),
                      'akurasi_seimbang': balanced_accuracy_score(uji[TARGET], p),
                      'f1_macro': f1_score(uji[TARGET], p, average='macro'),
                      'parameter': g.best_params_})
        laporan.append(f'== Skenario {s} - {nama} ==\n' + classification_report(uji[TARGET], p, zero_division=0))
        if nama != 'Baseline':
            ConfusionMatrixDisplay.from_predictions(uji[TARGET], p, colorbar=False)
            plt.title(f'{nama} - Skenario {s}')
            plt.savefig(DIR / 'hasil' / f'cm_{s}_{nama.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            plt.close()

hasil = pd.DataFrame(hasil)
hasil.to_csv(DIR / 'hasil' / 'evaluasi.csv', index=False)
(DIR / 'hasil' / 'laporan_klasifikasi.txt').write_text('\n'.join(laporan))
paket = {'model': model}
joblib.dump(paket, DIR / 'model' / 'model_melaut.joblib')
rek = pd.DataFrame([rekomendasi(r, paket) for r in uji.to_dict('records')])
pd.concat([uji, rek], axis=1).to_csv(DIR / 'hasil' / 'rekomendasi_data_uji.csv', index=False)
print(hasil.drop(columns='parameter').round(3).to_string(index=False))

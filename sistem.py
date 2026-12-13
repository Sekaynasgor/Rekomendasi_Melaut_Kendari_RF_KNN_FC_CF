"""Forward chaining + certainty factor. Aturan ada di aturan_cf.csv, ambang di ambang.json."""
import json
from pathlib import Path
import joblib
import pandas as pd

DIR = Path(__file__).resolve().parent
FITUR_B = ['suhu_c', 'kelembapan_pct', 'kec_angin_knot', 'wind_gust_knot', 'kec_arus']
FITUR_A = FITUR_B + ['tinggi_gelombang_m']

def muat_model():
    berkas = DIR / 'model' / 'model_melaut.joblib'
    try:
        return joblib.load(berkas)
    except Exception:  # belum ada, atau dibuat dengan versi pustaka lain: latih ulang
        import runpy
        runpy.run_path(str(DIR / 'latih_model.py'))
        return joblib.load(berkas)

def muat_aturan():
    d = pd.read_csv(DIR / 'aturan_cf.csv', sep=None, engine='python')
    return [(r.kode, r.premis.split('+'), r.kesimpulan, float(r.cf_pakar)) for r in d.itertuples()]

def muat_ambang():
    return json.loads((DIR / 'ambang.json').read_text())

def fakta_awal(x, label_ml, cf_ml, a):
    w, g = x['kec_angin_knot'], x['tinggi_gelombang_m']
    syarat = {
        'angin_bahaya': w > a['angin_bahaya_knot'],
        'angin_waspada': a['angin_waspada_knot'] < w <= a['angin_bahaya_knot'],
        'angin_normal': w <= a['angin_waspada_knot'],
        'gelombang_bahaya': g > a['gelombang_bahaya_m'],
        'gelombang_waspada': a['gelombang_waspada_m'] < g <= a['gelombang_bahaya_m'],
        'gelombang_normal': g <= a['gelombang_waspada_m'],
        'gust_kuat': x['wind_gust_knot'] >= a['gust_kuat_knot'],
        'arus_kuat': x['kec_arus'] >= a['arus_kuat'],
    }
    fakta = {k: 1.0 for k, v in syarat.items() if v}
    fakta['ml_' + label_ml.lower()] = float(cf_ml)
    return fakta

def forward_chaining(fakta, aturan):
    fakta, jejak, terpakai = dict(fakta), [], set()
    while True:
        siap = next((r for r in aturan if r[0] not in terpakai and all(p in fakta for p in r[1])), None)
        if siap is None:
            return fakta, jejak
        kode, premis, hasil, cf_pakar = siap
        cf = cf_pakar * min(fakta[p] for p in premis)
        lama = fakta.get(hasil, 0.0)
        fakta[hasil] = lama + cf * (1 - lama)
        terpakai.add(kode)
        jejak.append(f'{kode}->{hasil}({cf:.2f})')

def rekomendasi(x, paket=None, nama_model='Random Forest'):
    paket = paket or muat_model()
    a = muat_ambang()
    m = paket['model']['A', nama_model]
    proba = m.predict_proba(pd.DataFrame([x])[FITUR_A])[0]
    label, cf_ml = m.classes_[proba.argmax()], proba.max()
    fakta, jejak = forward_chaining(fakta_awal(x, label, cf_ml, a), muat_aturan())
    # prioritas keselamatan: bahaya > waspada > aman
    for kunci, batas, teks in [('TIDAK_MELAUT', 'cf_min_tidak_melaut', 'TIDAK DISARANKAN MELAUT'),
                               ('WASPADA', 'cf_min_waspada', 'MELAUT DENGAN WASPADA'),
                               ('AMAN', 'cf_min_aman', 'AMAN MELAUT')]:
        if fakta.get(kunci, 0) >= a[batas]:
            keputusan, cf = teks, fakta[kunci]
            break
    else:
        keputusan, cf = 'TIDAK PASTI - cek info BMKG', 0.0
    return {'prediksi_ml': str(label), 'keputusan': keputusan,
            'cf': round(float(cf), 3), 'aturan': '; '.join(jejak)}

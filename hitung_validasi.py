"""Bandingkan penilaian pakar (dokumen/validasi_pakar.csv) dengan sistem."""
import pandas as pd
from sistem import DIR, muat_model, rekomendasi

d = pd.read_csv(DIR / 'dokumen' / 'validasi_pakar.csv', sep=None, engine='python', encoding='utf-8-sig')
d['penilaian_pakar'] = d['penilaian_pakar'].fillna('').astype(str).str.strip().str.upper()
d = d[d['penilaian_pakar'] != ''].copy()
if d.empty:
    raise SystemExit('Kolom penilaian_pakar masih kosong. Isi dulu: AMAN, WASPADA, atau TIDAK.')
salah = d[~d['penilaian_pakar'].isin(['AMAN', 'WASPADA', 'TIDAK'])]
if not salah.empty:
    raise SystemExit(f'Isian tidak dikenal pada kasus: {salah["kasus"].tolist()}')
paket = muat_model()
peta = {'AMAN MELAUT': 'AMAN', 'MELAUT DENGAN WASPADA': 'WASPADA', 'TIDAK DISARANKAN MELAUT': 'TIDAK'}
d['sistem'] = [peta.get(rekomendasi(r, paket)['keputusan'], 'TIDAK PASTI') for r in d.to_dict('records')]
d.to_csv(DIR / 'hasil' / 'hasil_validasi.csv', index=False)
print(f"Kesesuaian: {(d.sistem == d.penilaian_pakar).mean():.1%} dari {len(d)} kasus")
print(pd.crosstab(d.penilaian_pakar, d.sistem))

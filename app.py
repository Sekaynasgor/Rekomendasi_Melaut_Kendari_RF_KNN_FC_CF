"""Antarmuka web. Jalankan: streamlit run app.py"""
import pandas as pd
import streamlit as st
from sistem import DIR, muat_model, rekomendasi

st.title('Rekomendasi Keputusan Melaut - Perairan Kendari')
st.caption('Prototipe penelitian. Nilai CF belum divalidasi pakar; selalu cek prakiraan resmi BMKG.')

nama_model = st.selectbox('Model', ['Random Forest', 'KNN'])
x = {
    'suhu_c': st.number_input('Suhu (°C)', 15.0, 45.0, 29.0),
    'kelembapan_pct': st.number_input('Kelembapan (%)', 30.0, 100.0, 79.0),
    'kec_angin_knot': st.number_input('Kecepatan angin (knot)', 0.0, 80.0, 5.0),
    'wind_gust_knot': st.number_input('Hembusan angin / gust (knot)', 0.0, 100.0, 10.0),
    'tinggi_gelombang_m': st.number_input('Tinggi gelombang (m)', 0.0, 10.0, 0.3, 0.1),
    'kec_arus': st.number_input('Kecepatan arus (satuan sesuai dataset)', 0.0, 5.0, 0.42, 0.01),
}

if st.button('Lihat rekomendasi'):
    r = rekomendasi(x, muat_model(), nama_model)
    tampil = {'AMAN MELAUT': st.success, 'TIDAK DISARANKAN MELAUT': st.error}.get(r['keputusan'], st.warning)
    tampil(f"{r['keputusan']} (CF {r['cf']:.2f})")
    st.write('Prediksi model:', r['prediksi_ml'])
    st.write('Aturan terpakai:', r['aturan'] or '-')
    latih = pd.read_csv(DIR / 'data' / 'data_latih.csv')
    luar = [k for k, v in x.items() if not latih[k].min() <= v <= latih[k].max()]
    if luar:
        st.info('Di luar rentang data latih (prediksi model kurang bisa dipercaya): ' + ', '.join(luar))

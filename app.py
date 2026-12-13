"""Antarmuka web. Jalankan: python -m streamlit run app.py"""
import pandas as pd
import streamlit as st
from sistem import DIR, muat_aturan, muat_model, rekomendasi

st.set_page_config(page_title='Melaut Kendari', page_icon='🌊', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&display=swap');
h1,h2,h3,.judul{font-family:'Bricolage Grotesque',sans-serif !important;}
.block-container{max-width:1120px;padding-top:3.5rem;}
.laut{border-radius:20px;overflow:hidden;color:#fff;}
.laut .isi{padding:26px 28px 0;}
.laut .judul{font-size:2.2rem;font-weight:800;line-height:1.12;margin:0 0 8px;}
.laut svg{display:block;width:100%;height:150px;}
</style>''', unsafe_allow_html=True)

st.title('Boleh melaut hari ini?')
st.caption('Perairan Kendari. Prototipe penelitian: nilai CF belum divalidasi pakar, selalu cek prakiraan resmi BMKG.')

@st.cache_resource
def paket_model():
    return muat_model()

kiri, kanan = st.columns([5, 6], gap='large')
with kiri:
    st.subheader('Kondisi saat ini')
    gelombang = st.slider('Tinggi gelombang (m)', 0.0, 4.0, 0.3, 0.05)
    angin = st.slider('Kecepatan angin (knot)', 0, 40, 5)
    gust = st.slider('Hembusan angin terkuat (knot)', 0, 60, 10)
    arus = st.slider('Kecepatan arus (satuan dataset)', 0.0, 2.0, 0.42, 0.01)
    with st.expander('Cuaca dan pilihan model'):
        suhu = st.slider('Suhu (°C)', 20.0, 40.0, 29.0, 0.5)
        lembap = st.slider('Kelembapan (%)', 40, 100, 79)
        nama_model = st.radio('Model', ['Random Forest', 'KNN'], horizontal=True)

x = {'suhu_c': suhu, 'kelembapan_pct': lembap, 'kec_angin_knot': angin, 'wind_gust_knot': gust,
     'tinggi_gelombang_m': gelombang, 'kec_arus': arus}
r = rekomendasi(x, paket_model(), nama_model)

gaya = {'AMAN MELAUT': ('#0B6E8A', 'Aman melaut', 'Kondisi masih dalam batas. Tetap bawa pelampung dan alat komunikasi.'),
        'MELAUT DENGAN WASPADA': ('#8A5A00', 'Melaut dengan waspada', 'Ada tanda risiko. Jangan terlalu jauh dan pantau perubahan cuaca.'),
        'TIDAK DISARANKAN MELAUT': ('#9B2226', 'Jangan melaut dulu', 'Kondisi melewati batas bahaya untuk perahu nelayan.')}
warna, judul, saran = gaya.get(r['keputusan'], ('#52616B', 'Belum bisa dipastikan', 'Cek informasi BMKG sebelum berangkat.'))

# tinggi ombak pada gambar mengikuti tinggi gelombang
a = 6 + min(gelombang, 3.0) * 18
ombak = f'M0 80 Q75 {80-a} 150 80 T300 80 T450 80 T600 80 V150 H0Z'

with kanan:
    st.markdown(
        f'<div class="laut" style="background:{warna}"><div class="isi">'
        f'<div class="judul">{judul}</div><div>{saran}</div></div>'
        f'<svg viewBox="0 0 600 150" preserveAspectRatio="none" role="img" aria-label="Gelombang {gelombang} meter">'
        f'<path d="{ombak}" fill="#fff" fill-opacity=".28"/></svg></div>', unsafe_allow_html=True)
    st.progress(min(r['cf'], 1.0), text=f"Tingkat keyakinan (CF): {r['cf']:.0%}")
    c1, c2, c3 = st.columns(3)
    c1.metric('Gelombang', f'{gelombang:.2f} m')
    c2.metric('Angin', f'{angin} knot')
    c3.metric('Prediksi model', r['prediksi_ml'])

    nama = {'angin_bahaya': 'angin berbahaya', 'angin_waspada': 'angin cukup kencang', 'angin_normal': 'angin normal',
            'gelombang_bahaya': 'gelombang berbahaya', 'gelombang_waspada': 'gelombang cukup tinggi',
            'gelombang_normal': 'gelombang rendah', 'gust_kuat': 'hembusan angin kuat', 'arus_kuat': 'arus kuat',
            'ml_rendah': 'model memprediksi Rendah', 'ml_tenang': 'model memprediksi Tenang',
            'risiko_naik': 'risiko naik', 'TIDAK_MELAUT': 'tidak melaut', 'WASPADA': 'waspada', 'AMAN': 'aman'}
    kode = [j.split('->')[0] for j in r['aturan'].split('; ') if j]
    peta = {k: (p, h) for k, p, h, _ in muat_aturan()}
    with st.expander('Kenapa hasilnya begitu?', expanded=True):
        for k in kode:
            premis, hasil = peta[k]
            st.write(f"**{k}**: {' dan '.join(nama.get(p, p) for p in premis)}, maka {nama.get(hasil, hasil)}")
        if not kode:
            st.write('Tidak ada aturan yang terpenuhi.')

    latih = pd.read_csv(DIR / 'data' / 'data_latih.csv')
    label = {'suhu_c': 'suhu', 'kelembapan_pct': 'kelembapan', 'kec_angin_knot': 'angin', 'wind_gust_knot': 'hembusan',
             'tinggi_gelombang_m': 'gelombang', 'kec_arus': 'arus'}
    luar = [label[k] for k, v in x.items() if not latih[k].min() <= v <= latih[k].max()]
    if luar:
        st.info('Nilai ini di luar data latih, jadi prediksi model kurang bisa dipercaya: ' + ', '.join(luar))

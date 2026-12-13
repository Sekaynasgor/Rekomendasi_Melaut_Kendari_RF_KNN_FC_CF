# Rekomendasi Keputusan Melaut di Perairan Kendari: Klasifikasi Kondisi Laut Random Forest dan KNN serta Aturan Keselamatan Forward Chaining Certainty Factor

**Buka aplikasi:** https://rekomendasimelautkendarirfknnfccf-k4dgxvrhtnzmrzncegi6xe.streamlit.app/

## Cara menjalankan (Python 3.10+), dari dalam folder ini
1. pip install -r requirements.txt
2. python latih_model.py
3. python -m streamlit run app.py

## Isi folder
- data/ : data latih dan uji
- latih_model.py : latih, evaluasi, simpan model, rekomendasi data uji
- sistem.py : forward chaining + certainty factor
- aturan_cf.csv, ambang.json : aturan, nilai CF, dan ambang (ubah sesuai pakar)
- app.py : antarmuka web
- hitung_validasi.py : kesesuaian sistem dengan penilaian pakar
- dokumen/ : lembar wawancara dan lembar validasi
- hasil/, model/ : keluaran program

## Urutan kerja
1. Wawancara pakar (dokumen/lembar_wawancara_pakar.docx).
2. Masukkan hasilnya ke aturan_cf.csv dan ambang.json.
3. Minta pakar mengisi kolom penilaian_pakar di dokumen/validasi_pakar.csv (AMAN / WASPADA / TIDAK),
   sebaiknya tanpa melihat keluaran sistem.
4. python hitung_validasi.py

## Catatan untuk laporan
- Label kondisi_laut terpisah sempurna oleh tinggi gelombang, sehingga akurasi skenario A tidak boleh dibaca sebagai kehebatan model.
- Data hanya 9-12 Desember 2026, hanya kelas Tenang dan Rendah.
- Nilai CF dan ambang waspada masih contoh. Ambang bahaya (angin > 15 knot, gelombang > 1,25 m) mengikuti imbauan BMKG untuk perahu nelayan.
- Prototipe penelitian, bukan dasar keputusan keselamatan di lapangan.

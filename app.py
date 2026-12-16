%%writefile app.py
import re
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from deep_translator import GoogleTranslator

st.set_page_config(
    page_title="NLP Agent - Evaluasi Pembelajaran Online",
    layout="wide"
)

# fungsi translasi otomatis ke bahasa inggris agar sesuai dengan vocabulary model coursera
def terjemahkan_ke_inggris(teks):
    try:
        hasil = GoogleTranslator(source="auto", target="en").translate(str(teks))
        return hasil if hasil else str(teks)
    except Exception:
        return str(teks)

# fungsi preprocessing teks (disamakan dengan tahap training di colab)
def preprocess_text(text):
    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# load semua model pakai cache supaya tidak berat saat dijalankan ulang
@st.cache_resource
def load_all_models():
    tfidf_vec = joblib.load("tfidf_vectorizer.pkl")
    nb = joblib.load("nb_sentiment_model.pkl")
    lstm = tf.keras.models.load_model("lstm_sentiment_model.keras")
    return tfidf_vec, nb, lstm

tfidf, nb_model, lstm_model = load_all_models()

label_map = {0: "negative", 1: "neutral", 2: "positive"}

# daftar kata kunci untuk mengelompokkan topik keluhan mahasiswa
kamus_aspek = {
    "Materi & Konten": ["content", "material", "basic", "outdated", "superficial", "depth", "slides", "boring"],
    "Instruktur & Penyampaian": ["instructor", "teacher", "professor", "accent", "explanation", "confusing", "fast", "slow"],
    "Tugas & Kuis": ["quiz", "quizzes", "assignment", "assignments", "grading", "peer", "exam", "hard", "difficult"],
    "Teknis Video / Platform": ["audio", "video", "sound", "subtitle", "platform", "link", "broken"]
}

# tahap reason: prediksi sentimen beserta nilai confidence
def prediksi_sentimen(daftar_teks, pilihan_model):
    teks_bersih = [preprocess_text(t) for t in daftar_teks]

    if pilihan_model == "Word Embedding + LSTM":
        try:
            input_data = tf.constant(teks_bersih, dtype=tf.string)
            prob = lstm_model.predict(input_data, verbose=0)
        except Exception:
            prob = lstm_model.predict(np.array(teks_bersih, dtype=object), verbose=0)

        idx_max = np.argmax(prob, axis=1)
        hasil_label = [label_map[i] for i in idx_max]
        nilai_conf = np.max(prob, axis=1)
    else:
        fitur_tfidf = tfidf.transform(teks_bersih)
        prob = nb_model.predict_proba(fitur_tfidf)
        idx_max = np.argmax(prob, axis=1)

        hasil_label = []
        for i in idx_max:
            kelas = nb_model.classes_[i]
            if kelas in label_map:
                hasil_label.append(label_map[kelas])
            else:
                hasil_label.append(str(kelas).lower())

        nilai_conf = np.max(prob, axis=1)

    return teks_bersih, hasil_label, nilai_conf

# tahap act: penentuan rekomendasi tindakan berdasarkan sentimen dan batas confidence
def rekomendasi_tindakan(sentimen, conf, batas_conf):
    if conf < batas_conf:
        return "Perlu Verifikasi Manual (Confidence Rendah)"
    elif sentimen == "negative":
        return "Prioritas Evaluasi dan Perbaikan Materi/Pengajaran"
    elif sentimen == "neutral":
        return "Perlu Monitoring Lebih Lanjut"
    else:
        return "Pertahankan Kualitas Pembelajaran"

def cek_aspek_keluhan(daftar_teks_keluhan):
    jumlah_aspek = {k: 0 for k in kamus_aspek}
    for teks in daftar_teks_keluhan:
        kata_unik = set(teks.split())
        for nama_aspek, kata_kunci in kamus_aspek.items():
            if kata_unik.intersection(kata_kunci):
                jumlah_aspek[nama_aspek] += 1
    return jumlah_aspek

# pengaturan di sidebar kiri
st.sidebar.header("Pengaturan Agen NLP")
st.sidebar.write("Nama: Supi Arianti")
st.sidebar.write("NIM: 1227050130")
st.sidebar.divider()

pilihan_model = st.sidebar.selectbox(
    "Pilih Model Analisis:",
    ["Word Embedding + LSTM", "TF-IDF + Naive Bayes"]
)

batas_conf = st.sidebar.slider(
    "Batas Minimum Confidence (Human-in-the-Loop):",
    min_value=0.40,
    max_value=0.90,
    value=0.60,
    step=0.05
)

st.sidebar.caption(
    "Jika nilai confidence prediksi berada di bawah batas ini, "
    "ulasan akan ditandai untuk diperiksa manual oleh tim evaluator."
)

# judul halaman utama
st.title("NLP Agent Evaluasi Kualitas Pembelajaran Online")
st.write("Sistem analisis sentimen dan rekomendasi tindak lanjut ulasan kursus Coursera pada lingkungan Agentic Campus.")

tab1, tab2, tab3 = st.tabs([
    "Uji Ulasan Satuan",
    "Evaluasi Kursus (CSV)",
    "Perbandingan Model"
])

# tab 1: pengujian untuk 1 kalimat ulasan (mendukung bahasa indonesia & inggris)
with tab1:
    st.subheader("Uji Coba Alur Sense - Reason - Act")
    input_ulasan = st.text_area(
        "Masukkan teks ulasan kursus (Bisa Bahasa Indonesia atau Bahasa Inggris):",
        value="Materinya terlalu sulit diikuti dan instruksi kuisnya sangat membingungkan.",
        height=100
    )

    if st.button("Analisis Ulasan", type="primary"):
        if input_ulasan.strip() == "":
            st.warning("Teks ulasan masih kosong.")
        else:
            teks_inggris = terjemahkan_ke_inggris(input_ulasan)
            bersih, label, conf = prediksi_sentimen([teks_inggris], pilihan_model)
            hasil_sentimen = label[0]
            skor_conf = float(conf[0])
            tindakan = rekomendasi_tindakan(hasil_sentimen, skor_conf, batas_conf)

            kol1, kol2, kol3 = st.columns(3)
            kol1.metric("Prediksi Sentimen", hasil_sentimen.capitalize())
            kol2.metric("Confidence Score", f"{skor_conf * 100:.2f}%")
            kol3.metric("Status Keputusan", "Otomatis" if skor_conf >= batas_conf else "Cek Manual")

            st.write("**1. Tahap Sense (Translasi & Preprocessing):**")
            if teks_inggris.strip().lower() != input_ulasan.strip().lower():
                st.caption(f"Hasil translasi ke Bahasa Inggris: {teks_inggris}")
            st.code(bersih[0])

            st.write("**2. Tahap Act (Keputusan Agen):**")
            if skor_conf < batas_conf or hasil_sentimen == "neutral":
                st.warning(tindakan)
            elif hasil_sentimen == "negative":
                st.error(tindakan)
            else:
                st.success(tindakan)

            if hasil_sentimen in ["negative", "neutral"]:
                hasil_aspek = cek_aspek_keluhan(bersih)
                terdeteksi = [k for k, v in hasil_aspek.items() if v > 0]
                if len(terdeteksi) > 0:
                    st.info("Topik masalah yang terdeteksi: " + ", ".join(terdeteksi))

# tab 2: evaluasi satu kursus penuh dari file csv
with tab2:
    st.subheader("Evaluasi Kualitas Mata Kuliah / Kursus secara Massal")

    pakai_sampel = st.checkbox("Gunakan data sampel bawaan (sample_coursera_demo.csv)", value=True)
    file_upload = st.file_uploader("Atau unggah file CSV ulasan (wajib ada kolom Review):", type=["csv"])
    csv_indo = st.checkbox("Ulasan pada CSV menggunakan Bahasa Indonesia (terjemahkan otomatis maks. 50 baris)")

    df_data = None
    if file_upload is not None:
        df_data = pd.read_csv(file_upload).dropna(subset=["Review"])
    elif pakai_sampel:
        try:
            df_data = pd.read_csv("sample_coursera_demo.csv").dropna(subset=["Review"])
        except FileNotFoundError:
            st.error("File sample_coursera_demo.csv tidak ditemukan di folder aplikasi.")

    if df_data is not None:
        if "CourseId" in df_data.columns:
            daftar_kursus = ["Semua Kursus"] + sorted(df_data["CourseId"].astype(str).unique().tolist())
            kursus_dipilih = st.selectbox("Pilih CourseId:", daftar_kursus)
            if kursus_dipilih != "Semua Kursus":
                df_uji = df_data[df_data["CourseId"].astype(str) == kursus_dipilih].copy()
            else:
                df_uji = df_data.copy()
        else:
            kursus_dipilih = "Semua Data"
            df_uji = df_data.copy()

        batas_baris = 50 if csv_indo else 500
        if len(df_uji) > batas_baris:
            st.caption(f"Menampilkan sampel acak {batas_baris} ulasan dari total {len(df_uji)} ulasan.")
            df_uji = df_uji.sample(batas_baris, random_state=42)

        with st.spinner("Sedang memproses ulasan..."):
            teks_masukan = df_uji["Review"].tolist()
            if csv_indo:
                teks_masukan = [terjemahkan_ke_inggris(t) for t in teks_masukan]

            list_bersih, list_pred, list_conf = prediksi_sentimen(teks_masukan, pilihan_model)
            df_uji["Clean_Text"] = list_bersih
            df_uji["Sentimen"] = list_pred
            df_uji["Confidence"] = np.round(list_conf, 4)
            df_uji["Tindakan_Agen"] = [
                rekomendasi_tindakan(s, c, batas_conf) for s, c in zip(list_pred, list_conf)
            ]

        total_data = len(df_uji)
        persen_pos = (df_uji["Sentimen"] == "positive").mean() * 100
        persen_neu = (df_uji["Sentimen"] == "neutral").mean() * 100
        persen_neg = (df_uji["Sentimen"] == "negative").mean() * 100
        perlu_cek = int((df_uji["Confidence"] < batas_conf).sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Ulasan", total_data)
        m2.metric("Sentimen Positif", f"{persen_pos:.1f}%")
        m3.metric("Sentimen Negatif", f"{persen_neg:.1f}%")
        m4.metric("Perlu Verifikasi Manual", f"{perlu_cek} ulasan")

        st.write("#### Kesimpulan Status Kursus")
        if persen_neg >= 20:
            st.error(
                f"Status: PERLU PERBAIKAN SEGERA (Negatif {persen_neg:.1f}%). "
                "Disarankan melakukan evaluasi silabus, materi, serta instruksi tugas/kuis pada kursus ini."
            )
        elif persen_neg >= 10 or persen_neu >= 20:
            st.warning(
                f"Status: PERLU MONITORING (Negatif {persen_neg:.1f}%, Netral {persen_neu:.1f}%). "
                "Secara umum berjalan baik, namun ada beberapa keluhan peserta yang perlu diperhatikan."
            )
        else:
            st.success(
                f"Status: BAIK (Positif {persen_pos:.1f}%). "
                "Kualitas pembelajaran sudah sangat baik dan dapat dipertahankan."
            )

        kiri, kanan = st.columns(2)
        with kiri:
            st.write("**Grafik Distribusi Sentimen**")
            fig, ax = plt.subplots(figsize=(5, 3.3))
            urutan = ["negative", "neutral", "positive"]
            hitung = df_uji["Sentimen"].value_counts().reindex(urutan, fill_value=0)
            ax.bar(hitung.index, hitung.values, color=["#d9534f", "#f0ad4e", "#5cb85c"])
            ax.set_ylabel("Jumlah Ulasan")
            ax.set_title(f"Kursus: {kursus_dipilih}")
            plt.tight_layout()
            st.pyplot(fig)

        with kanan:
            st.write("**Ringkasan Topik Keluhan (Ulasan Negatif & Netral)**")
            teks_keluhan = df_uji[df_uji["Sentimen"].isin(["negative", "neutral"])]["Clean_Text"].tolist()
            rekap_aspek = cek_aspek_keluhan(teks_keluhan)
            df_aspek = pd.DataFrame(
                list(rekap_aspek.items()),
                columns=["Aspek Pembelajaran", "Jumlah Ulasan Terkait"]
            ).sort_values("Jumlah Ulasan Terkait", ascending=False)
            st.dataframe(df_aspek, use_container_width=True, hide_index=True)

        st.write("**Tabel Hasil Analisis per Ulasan**")
        kolom_tampil = ["CourseId", "Review", "Sentimen", "Confidence", "Tindakan_Agen"]
        if "CourseId" in df_uji.columns:
            st.dataframe(df_uji[kolom_tampil], use_container_width=True)
        else:
            st.dataframe(df_uji[["Review", "Sentimen", "Confidence", "Tindakan_Agen"]], use_container_width=True)

# tab 3: ringkasan metrik dari eksperimen di notebook colab
with tab3:
    st.subheader("Perbandingan Hasil Evaluasi Model (Dataset Coursera 140.320 Ulasan)")
    df_perbandingan = pd.DataFrame({
        "Model": ["TF-IDF + Multinomial Naive Bayes", "Word Embedding + LSTM"],
        "Accuracy": ["80.01%", "87.65%"],
        "Macro-F1": ["0.5297", "0.5819"],
        "Catatan Evaluasi": [
            "Waktu komputasi cepat sebagai baseline, namun kurang optimal menangkap konteks urutan kata.",
            "Performa lebih tinggi karena mampu menangkap urutan kata (sequence) pada teks ulasan."
        ]
    })
    st.table(df_perbandingan)
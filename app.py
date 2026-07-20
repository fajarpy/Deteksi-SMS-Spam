""" Aplikasi Streamlit - Deteksi Spam SMS (Bahasa Indonesia) 
Menggunakan model yang sudah dilatih & disimpan dari notebook
(model_spam_sms.pkl, tfidf_vectorizer.pkl, extra_feature_scaler.pkl)
"""

import re
import string
from functools import lru_cache

import joblib
import numpy as np
import streamlit as st
from scipy.sparse import hstack, csr_matrix

import nltk
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


st.set_page_config(
    page_title="Deteksi Spam SMS",
    page_icon="📩",
    layout="centered",
)


@st.cache_resource
def load_nltk():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)


@st.cache_resource
def load_stemmer_and_stopwords():
    stemmer = StemmerFactory().create_stemmer()
    stopwords_id = set(StopWordRemoverFactory().get_stop_words())
    return stemmer, stopwords_id


@st.cache_resource
def load_artifacts():
    """Muat model, vectorizer, dan scaler hasil training dari notebook."""
    try:
        model = joblib.load('model_spam_sms.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        scaler = joblib.load('extra_feature_scaler.pkl')
        return model, vectorizer, scaler, None
    except FileNotFoundError as e:
        return None, None, None, str(e)


load_nltk()
stemmer, stopwords_id = load_stemmer_and_stopwords()
model, tfidf, scaler, load_error = load_artifacts()

SPAM_KEYWORDS = [
    'gratis', 'klik', 'menang', 'menangkan', 'hadiah', 'pulsa', 'promo',
    'bonus', 'transfer', 'rekening', 'undian', 'berhadiah', 'segera',
    'klaim', 'diskon', 'cashback', 'poin', 'kuota', 'selamat', 'hub',
    'daftar', 'jutaan', 'juta', 'ribu', 'rb', 'aktivasi'
]


@lru_cache(maxsize=None)
def stem_word(word):
    return stemmer.stem(word)


def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_text(text):
    text = clean_text(text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stopwords_id]
    tokens = [t for t in tokens if len(t) > 1]
    tokens = [stem_word(t) for t in tokens]
    return ' '.join(tokens)


def extract_extra_features(text):
    text = str(text)
    length = len(text)
    length_safe = max(length, 1)

    num_digits = len(re.findall(r'\d', text))
    digit_ratio = num_digits / length_safe

    num_upper = sum(1 for c in text if c.isupper())
    upper_ratio = num_upper / length_safe

    num_exclaim = text.count('!')
    num_question = text.count('?')

    has_url = 1 if re.search(r'http\S+|www\S+|\.(com|id|net)\b', text.lower()) else 0
    has_long_number = 1 if re.search(r'\d{5,}', text) else 0

    text_lower = text.lower()
    keyword_count = sum(text_lower.count(k) for k in SPAM_KEYWORDS)

    return [
        length, num_digits, digit_ratio, upper_ratio,
        num_exclaim, num_question, has_url, has_long_number, keyword_count
    ]


def prediksi_sms(pesan: str):
    pesan_bersih = preprocess_text(pesan)
    pesan_tfidf = tfidf.transform([pesan_bersih])

    extra = np.array([extract_extra_features(pesan)])
    extra_scaled = scaler.transform(extra)

    pesan_vect = hstack([pesan_tfidf, csr_matrix(extra_scaled)]).tocsr()
    hasil = model.predict(pesan_vect)[0]

    proba = None
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(pesan_vect)[0][1]

    return hasil, proba


st.title("📩 Deteksi Spam SMS (Bahasa Indonesia)")
st.caption("Klasifikasi SMS Spam vs Ham menggunakan Machine Learning")

if load_error:
    st.error(
        "Model belum ditemukan. Pastikan file `model_spam_sms.pkl`, "
        "`tfidf_vectorizer.pkl`, dan `extra_feature_scaler.pkl` ada di folder yang sama "
        "dengan `app.py` (hasil export dari notebook training)."
    )
    st.stop()

with st.sidebar:
    st.header("💁🏻‍♂️Tentang Aplikasi")
    st.write(
        "Aplikasi ini mengklasifikasikan pesan SMS sebagai **SPAM** atau **HAM** "
        "(bukan spam) menggunakan model yang dilatih dengan TF-IDF + fitur "
        "tambahan (angka, tautan, huruf kapital, kata pemicu spam)."
    )
    st.markdown("**Contoh pesan spam:**")
    st.code("Selamat! Anda memenangkan hadiah 100 juta rupiah, klik link berikut untuk klaim sekarang!", language=None)
    st.markdown("**Contoh pesan ham:**")
    st.code("Halo, besok kita jadi meeting jam 9 pagi ya di kampus", language=None)

pesan = st.text_area(
    "Masukkan pesan SMS yang ingin diperiksa:",
    height=120,
    placeholder="Contoh: Tri berBAGI bonus PULSA di bulan penuh berkah, klik link ini sekarang!"
)

col1, col2 = st.columns([1, 4])
with col1:
    cek = st.button("🔍Cek Pesan", type="primary", use_container_width=True)

if cek:
    if not pesan.strip():
        st.warning("Pesan tidak boleh kosong.")
    else:
        with st.spinner("Menganalisis pesan..."):
            hasil, proba = prediksi_sms(pesan)

        if hasil == 1:
            st.error("🚨 **SPAM**")
        else:
            st.success("✅ **HAM (Bukan Spam)**")

        if proba is not None:
            spam_conf = proba if hasil == 1 else 1 - proba
            st.metric("Tingkat keyakinan model", f"{spam_conf:.1%}")
            st.progress(float(proba))
            st.caption(f"Probabilitas spam: {proba:.1%} | Probabilitas ham: {1 - proba:.1%}")

st.divider()
st.caption("Dibuat sebagai bagian dari Project Akhir mata kuliah Natural Language Processing (NLP).")
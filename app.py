import sys
import os

# ──────────────────────────────────────────────
# 1. إعداد مسارات المكتبات الخارجية
# ──────────────────────────────────────────────
sys.path.extend([
    r'C:\libs',
    r'C:\libs\bin',
    r'C:\libs\sklearn',
    r'C:\libs\scikit_learn.libs'
])

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pickle

# ──────────────────────────────────────────────
# 2. إعداد الصفحة
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Plant AI | نظام تصنيف النباتات",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ──────────────────────────────────────────────
# 3. CSS احترافي مع صور أشجار SVG في الخلفية
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700;900&family=Space+Mono:wght@400;700&display=swap');

    :root {
        --green-dark:  #14532d;
        --green-mid:   #16a34a;
        --green-light: #22c55e;
        --green-pale:  #dcfce7;
        --bg-soft:     #f0fdf4;
        --text-dark:   #052e16;
        --text-muted:  #6b7280;
        --border:      #bbf7d0;
        --shadow:      0 8px 32px rgba(21,128,61,0.10);
    }

    * { box-sizing: border-box; }
    html, body { font-family: 'Cairo', sans-serif; }

    /* ── خلفية مع أشجار SVG في الزوايا ── */
    .stApp {
        background-color: var(--bg-soft);
        background-image:
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='290' viewBox='0 0 200 290'%3E%3Cellipse cx='100' cy='115' rx='78' ry='92' fill='%2316a34a' opacity='0.13'/%3E%3Cellipse cx='100' cy='82' rx='60' ry='72' fill='%2314532d' opacity='0.10'/%3E%3Cellipse cx='72' cy='140' rx='50' ry='60' fill='%2322c55e' opacity='0.09'/%3E%3Cellipse cx='128' cy='134' rx='44' ry='54' fill='%2316a34a' opacity='0.09'/%3E%3Crect x='91' y='190' width='18' height='82' rx='6' fill='%2392400e' opacity='0.18'/%3E%3C/svg%3E"),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='150' height='220' viewBox='0 0 150 220'%3E%3Cellipse cx='75' cy='90' rx='62' ry='74' fill='%2315803d' opacity='0.12'/%3E%3Cellipse cx='75' cy='64' rx='48' ry='58' fill='%2314532d' opacity='0.09'/%3E%3Cellipse cx='52' cy='112' rx='40' ry='48' fill='%2322c55e' opacity='0.09'/%3E%3Cellipse cx='100' cy='106' rx='36' ry='44' fill='%2316a34a' opacity='0.08'/%3E%3Crect x='67' y='148' width='16' height='60' rx='5' fill='%2392400e' opacity='0.16'/%3E%3C/svg%3E"),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='180' viewBox='0 0 120 180'%3E%3Cellipse cx='60' cy='74' rx='50' ry='60' fill='%2316a34a' opacity='0.11'/%3E%3Cellipse cx='60' cy='52' rx='38' ry='46' fill='%2314532d' opacity='0.08'/%3E%3Cellipse cx='42' cy='92' rx='32' ry='38' fill='%2322c55e' opacity='0.08'/%3E%3Crect x='53' y='118' width='14' height='50' rx='4' fill='%2392400e' opacity='0.14'/%3E%3C/svg%3E"),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='170' height='250' viewBox='0 0 170 250'%3E%3Cellipse cx='85' cy='104' rx='70' ry='82' fill='%2315803d' opacity='0.12'/%3E%3Cellipse cx='85' cy='74' rx='54' ry='64' fill='%2314532d' opacity='0.09'/%3E%3Cellipse cx='60' cy='128' rx='44' ry='54' fill='%2322c55e' opacity='0.09'/%3E%3Cellipse cx='112' cy='122' rx='40' ry='48' fill='%2316a34a' opacity='0.08'/%3E%3Crect x='77' y='170' width='16' height='66' rx='5' fill='%2392400e' opacity='0.16'/%3E%3C/svg%3E");

        background-repeat: no-repeat, no-repeat, no-repeat, no-repeat;
        background-position:
            right 10px bottom 10px,
            left  20px bottom 30px,
            right 30px top  70px,
            left  5px  top  60px;
        background-size: 200px, 150px, 120px, 170px;
    }

    /* ── إخفاء عناصر Streamlit الافتراضية ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding: 2rem 3rem !important; max-width: 1100px; }

    /* ── هيدر ── */
    .hero-header {
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 2.5rem 0 1.5rem;
    }

    .hero-badge {
        background: var(--green-pale);
        border: 1px solid var(--green-light);
        color: var(--green-dark);
        font-family: 'Space Mono', monospace;
        font-size: 11px;
        letter-spacing: 3px;
        text-transform: uppercase;
        padding: 6px 18px;
        border-radius: 100px;
        margin-bottom: 1.2rem;
    }

    .hero-title {
        font-size: clamp(32px, 4.5vw, 54px);
        font-weight: 900;
        text-align: center;
        color: var(--green-dark);
        line-height: 1.2;
        margin-bottom: 0.8rem;
    }

    .hero-subtitle {
        font-size: 16px;
        color: var(--text-muted);
        text-align: center;
        font-weight: 300;
    }

    .divider {
        width: 100%;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--border), var(--green-light), var(--border), transparent);
        margin: 1.8rem 0;
    }

    /* ── البطاقات ── */
    .panel {
        background: rgba(255, 255, 255, 0.90);
        backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 1.8rem;
        box-shadow: var(--shadow);
        position: relative;
        overflow: hidden;
    }

    .panel::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--green-dark), var(--green-light), var(--green-dark));
    }

    .panel-title {
        font-size: 13px;
        font-family: 'Space Mono', monospace;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--green-mid);
        margin-bottom: 1.2rem;
    }

    /* ── رفع الملف ── */
    .stFileUploader > div > div {
        background: var(--bg-soft) !important;
        border: 2px dashed var(--border) !important;
        border-radius: 14px !important;
    }
    .stFileUploader > div > div:hover { border-color: var(--green-light) !important; }
    .stFileUploader button {
        background: var(--green-mid) !important;
        color: #fff !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
    }

    .stImage img {
        border-radius: 14px !important;
        border: 1px solid var(--border) !important;
    }

    /* ── بطاقة النتائج ── */
    .result-card {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        border: 1.5px solid var(--green-light);
        border-radius: 18px;
        padding: 1.8rem;
        box-shadow: 0 4px 20px rgba(34,197,94,0.12);
        animation: fadeInUp 0.45s ease forwards;
    }

    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(16px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .result-row {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 12px 0;
        border-bottom: 1px solid var(--border);
    }
    .result-row:last-child { border-bottom: none; }

    .result-icon {
        font-size: 26px;
        width: 48px; height: 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #fff;
        border-radius: 12px;
        border: 1px solid var(--border);
        flex-shrink: 0;
    }

    .result-label {
        font-size: 11px;
        font-family: 'Space Mono', monospace;
        color: var(--text-muted);
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 3px;
    }

    .result-value {
        font-size: 20px;
        font-weight: 700;
        color: var(--green-dark);
    }

    /* ── حالة الانتظار ── */
    .idle-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 3.5rem 1.5rem;
        color: var(--text-muted);
        text-align: center;
        gap: 0.8rem;
    }
    .idle-icon { font-size: 44px; opacity: 0.35; }
    .idle-text  { font-size: 14px; line-height: 1.8; }

    /* ── تذييل ── */
    .footer {
        text-align: center;
        color: var(--text-muted);
        font-size: 12px;
        font-family: 'Space Mono', monospace;
        padding: 1.5rem 0 0.5rem;
        letter-spacing: 0.5px;
    }
    .footer span { color: var(--green-mid); font-weight: 700; }

    /* ── Spinner ── */
    .stSpinner > div { border-top-color: var(--green-mid) !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# 4. هيدر الصفحة
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">🌿 Plant Intelligence System v1.0</div>
    <div class="hero-title">أنواع الأشجار واكتشاف الأمراض</div>
    <div class="hero-subtitle">نظام ذكاء اصطناعي متقدم لتصنيف النباتات والتشخيص الفوري للأمراض</div>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# 5. تحميل النموذج والتسميات
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_assets():
    """تحميل النموذج وملفات التسميات مرة واحدة فقط."""
    model      = tf.keras.models.load_model("plant_model.keras")
    with open("le_tree.pkl",    "rb") as f: le_tree    = pickle.load(f)
    with open("le_disease.pkl", "rb") as f: le_disease = pickle.load(f)
    return model, le_tree, le_disease


# ──────────────────────────────────────────────
# 6. الواجهة الرئيسية
# ──────────────────────────────────────────────
try:
    model, le_tree, le_disease = load_assets()

    col1, col2 = st.columns([1, 1], gap="large")

    # ── العمود الأيسر: رفع الصورة ──
    with col1:
        st.markdown('<div class="panel"><div class="panel-title">📤 &nbsp; رفع الصورة</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "اختر صورة بصيغة JPG أو PNG",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="الصورة المُحلَّلة", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ── العمود الأيمن: نتائج التحليل ──
    with col2:
        st.markdown('<div class="panel"><div class="panel-title">🧠 &nbsp; نتائج التحليل</div>', unsafe_allow_html=True)

        if uploaded_file:
            with st.spinner("جاري تحليل الصورة..."):
                img_resized = image.resize((128, 128))
                img_array   = np.array(img_resized, dtype=np.float32) / 255.0
                img_array   = np.expand_dims(img_array, axis=0)

                predictions  = model.predict(img_array, verbose=0)
                idx_tree     = int(np.argmax(predictions[0]))
                idx_disease  = int(np.argmax(predictions[1]))

                tree_name    = le_tree.inverse_transform([idx_tree])[0]
                disease_name = le_disease.inverse_transform([idx_disease])[0]

                conf_tree    = float(np.max(predictions[0])) * 100
                conf_disease = float(np.max(predictions[1])) * 100

            # ✅ بدون st.balloons() — تم الحذف نهائياً
            st.markdown(f"""
            <div class="result-card">
                <div class="result-row">
                    <div class="result-icon">🌳</div>
                    <div>
                        <div class="result-label">نوع الشجرة</div>
                        <div class="result-value">{tree_name}</div>
                    </div>
                </div>
                <div class="result-row">
                    <div class="result-icon">🔬</div>
                    <div>
                        <div class="result-label">حالة المرض</div>
                        <div class="result-value">{disease_name}</div>
                    </div>
                </div>
                <div class="result-row">
                    <div class="result-icon">📊</div>
                    <div>
                        <div class="result-label">دقة التصنيف</div>
                        <div class="result-value">{conf_tree:.1f}% &nbsp;|&nbsp; {conf_disease:.1f}%</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="idle-state">
                <div class="idle-icon">🌿</div>
                <div class="idle-text">
                    ارفع صورة ورقة نبات من العمود المجاور<br>
                    وسيقوم النظام بالتشخيص فوراً
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

except Exception as e:
    st.error(f"خطأ في تحميل النظام: {e}")
    st.caption("تأكد من وجود ملفات: plant_model.keras | le_tree.pkl | le_disease.pkl")


# ──────────────────────────────────────────────
# 7. تذييل الصفحة
# ──────────────────────────────────────────────
st.markdown("""
<div class="divider"></div>
<div class="footer">
    مشروع تخرج &nbsp;·&nbsp; ماستر 1 &nbsp;·&nbsp;
    <span>جامعة قاصدي مرباح ورقلة</span> &nbsp;·&nbsp; 2026
</div>
""", unsafe_allow_html=True)

import html
import io
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

# ==============================================================================
# CẤU HÌNH TRANG & HÀM RENDER HTML AN TOÀN TUYỆT ĐỐI (v6.0 ULTIMATE)
# ==============================================================================
st.set_page_config(
    page_title="Medical ABSA — XAI Studio v6 | Ngô Gia Bảo (2026IE46)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_html(markup: str) -> None:
    """Loại bỏ hoàn toàn khoảng trắng đầu dòng để Streamlit không bao giờ hiểu nhầm HTML thành code block."""
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root { color-scheme: light !important; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.92) !important;
    backdrop-filter: blur(10px) !important;
    border-bottom: 1px solid #E2E8F0 !important;
    height: 3.1rem !important;
}
[data-testid="stHeader"] *, [data-testid="stToolbar"] svg {
    color: #334155 !important;
    fill: #334155 !important;
}
.block-container {
    padding-top: 3.6rem !important;
    padding-bottom: 3.2rem !important;
    max-width: 1260px !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #1E293B !important;
}
.sb-brand {
    background: linear-gradient(135deg, #0B1F3A 0%, #004E92 100%);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 16px;
    box-shadow: 0 4px 14px rgba(11, 31, 58, 0.14);
}
.sb-brand-title { font-size: 15.5px; font-weight: 800; color: #FFFFFF !important; letter-spacing: -0.2px; margin: 0; }
.sb-brand-sub { font-size: 11.5px; color: #BAE6FD !important; margin-top: 3px; font-weight: 500; }
.sb-section-lbl { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px; color: #64748B !important; margin: 14px 0 6px 0; }
.sb-info-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; margin-top: 10px; }
.sb-info-row { display: flex; justify-content: space-between; align-items: center; padding: 5.5px 0; border-bottom: 1px dashed #E2E8F0; font-size: 12.2px; color: #475569 !important; }
.sb-info-row:last-child { border-bottom: none; padding-bottom: 0; }
.sb-info-val { font-weight: 600; color: #0F172A !important; }
.sb-code-pill { background: #EFF6FF !important; color: #1D4ED8 !important; border: 1px solid #BFDBFE; padding: 1px 7px; border-radius: 5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; font-weight: 600; }

/* WIDGETS LIGHT-MODE HARDENING */
code { background-color: #EFF6FF !important; color: #1D4ED8 !important; border: 1px solid #DBEAFE !important; padding: 2px 6px !important; border-radius: 5px !important; font-size: 0.85em !important; }
[data-baseweb="select"] > div { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #CBD5E1 !important; border-radius: 10px !important; min-height: 42px !important; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important; }
[data-baseweb="select"] > div:hover { border-color: #0284C7 !important; }
[data-baseweb="select"] * { color: #0F172A !important; background-color: transparent !important; }
[data-baseweb="select"] svg { fill: #475569 !important; }
[data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #E2E8F0 !important; border-radius: 10px !important; }
li[role="option"] { background-color: #FFFFFF !important; color: #0F172A !important; }
li[role="option"]:hover, li[role="option"][aria-selected="true"] { background-color: #EFF6FF !important; color: #0056B3 !important; }
textarea, input[type="text"] { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #CBD5E1 !important; border-radius: 10px !important; font-size: 14px !important; line-height: 1.6 !important; }
textarea:focus, input[type="text"]:focus { border-color: #0284C7 !important; box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.14) !important; }
[data-testid="stExpander"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 10px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #0F172A !important; font-weight: 600 !important; }

/* BUTTONS */
.stButton > button[kind="primary"], .stDownloadButton > button {
    background: linear-gradient(135deg, #0056B3 0%, #0284C7 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.58rem 1.4rem !important;
    font-weight: 600 !important;
    font-size: 13.8px !important;
    box-shadow: 0 4px 12px rgba(2, 132, 199, 0.26) !important;
    transition: all 0.16s ease !important;
}
.stButton > button[kind="primary"] *, .stDownloadButton > button * { color: #FFFFFF !important; }
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #004494 0%, #0369A1 100%) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:not([kind="primary"]) {
    background-color: #FFFFFF !important;
    color: #0056B3 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    padding: 0.54rem 1.0rem !important;
    font-weight: 600 !important;
    font-size: 13.2px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}
.stButton > button:not([kind="primary"]) * { color: #0056B3 !important; }
.stButton > button:not([kind="primary"]):hover { background-color: #EFF6FF !important; border-color: #0284C7 !important; }

/* HERO BANNER */
.hero-card {
    background: linear-gradient(125deg, #0B1F3A 0%, #004E92 55%, #0284C7 100%);
    padding: 24px 28px;
    border-radius: 16px;
    box-shadow: 0 10px 28px rgba(11, 31, 58, 0.16);
    margin-bottom: 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
}
.hero-left { flex: 1 1 540px; }
.hero-badge { display: inline-flex; align-items: center; gap: 6px; background: rgba(255, 217, 84, 0.16); color: #FDE047 !important; border: 1px solid rgba(253, 224, 71, 0.38); padding: 4px 12px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.6px; margin-bottom: 10px; }
.hero-title { font-size: 24px; font-weight: 800; color: #FFFFFF !important; line-height: 1.28; letter-spacing: -0.3px; margin: 0 0 8px 0; }
.hero-sub { font-size: 13.5px; color: #E0F2FE !important; margin: 0; line-height: 1.5; }
.hero-sub b { color: #FFFFFF !important; }
.hero-stats { display: flex; flex-wrap: wrap; gap: 10px; }
.hero-stat-pill { background: rgba(255, 255, 255, 0.12); border: 1px solid rgba(255, 255, 255, 0.22); backdrop-filter: blur(6px); border-radius: 12px; padding: 10px 14px; min-width: 116px; }
.hero-stat-lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.5px; color: #BAE6FD !important; font-weight: 600; }
.hero-stat-val { font-size: 16px; font-weight: 800; color: #FFFFFF !important; margin-top: 2px; }

/* TABS */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #FFFFFF; padding: 5px; border-radius: 12px; border: 1px solid #E2E8F0; margin-bottom: 16px; }
.stTabs [data-baseweb="tab"] { color: #475569 !important; font-weight: 600 !important; font-size: 13.4px !important; padding: 9px 16px !important; border-radius: 8px !important; border: none !important; }
.stTabs [data-baseweb="tab"] p { color: inherit !important; font-weight: 600 !important; }
.stTabs [aria-selected="true"] { background-color: #EFF6FF !important; color: #0056B3 !important; }
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }

/* STEPPER & NOTES */
.flow-strip { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 11px 18px; margin-bottom: 12px; font-size: 13px; color: #334155 !important; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03); }
.flow-step { display: flex; align-items: center; gap: 9px; }
.flow-num { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%; background: #0056B3; color: #FFFFFF !important; font-weight: 700; font-size: 12px; flex-shrink: 0; }
.flow-arrow { color: #94A3B8 !important; font-weight: 700; }
.mode-note { background: #F0F9FF; border: 1px solid #BAE6FD; border-left: 4px solid #0284C7; border-radius: 10px; padding: 10px 15px; font-size: 12.6px; color: #0C4A6E !important; margin-bottom: 14px; line-height: 1.55; }
.mode-note b { color: #075985 !important; }

/* MULTI-ASPECT STRIP (3 KHÍA CẠNH ĐỒNG THỜI) */
.multi-aspect-wrap { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 16px 18px; margin-top: 14px; margin-bottom: 14px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); }
.ma-header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.ma-title { font-size: 14.5px; font-weight: 700; color: #0F172A !important; }
.ma-sub { font-size: 12px; color: #64748B !important; }
.ma-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 820px) { .ma-grid { grid-template-columns: 1fr; } }
.ma-card { border: 1px solid #E2E8F0; border-radius: 11px; padding: 12px 14px; background: #F8FAFC; }
.ma-card-active { border: 2px solid #0284C7; background: #F0F9FF; }
.ma-name { font-size: 12.2px; font-weight: 700; color: #334155 !important; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.ma-active-tag { font-size: 10px; background: #0284C7; color: #FFFFFF !important; padding: 1px 7px; border-radius: 999px; font-weight: 700; }
.ma-val-row { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }
.ma-lbl { font-size: 16px; font-weight: 800; }
.ma-pct { font-size: 12.5px; font-weight: 700; color: #475569 !important; }

/* KPI & EVIDENCE CARDS */
.result-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); height: 100%; }
.card-title { font-size: 11.2px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.55px; color: #64748B !important; margin-bottom: 8px; }
.card-value { font-size: 22px; font-weight: 800; letter-spacing: -0.3px; margin: 0; }
.card-sub { font-size: 12.8px; color: #475569 !important; margin-top: 8px; line-height: 1.5; }
.conf-track { width: 100%; height: 7px; background: #F1F5F9; border-radius: 999px; overflow: hidden; margin-top: 8px; }
.conf-fill { height: 100%; border-radius: 999px; }
.status-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; margin-top: 8px; }
.pill-keep { background: #F1F5F9; color: #475569 !important; border: 1px solid #E2E8F0; }
.pill-fix { background: #FEF3C7; color: #B45309 !important; border: 1px solid #FDE68A; }

.gt-banner { background: #FFFFFF; border: 1px solid #CBD5E1; border-left: 4px solid #0284C7; border-radius: 12px; padding: 12px 16px; margin-bottom: 14px; font-size: 13.2px; color: #0F172A !important; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03); }
.gt-badge-ok { background: #DCFCE7; color: #166534 !important; border: 1px solid #BBF7D0; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.gt-badge-miss { background: #FEF3C7; color: #92400E !important; border: 1px solid #FDE68A; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }

.evidence-box { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); }
.evidence-title { font-size: 14.5px; font-weight: 700; color: #0F172A !important; margin-bottom: 10px; }
.evidence-sub-lbl { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: #64748B !important; margin-bottom: 6px; }
.evidence-text { font-size: 14.2px; line-height: 1.8; color: #0F172A !important; background: #F8FAFC; padding: 12px 16px; border-radius: 10px; border: 1px solid #E2E8F0; }
.evidence-vn-box { margin-top: 10px; background: #F0F9FF; border: 1px solid #BAE6FD; border-radius: 10px; padding: 12px 16px; font-size: 13.2px; color: #1E293B !important; line-height: 1.65; }
.vn-trans { color: #0F172A !important; margin-bottom: 7px; padding-bottom: 7px; border-bottom: 1px dashed #BAE6FD; }
.vn-gloss-grid { display: flex; flex-wrap: wrap; gap: 8px 16px; margin-top: 5px; font-size: 12.6px; }
.neg-note { margin-top: 9px; padding: 8px 12px; background: #FFFBEB; border-left: 3px solid #D97706; border-radius: 6px; font-size: 12.4px; color: #78350F !important; }
.tok-pos { background: #DCFCE7; color: #166534 !important; padding: 2px 6px; border-radius: 5px; font-weight: 600; }
.tok-neg { background: #FEE2E2; color: #991B1B !important; padding: 2px 6px; border-radius: 5px; font-weight: 600; }
.tok-negation { background: #FEF3C7; color: #92400E !important; padding: 2px 6px; border-radius: 5px; font-weight: 600; }
.tok-asp { border-bottom: 2px solid #0284C7; padding-bottom: 1px; font-weight: 600; }
.legend-row { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 11px; padding-top: 10px; border-top: 1px solid #F1F5F9; font-size: 12.2px; color: #475569 !important; }

/* XAI PANELS */
[data-testid="stVerticalBlockBorderWrapper"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 14px !important; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important; }
.panel-heading { font-size: 15.5px; font-weight: 700; color: #0F172A !important; margin: 0 0 4px 0; }
.panel-caption { font-size: 12.6px; color: #64748B !important; margin: 0 0 12px 0; }
.rule-step { background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 3.5px solid #0284C7; border-radius: 8px; padding: 9px 13px; margin-bottom: 8px; font-size: 13px; color: #1E293B !important; line-height: 1.5; }
.rule-code { display: inline-block; background: #EFF6FF; color: #1D4ED8 !important; border: 1px solid #DBEAFE; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.2px; padding: 1px 6px; border-radius: 4px; margin-left: 6px; font-weight: 600; }
.rule-leaf { border-radius: 10px; padding: 11px 15px; font-size: 13.6px; font-weight: 700; margin-top: 8px; margin-bottom: 14px; }
.prob-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; margin-top: 6px; }
.prob-row { margin-bottom: 10px; }
.prob-row:last-child { margin-bottom: 0; }
.prob-head { display: flex; justify-content: space-between; font-size: 12.4px; font-weight: 600; color: #334155 !important; margin-bottom: 4px; }
.prob-bars { display: flex; flex-direction: column; gap: 4px; }
.prob-bar-line { display: flex; align-items: center; gap: 8px; font-size: 11px; color: #64748B !important; }
.prob-bar-track { flex: 1; height: 7px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
.prob-bar-fill { height: 100%; border-radius: 999px; }
.arch-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px; padding: 18px 20px; height: 100%; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03); }
.arch-step-badge { display: inline-block; background: #EFF6FF; color: #0056B3 !important; border: 1px solid #BFDBFE; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-bottom: 8px; }
.arch-title { font-size: 15px; font-weight: 700; color: #0F172A !important; margin-bottom: 6px; }
.arch-body { font-size: 13px; color: #475569 !important; line-height: 1.6; }

#MainMenu, footer { visibility: hidden; }
</style>
""")

# ==============================================================================
# THAM SỐ & TỪ ĐIỂN ĐỒNG BỘ 100% VỚI NOTEBOOK COLAB
# ==============================================================================
RANDOM_STATE = 42
FEATURE_COLS = [
    "v_llm", "pos_cnt", "neg_cnt", "diff_cnt",
    "v_neg", "v_asp", "len", "excl_cnt", "upper_cnt"
]
FEATURE_SHORT_VN = {
    "v_llm": "Nhãn sơ bộ GĐ1 (v_llm)",
    "pos_cnt": "Số từ tích cực (pos_cnt)",
    "neg_cnt": "Từ tiêu cực / triệu chứng (neg_cnt)",
    "diff_cnt": "Hiệu Tích cực − Tiêu cực (diff_cnt)",
    "v_neg": "Có từ phủ định (v_neg)",
    "v_asp": "Từ khóa đúng khía cạnh (v_asp)",
    "len": "Độ dài câu (len)",
    "excl_cnt": "Số dấu chấm than (excl_cnt)",
    "upper_cnt": "Từ viết hoa nhấn mạnh (upper_cnt)",
}
LABEL_MAP = {-1: "Tiêu cực (−1)", 0: "Trung tính (0)", 1: "Tích cực (+1)"}
LABEL_COLOR = {-1: "#DC2626", 0: "#D97706", 1: "#16A34A"}
LABEL_BG = {-1: "#FEE2E2", 0: "#FEF3C7", 1: "#DCFCE7"}

POS_WORDS = {
    "good", "great", "excellent", "effective", "worked", "works", "helped", "helpful",
    "relief", "better", "best", "amazing", "wonderful", "easy", "cleared", "improved",
    "recommend", "happy", "love", "saved", "fast", "miracle", "comfortable", "fine",
}
NEG_WORDS = {
    "bad", "worse", "worst", "terrible", "horrible", "awful", "ineffective", "pain",
    "nausea", "headache", "dizzy", "dizziness", "rash", "tired", "fatigue", "insomnia",
    "anxiety", "depressed", "vomiting", "diarrhea", "swelling", "bleeding", "severe",
    "stopped", "quit", "hate", "useless", "sick", "burn", "burning", "cramp", "cramps",
}
NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "nothing",
    "didn't", "don't", "doesn't", "cannot", "can't", "won't", "without"
}
ASPECT_KEYWORDS = {
    "side_effects": {
        "side", "effect", "effects", "nausea", "headache", "dizzy", "rash",
        "fatigue", "insomnia", "pain", "stomach", "weight"
    },
    "effectiveness": {
        "effective", "work", "worked", "works", "relief", "helped", "cure",
        "symptom", "symptoms", "control", "lowered"
    },
    "ease_of_use": {
        "easy", "hard", "swallow", "pill", "tablet", "dose", "dosage",
        "apply", "cream", "injection", "once", "twice", "daily"
    },
}

WORD_GLOSS_VN = {
    # Từ tích cực
    "good": "tốt", "great": "tuyệt vời", "excellent": "xuất sắc", "effective": "hiệu quả",
    "worked": "đã có tác dụng", "works": "có tác dụng", "helped": "đã giúp ích",
    "helpful": "hữu ích", "relief": "giảm nhẹ / dễ chịu", "better": "tốt hơn",
    "best": "tốt nhất", "amazing": "tuyệt diệu", "wonderful": "rất tốt", "easy": "dễ dàng",
    "cleared": "đã hết triệu chứng", "improved": "cải thiện", "recommend": "khuyên dùng",
    "happy": "hài lòng", "love": "rất thích", "saved": "cứu nguy", "fast": "nhanh chóng",
    "miracle": "kỳ diệu", "comfortable": "thoải mái", "fine": "ổn",
    # Từ tiêu cực / triệu chứng
    "bad": "tệ", "worse": "tệ hơn", "worst": "tệ nhất", "terrible": "tệ hại",
    "horrible": "kinh khủng", "awful": "rất tệ", "ineffective": "không hiệu quả",
    "pain": "đau đớn", "nausea": "buồn nôn", "headache": "đau đầu",
    "dizzy": "chóng mặt", "dizziness": "chóng mặt", "rash": "phát ban",
    "tired": "mệt mỏi", "fatigue": "mệt mỏi", "insomnia": "mất ngủ",
    "anxiety": "lo âu", "depressed": "trầm cảm", "vomiting": "nôn mửa",
    "diarrhea": "tiêu chảy", "swelling": "sưng phù", "bleeding": "chảy máu",
    "severe": "nghiêm trọng", "stopped": "đã ngừng dùng", "quit": "bỏ thuốc",
    "hate": "ghét", "useless": "vô tác dụng", "sick": "ốm / buồn nôn",
    "burn": "nóng rát", "burning": "nóng rát", "cramp": "chuột rút / đau quặn",
    "cramps": "đau quặn",
    # Từ phủ định
    "not": "không", "no": "không có", "never": "không bao giờ", "neither": "cũng không",
    "nor": "cũng không", "nothing": "không gì cả", "didn't": "đã không",
    "don't": "không", "doesn't": "không", "cannot": "không thể", "can't": "không thể",
    "won't": "sẽ không", "without": "không có",
    # Từ khóa khía cạnh bổ sung
    "side": "tác dụng phụ", "effect": "tác dụng", "effects": "tác dụng",
    "stomach": "dạ dày", "weight": "cân nặng", "work": "tác dụng", "cure": "chữa khỏi",
    "symptom": "triệu chứng", "symptoms": "các triệu chứng", "control": "kiểm soát",
    "lowered": "hạ / giảm chỉ số", "hard": "khó", "swallow": "nuốt",
    "pill": "viên thuốc", "tablet": "viên nén", "dose": "liều dùng",
    "dosage": "liều lượng", "apply": "bôi / sử dụng", "cream": "kem bôi",
    "injection": "tiêm", "once": "một lần", "twice": "hai lần", "daily": "hằng ngày",
}


# ==============================================================================
# HỖ TRỢ NHẬP SONG NGỮ (TIẾNG VIỆT <-> TIẾNG ANH LÂM SÀNG CHUẨN WEBMD)
# ==============================================================================
VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)

# Bảng ánh xạ cụm từ lâm sàng Việt -> Anh (ưu tiên cụm dài trước)
VI_TO_EN_PHRASES = [
    ("không có tác dụng phụ", "no side effects"),
    ("không bị tác dụng phụ", "no side effects"),
    ("không gây tác dụng phụ", "no side effects"),
    ("không tác dụng phụ", "no side effects"),
    ("ít tác dụng phụ", "no severe side effects"),
    ("tác dụng phụ nghiêm trọng", "severe side effects"),
    ("tác dụng phụ nặng", "severe side effects"),
    ("tác dụng phụ", "side effects"),
    ("rất khó chịu", "very uncomfortable awful bad"),
    ("khó chịu", "uncomfortable discomfort bad"),
    ("rất dễ chịu", "very comfortable great"),
    ("dễ chịu", "comfortable good"),
    ("khó thở", "breathing problem severe bad"),
    ("mẩn ngứa", "itching rash"),
    ("ngứa ngáy", "itching rash"),
    ("ngứa", "itching rash"),
    ("khô miệng", "dry mouth side effect"),
    ("tim đập nhanh", "rapid heartbeat severe"),
    ("run tay", "tremor side effect"),
    ("sốt cao", "high fever severe"),
    ("sốt", "fever"),
    ("chán ăn", "loss of appetite bad"),
    ("đắng miệng", "bitter taste uncomfortable"),
    ("quá tốt", "very good great"),
    ("cực kỳ tốt", "excellent great"),
    ("rất ổn", "very good fine"),
    ("rất thích", "love great"),
    ("không gây buồn nôn", "no nausea"),
    ("không bị buồn nôn", "no nausea"),
    ("hết buồn nôn", "no nausea"),
    ("không còn đau", "no pain relief"),
    ("hết đau đầu", "no headache relief"),
    ("không đau đầu", "no headache"),
    ("không bị chóng mặt", "no dizziness"),
    ("không gây chóng mặt", "no dizziness"),
    ("không có tác dụng", "not effective failed"),
    ("không hiệu quả", "not effective failed"),
    ("kém hiệu quả", "ineffective poor"),
    ("hiệu quả rất tốt", "very effective great worked"),
    ("rất hiệu quả", "very effective worked great"),
    ("hiệu quả tốt", "effective good worked"),
    ("hiệu quả cao", "very effective excellent"),
    ("rất tốt", "very good great"),
    ("rất hài lòng", "very happy satisfied great"),
    ("không hài lòng", "not happy disappointed"),
    ("tuyệt vời", "wonderful amazing great"),
    ("rất dễ uống", "very easy to swallow"),
    ("rất dễ dùng", "very easy to use"),
    ("dễ uống", "easy to swallow"),
    ("dễ sử dụng", "easy to use"),
    ("dễ dùng", "easy to use"),
    ("khó nuốt", "hard to swallow difficult"),
    ("hơi khó nuốt", "hard to swallow"),
    ("khó uống", "hard to take difficult"),
    ("khó dùng", "hard to use difficult"),
    ("thuốc giảm đau", "pain medication"),
    ("giảm đau nhanh", "fast pain relief worked"),
    ("giảm đau tốt", "good pain relief worked"),
    ("giảm đau", "pain relief"),
    ("giảm triệu chứng", "symptom relief improved"),
    ("cải thiện rõ rệt", "improved greatly effective"),
    ("cải thiện", "improved better"),
    ("khỏi hẳn", "cleared cured great"),
    ("đỡ nhiều", "much better relief"),
    ("đỡ hẳn", "much better relief"),
    ("rất khuyên dùng", "highly recommend great"),
    ("khuyên dùng", "recommend"),
    ("đáng dùng", "recommend good"),
    ("ngừng dùng", "stopped"),
    ("ngưng dùng", "stopped"),
    ("bỏ thuốc", "stopped"),
    ("phải dừng", "had to stop stopped"),
    ("buồn nôn", "nausea"),
    ("nôn mửa", "vomiting"),
    ("chóng mặt", "dizziness dizzy"),
    ("hoa mắt", "dizzy"),
    ("đau đầu dữ dội", "severe headache terrible"),
    ("đau đầu", "headache"),
    ("đau bụng", "stomach pain"),
    ("đau dạ dày", "stomach pain"),
    ("tăng cân", "weight gain"),
    ("mất ngủ", "insomnia"),
    ("buồn ngủ", "drowsy fatigue"),
    ("mệt mỏi", "fatigue tired"),
    ("phát ban", "rash"),
    ("nổi mẩn", "rash"),
    ("dị ứng", "allergic rash"),
    ("tiêu chảy", "diarrhea"),
    ("táo bón", "constipation"),
    ("lo âu", "anxiety"),
    ("lo lắng", "anxiety"),
    ("trầm cảm", "depression"),
    ("căng thẳng", "stress"),
    ("đau nhức", "pain"),
    ("đau", "pain"),
    ("nặng", "severe"),
    ("dữ dội", "severe terrible"),
    ("kinh khủng", "horrible terrible"),
    ("khủng khiếp", "horrible awful"),
    ("tồi tệ", "terrible awful"),
    ("quá tệ", "terrible worst"),
    ("rất tệ", "very bad terrible"),
    ("tệ", "bad poor"),
    ("tệ hơn", "worse"),
    ("hại", "harmful bad"),
    ("thất vọng", "disappointed"),
    ("bình thường", "fine okay"),
    ("tạm ổn", "fine okay"),
    ("ổn", "fine good"),
    ("tốt", "good"),
    ("hiệu quả", "effective worked"),
    ("hài lòng", "happy satisfied"),
    ("thoải mái", "comfortable"),
    ("nhanh chóng", "fast"),
    ("nhanh", "fast"),
    ("chậm", "slow"),
    ("giúp ích", "helpful helped"),
    ("giúp", "helped"),
    ("không bao giờ", "never"),
    ("chẳng", "not"),
    ("chưa", "not"),
    ("không", "not"),
    ("nhưng", "but"),
    ("tuy nhiên", "however"),
    ("và", "and"),
    ("thuốc", "medication pill"),
    ("viên thuốc", "pill tablet"),
    ("viên", "pill"),
    ("liều", "dose"),
    ("uống", "take"),
    ("bệnh nhân", "patient"),
]
VI_TO_EN_PHRASES.sort(key=lambda x: len(x[0]), reverse=True)

VI_POS_PHRASES = [
    "hiệu quả rất tốt", "rất hiệu quả", "hiệu quả tốt", "hiệu quả cao", "hiệu quả",
    "giảm đau nhanh", "giảm đau tốt", "giảm đau", "giảm triệu chứng", "cải thiện rõ rệt",
    "cải thiện", "khỏi hẳn", "đỡ nhiều", "đỡ hẳn", "rất tốt", "tốt", "tuyệt vời",
    "rất hài lòng", "hài lòng", "rất dễ uống", "dễ uống", "rất dễ dùng", "dễ sử dụng",
    "dễ dùng", "rất khuyên dùng", "khuyên dùng", "rất dễ chịu", "dễ chịu", "quá tốt", "cực kỳ tốt", "rất ổn", "rất thích", "thoải mái", "giúp ích", "ổn",
]
VI_NEG_PHRASES = [
    "tác dụng phụ nghiêm trọng", "tác dụng phụ nặng", "tác dụng phụ", "đau đầu dữ dội",
    "đau đầu", "buồn nôn", "nôn mửa", "chóng mặt", "hoa mắt", "đau bụng", "đau dạ dày",
    "tăng cân", "mất ngủ", "buồn ngủ", "mệt mỏi", "phát ban", "nổi mẩn", "dị ứng",
    "tiêu chảy", "táo bón", "lo âu", "trầm cảm", "rất khó chịu", "khó chịu", "khó thở", "mẩn ngứa", "ngứa ngáy", "ngứa", "khô miệng", "tim đập nhanh", "run tay", "sốt cao", "sốt", "chán ăn", "đắng miệng", "khó nuốt", "khó uống", "khó dùng",
    "kinh khủng", "khủng khiếp", "tồi tệ", "quá tệ", "rất tệ", "tệ hơn", "tệ",
    "thất vọng", "ngừng dùng", "ngưng dùng", "bỏ thuốc", "đau nhức", "đau", "nặng", "dữ dội",
]
VI_NEGATION_PHRASES = [
    "không có", "không bị", "không gây", "không còn", "không bao giờ",
    "không", "chưa", "chẳng", "hết",
]
VI_ASP_PHRASES = {
    "Side Effects": ["tác dụng phụ", "buồn nôn", "chóng mặt", "đau đầu", "phát ban", "tăng cân", "mất ngủ", "mệt mỏi", "đau bụng", "nôn mửa"],
    "Effectiveness": ["hiệu quả", "giảm đau", "triệu chứng", "cải thiện", "khỏi hẳn", "đỡ nhiều", "tác dụng"],
    "Ease of Use": ["dễ uống", "dễ dùng", "dễ sử dụng", "khó nuốt", "khó uống", "khó dùng", "viên thuốc", "viên", "liều"],
}


UNACCENTED_VI_HINTS = {
    "thuoc", "khong", "buon non", "chong mat", "dau dau", "hieu qua",
    "tac dung phu", "kho chiu", "de chiu", "kho nuot", "rat tot", "binh thuong",
}


def is_vietnamese_text(text: str) -> bool:
    s = str(text)
    if VI_DIACRITIC_RE.search(s):
        return True
    low = s.lower()
    return any(h in low for h in UNACCENTED_VI_HINTS)


def translate_vi_to_clinical_en(text: str) -> str:
    low = str(text).lower()
    # Hỗ trợ thêm vài cụm không dấu phổ biến
    unaccented_map = [
        ("khong tac dung phu", "không tác dụng phụ"),
        ("khong gay buon non", "không gây buồn nôn"),
        ("khong hieu qua", "không hiệu quả"),
        ("tac dung phu", "tác dụng phụ"),
        ("buon non", "buồn nôn"),
        ("chong mat", "chóng mặt"),
        ("dau dau", "đau đầu"),
        ("kho chiu", "khó chịu"),
        ("de chiu", "dễ chịu"),
        ("kho nuot", "khó nuốt"),
        ("hieu qua", "hiệu quả"),
        ("rat tot", "rất tốt"),
        ("binh thuong", "bình thường"),
    ]
    for src_u, dst_v in unaccented_map:
        low = re.sub(r"(?<!\w)" + re.escape(src_u) + r"(?!\w)", dst_v, low)

    out = low
    for vi_p, en_p in VI_TO_EN_PHRASES:
        pattern = r"(?<!\w)" + re.escape(vi_p) + r"(?!\w)"
        out = re.sub(pattern, f" {en_p} ", out)

    # Lọc sạch toàn bộ từ tiếng Việt có dấu còn sót (theo ranh giới từ đầy đủ, không cắt lẻ ký tự)
    raw_tokens = re.findall(r"[^\s!.,?;]+|[!.,?;]", out)
    tokens = [t for t in raw_tokens if re.fullmatch(r"[A-Za-z0-9']+|[!.,?;]", t)]
    cleaned = " ".join(tokens)
    cleaned = re.sub(r"\s+([!.,?;])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else "neutral review"


def highlight_vietnamese_html(text: str, aspect_key: str) -> str:
    asp_list = VI_ASP_PHRASES.get(aspect_key, [])
    all_terms = []
    for p in VI_NEGATION_PHRASES:
        all_terms.append((p, "negation"))
    for p in VI_POS_PHRASES:
        all_terms.append((p, "pos"))
    for p in VI_NEG_PHRASES:
        all_terms.append((p, "neg"))
    for p in asp_list:
        all_terms.append((p, "asp"))
    # Sắp xếp cụm dài trước để không cắt nhầm từ ghép
    seen = {}
    for term, kind in sorted(all_terms, key=lambda x: len(x[0]), reverse=True):
        if term not in seen:
            seen[term] = kind
    if not seen:
        return html.escape(text)
    pattern = re.compile(
        r"(?i)(?<!\w)(" + "|".join(re.escape(k) for k in seen.keys()) + r")(?!\w)"
    )

    def repl(m):
        raw = m.group(0)
        low = raw.lower()
        safe = html.escape(raw)
        kind = seen.get(low, "")
        classes = []
        if kind == "pos":
            classes.append("tok-pos")
        elif kind == "neg":
            classes.append("tok-neg")
        elif kind == "negation":
            classes.append("tok-negation")
        if low in asp_list:
            classes.append("tok-asp")
        if classes:
            return f"<span class='{' '.join(classes)}'>{safe}</span>"
        return safe

    return pattern.sub(repl, text)


PRESETS = {
    "Ví dụ Việt 1 — Trong báo cáo ('rất hiệu quả, không gây buồn nôn')":
        "Thuốc giảm đau rất hiệu quả và không gây buồn nôn, nhưng viên hơi khó nuốt.",
    "Ví dụ Việt 2 — Tác dụng phụ nặng ('chóng mặt, đau đầu dữ dội')":
        "Uống thuốc này bị buồn nôn, chóng mặt và đau đầu dữ dội, không có tác dụng nên tôi phải ngừng dùng!",
    "Ví dụ 1 — Có từ phủ định ('no nausea or headache')": (
        "This painkiller is very effective and caused no nausea or headache, "
        "though the pill is slightly hard to swallow."
    ),
    "Ví dụ 2 — Tác dụng phụ nghiêm trọng": (
        "Terrible experience! Caused severe dizziness, nausea, and insomnia after two days. "
        "I stopped taking it immediately."
    ),
    "Ví dụ 3 — Hiệu quả tốt, dễ sử dụng": (
        "Great medication, worked fast and gave me wonderful relief. Easy daily tablet with no side effects!"
    ),
}

PRESET_TRANSLATIONS_VN = {
    PRESETS["Ví dụ 1 — Có từ phủ định ('no nausea or headache')"]: (
        "Thuốc giảm đau này rất <b>hiệu quả</b> và <b>không</b> gây <b>buồn nôn</b> hay <b>đau đầu</b>, "
        "mặc dù viên thuốc hơi khó nuốt một chút."
    ),
    PRESETS["Ví dụ 2 — Tác dụng phụ nghiêm trọng"]: (
        "Trải nghiệm <b>tệ hại</b>! Gây <b>chóng mặt</b> <b>nghiêm trọng</b>, <b>buồn nôn</b> và <b>mất ngủ</b> "
        "sau hai ngày. Tôi đã <b>ngừng</b> dùng thuốc ngay lập tức."
    ),
    PRESETS["Ví dụ 3 — Hiệu quả tốt, dễ sử dụng"]: (
        "Thuốc <b>tuyệt vời</b>, <b>có tác dụng</b> <b>nhanh</b> và mang lại cảm giác <b>dễ chịu</b>. "
        "Viên nén uống hằng ngày <b>dễ dùng</b> và <b>không có</b> <b>tác dụng phụ</b>!"
    ),
}

ASPECT_INFO = {
    "Mức độ hài lòng & Tác dụng phụ (Satisfaction)": ("y_satisfaction", "side_effects"),
    "Hiệu quả điều trị (Effectiveness)": ("y_effectiveness", "effectiveness"),
    "Mức độ dễ sử dụng (Ease of Use)": ("y_easeofuse", "ease_of_use"),
}
TOKEN_RE = re.compile(r"[a-zA-Z']+")


def find_existing_file(candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def map_rating_to_sentiment(val):
    val = float(val)
    return -1 if val <= 2 else (0 if val == 3 else 1)


def extract_text_features(texts, aspect_key="side_effects"):
    asp_set = ASPECT_KEYWORDS.get(aspect_key, ASPECT_KEYWORDS["side_effects"])
    rows = []
    for raw in texts:
        text = str(raw)
        tokens = TOKEN_RE.findall(text.lower())
        pos_cnt = sum(1 for t in tokens if t in POS_WORDS)
        neg_cnt = sum(1 for t in tokens if t in NEG_WORDS)
        rows.append({
            "pos_cnt": pos_cnt,
            "neg_cnt": neg_cnt,
            "diff_cnt": pos_cnt - neg_cnt,
            "v_neg": int(any(t in NEGATION_WORDS for t in tokens)),
            "v_asp": sum(1 for t in tokens if t in asp_set),
            "len": len(text),
            "excl_cnt": text.count("!"),
            "upper_cnt": sum(1 for w in text.split() if len(w) >= 2 and w.isupper()),
        })
    return pd.DataFrame(rows)


def highlight_evidence_html(text, aspect_key="side_effects"):
    """Tô màu chính xác các từ khớp từ điển POS/NEG/NEGATION/ASPECT trong câu."""
    asp_set = ASPECT_KEYWORDS.get(aspect_key, ASPECT_KEYWORDS["side_effects"])
    parts = re.split(r"([a-zA-Z']+)", str(text))
    rendered = []
    for part in parts:
        if not part:
            continue
        safe = html.escape(part)
        low = part.lower()
        if TOKEN_RE.fullmatch(part):
            classes = []
            if low in NEGATION_WORDS:
                classes.append("tok-negation")
            elif low in POS_WORDS:
                classes.append("tok-pos")
            elif low in NEG_WORDS:
                classes.append("tok-neg")
            if low in asp_set:
                classes.append("tok-asp")
            if classes:
                rendered.append(f"<span class='{' '.join(classes)}'>{safe}</span>")
            else:
                rendered.append(safe)
        else:
            rendered.append(safe)
    return "".join(rendered)


def build_vietnamese_evidence_html(text, aspect_key="side_effects"):
    """Tạo phần giải thích tiếng Việt cho câu phản hồi và toàn bộ từ khóa mô hình bắt được."""
    asp_set = ASPECT_KEYWORDS.get(aspect_key, ASPECT_KEYWORDS["side_effects"])
    tokens = TOKEN_RE.findall(str(text).lower())

    def uniq_in_order(word_set):
        seen, out = set(), []
        for tok in tokens:
            if tok in word_set and tok not in seen:
                seen.add(tok)
                out.append(tok)
        return out

    pos_found = uniq_in_order(POS_WORDS)
    neg_found = uniq_in_order(NEG_WORDS)
    negation_found = uniq_in_order(NEGATION_WORDS)
    asp_found = uniq_in_order(asp_set)

    def fmt_words(words, css_cls):
        if not words:
            return "<span style='color:#64748B;'>Không có</span>"
        chips = []
        for w in words:
            vn = WORD_GLOSS_VN.get(w, w)
            chips.append(f"<span class='{css_cls}'>{html.escape(w)}</span> (<i>{html.escape(vn)}</i>)")
        return ", ".join(chips)

    blocks = []
    vn_trans = PRESET_TRANSLATIONS_VN.get(str(text).strip())
    if vn_trans:
        blocks.append(f"<div class='vn-trans'><b>Nghĩa tiếng Việt:</b> {vn_trans}</div>")

    blocks.append(
        "<div class='vn-gloss-grid'>"
        f"<div><b>Từ tích cực ({len(pos_found)}):</b> {fmt_words(pos_found, 'tok-pos')}</div>"
        f"<div><b>Từ tiêu cực / triệu chứng ({len(neg_found)}):</b> {fmt_words(neg_found, 'tok-neg')}</div>"
        f"<div><b>Từ phủ định ({len(negation_found)}):</b> {fmt_words(negation_found, 'tok-negation')}</div>"
        f"<div><b>Từ khóa khía cạnh ({len(asp_found)}):</b> {fmt_words(asp_found, 'tok-asp')}</div>"
        "</div>"
    )

    # Chú thích thông minh khi câu có cả từ phủ định và từ triệu chứng (ngăn bị hỏi xoáy)
    if negation_found and neg_found:
        blocks.append(
            "<div class='neg-note'>"
            f"<b>Cơ chế xử lý phủ định:</b> Bộ đếm từ vựng ghi nhận <b>{len(neg_found)}</b> từ triệu chứng gốc "
            f"(<code>neg_cnt = {len(neg_found)}</code>) nhưng đồng thời bật cờ phủ định (<code>v_neg = 1</code>). "
            "Ở Giai đoạn 2, mô hình kết hợp cờ <code>v_neg = 1</code> cùng ngữ cảnh GĐ1 để xử lý đảo ngược cực tính."
            "</div>"
        )
    return "".join(blocks)


def compute_ece(y_true, proba, classes=np.array([-1, 0, 1]), n_bins=10):
    y_true = np.asarray(y_true)
    pred_labels = classes[np.argmax(proba, axis=1)]
    confidences = np.max(proba, axis=1)
    accuracies = (pred_labels == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (
            (confidences > bins[i]) & (confidences <= bins[i + 1])
            if i > 0 else (confidences >= bins[i]) & (confidences <= bins[i + 1])
        )
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(
                np.mean(accuracies[mask]) - np.mean(confidences[mask])
            )
    return float(ece)


@st.cache_resource(show_spinner="Đang nạp WebMD và huấn luyện mô hình Ours-LR & Ours-DT...")
def load_and_train_models(data_path, col_y, aspect_key):
    df_raw = pd.read_csv(data_path)
    req_cols = ["Reviews", "Satisfaction", "Effectiveness", "EaseofUse"]
    df = df_raw.dropna(subset=req_cols).copy()
    df = df[df["Reviews"].astype(str).str.strip().str.len() > 0].head(2000).reset_index(drop=True)

    for col, target in [
        ("Satisfaction", "y_satisfaction"),
        ("Effectiveness", "y_effectiveness"),
        ("EaseofUse", "y_easeofuse"),
    ]:
        df[target] = df[col].apply(map_rating_to_sentiment)

    train_idx, test_idx = train_test_split(
        df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=df["y_satisfaction"]
    )
    df_train = df.loc[train_idx].reset_index(drop=True)
    df_test = df.loc[test_idx].reset_index(drop=True)

    y_train = df_train[col_y].values
    y_test = df_test[col_y].values

    stage1_nlp = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(
            solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    v_oof_train = cross_val_predict(stage1_nlp, df_train["Reviews"], y_train, cv=cv)
    stage1_nlp.fit(df_train["Reviews"], y_train)
    v_oof_test = stage1_nlp.predict(df_test["Reviews"])

    X_tr = extract_text_features(df_train["Reviews"], aspect_key=aspect_key)
    X_te = extract_text_features(df_test["Reviews"], aspect_key=aspect_key)
    X_tr.insert(0, "v_llm", v_oof_train)
    X_te.insert(0, "v_llm", v_oof_test)

    ours_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        )),
    ])
    ours_lr.fit(X_tr, y_train)

    ours_dt = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    ours_dt.fit(X_tr, y_train)

    X_tr_scaled = ours_lr.named_steps["scaler"].transform(X_tr)
    z_mean = np.mean(X_tr_scaled, axis=0)

    lr_pred = ours_lr.predict(X_te)
    lr_proba = ours_lr.predict_proba(X_te)

    metrics = {
        "lr_f1": round(f1_score(y_test, lr_pred, average="macro"), 4),
        "lr_acc": round(accuracy_score(y_test, lr_pred), 4),
        "lr_ece": round(compute_ece(y_test, lr_proba), 4),
    }
    return stage1_nlp, ours_lr, ours_dt, z_mean, df_test, metrics


def format_dt_step_vn(fname, val, thresh, op):
    val_int = int(val)
    cmp_word = "không vượt quá" if op == "<=" else "lớn hơn"
    if fname == "v_llm":
        desc = f"Nhãn sơ bộ Giai đoạn 1 là <b>{LABEL_MAP[val_int]}</b>"
    elif fname == "v_neg":
        desc = "Câu <b>có chứa từ phủ định</b>" if val_int == 1 else "Câu <b>không có từ phủ định</b>"
    elif fname == "pos_cnt":
        desc = f"Số từ tích cực là <b>{val_int}</b> ({cmp_word} {thresh:.1f})"
    elif fname == "neg_cnt":
        desc = f"Số từ tiêu cực / triệu chứng là <b>{val_int}</b> ({cmp_word} {thresh:.1f})"
    elif fname == "diff_cnt":
        desc = f"Hiệu số (Tích cực − Tiêu cực) là <b>{val_int}</b> ({cmp_word} {thresh:.1f})"
    elif fname == "v_asp":
        desc = f"Số từ khóa đúng khía cạnh là <b>{val_int}</b> ({cmp_word} {thresh:.1f})"
    elif fname == "len":
        desc = f"Độ dài phản hồi là <b>{val_int} ký tự</b> ({cmp_word} {thresh:.1f})"
    elif fname == "excl_cnt":
        desc = f"Số dấu chấm than là <b>{val_int}</b> ({cmp_word} {thresh:.1f})"
    elif fname == "upper_cnt":
        desc = f"Số từ viết hoa nhấn mạnh là <b>{val_int}</b> ({cmp_word} {thresh:.1f})"
    else:
        desc = f"{fname} = <b>{val}</b>"

    formula = f"{fname} = {val_int} {op} {thresh:.2f}"
    return desc, formula


def get_dt_decision_path(dt_model, x_df):
    tree = dt_model.tree_
    node_indicator = dt_model.decision_path(x_df)
    node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
    steps = []
    leaf_cls = None
    x_row = x_df.iloc[0]
    for nid in node_ids:
        if tree.feature[nid] != -2:
            fname = FEATURE_COLS[tree.feature[nid]]
            thresh = tree.threshold[nid]
            val = x_row[fname]
            op = "<=" if val <= thresh else ">"
            steps.append(format_dt_step_vn(fname, val, thresh, op))
        else:
            counts = tree.value[nid][0]
            leaf_cls = int(dt_model.classes_[int(np.argmax(counts))])
    return steps, leaf_cls





@st.cache_resource(show_spinner="Đang huấn luyện bộ mô hình đa khía cạnh WebMD (3 khía cạnh)...")
def load_all_aspect_models(data_path: str):
    bundle = {}
    for label_vn, (c_y, a_key) in ASPECT_INFO.items():
        s1, lr, dt, zm, dft, met = load_and_train_models(data_path, c_y, a_key)
        bundle[label_vn] = {
            "col_y": c_y,
            "aspect_key": a_key,
            "stage1": s1,
            "lr": lr,
            "dt": dt,
            "z_mean": zm,
            "df_test": dft,
            "metrics": met,
        }
    return bundle


def predict_single_aspect(model_bundle_item, model_text: str, override_mode: str = "Tự động (Zero-Leakage NLP)"):
    s1 = model_bundle_item["stage1"]
    lr = model_bundle_item["lr"]
    dt = model_bundle_item["dt"]
    z_mean = model_bundle_item["z_mean"]
    a_key = model_bundle_item["aspect_key"]

    auto_v = int(s1.predict([model_text])[0])
    if override_mode == "Tự động (Zero-Leakage NLP)":
        v_val = auto_v
        src_short = "Tự động (Zero-Leakage NLP)"
    elif "−1" in override_mode:
        v_val = -1
        src_short = "Giả lập thủ công (−1)"
    elif "(0)" in override_mode:
        v_val = 0
        src_short = "Giả lập thủ công (0)"
    else:
        v_val = 1
        src_short = "Giả lập thủ công (+1)"

    X_in = extract_text_features([model_text], aspect_key=a_key)
    X_in.insert(0, "v_llm", v_val)

    lr_pred = int(lr.predict(X_in)[0])
    lr_proba = lr.predict_proba(X_in)[0]
    dt_pred = int(dt.predict(X_in)[0])
    dt_proba = dt.predict_proba(X_in)[0]

    scaler = lr.named_steps["scaler"]
    clf = lr.named_steps["clf"]
    z_in = scaler.transform(X_in)[0]
    cls_idx = int(np.where(clf.classes_ == lr_pred)[0][0])
    shap_contrib = clf.coef_[cls_idx] * (z_in - z_mean)

    return {
        "v_llm": v_val,
        "source_short": src_short,
        "X_in": X_in,
        "lr_pred": lr_pred,
        "lr_proba": lr_proba,
        "dt_pred": dt_pred,
        "dt_proba": dt_proba,
        "shap": shap_contrib,
    }

# ==============================================================================
# HEADER HERO HIỆN ĐẠI HAI CỘT
# ==============================================================================
render_html("""
<div class="hero-card">
  <div class="hero-left">
    <div class="hero-badge">SEMINAR MACHINE LEARNING (2026IE46) &bull; TRƯỜNG ĐẠI HỌC QUY NHƠN</div>
    <div class="hero-title">Hệ thống Phân tích Cảm xúc Y tế Khả giải (Medical ABSA — XAI)</div>
    <p class="hero-sub">
      Sinh viên: <b>Ngô Gia Bảo</b> (MSSV: 4651130003 &mdash; Sư phạm Tin học K46)
      &nbsp;|&nbsp; GVHD: <b>TS. Lê Quang Hùng</b>
    </p>
  </div>
  <div class="hero-stats">
    <div class="hero-stat-pill">
      <div class="hero-stat-lbl">Dữ liệu WebMD</div>
      <div class="hero-stat-val">2.000 mẫu</div>
    </div>
    <div class="hero-stat-pill">
      <div class="hero-stat-lbl">Ours-LR (Chế độ A)</div>
      <div class="hero-stat-val">F1 0.8863</div>
    </div>
    <div class="hero-stat-pill">
      <div class="hero-stat-lbl">Hỗ trợ Song ngữ</div>
      <div class="hero-stat-val">Việt &amp; Anh</div>
    </div>
  </div>
</div>
""")

data_path = find_existing_file([
    "webmd_2000_samples.csv",
    os.path.join("data", "webmd_2000_samples.csv"),
    "webmd.csv",
    os.path.join("data", "webmd.csv"),
])
if data_path is None:
    st.error("Không tìm thấy tệp dữ liệu `webmd_2000_samples.csv` trong kho lưu trữ.")
    st.stop()

# Huấn luyện & lưu cache đồng thời cả 3 khía cạnh WebMD (chuyển khía cạnh tức thì 0ms)
all_models = load_all_aspect_models(data_path)

# ==============================================================================
# SIDEBAR — BẢNG ĐIỀU KHIỂN LÂM SÀNG CHUYÊN NGHIỆP
# ==============================================================================
with st.sidebar:
    render_html("""
    <div class="sb-brand">
      <div class="sb-brand-title">Medical ABSA Studio</div>
      <div class="sb-brand-sub">Two-Stage LLM + XAI &bull; Phiên bản 6.0</div>
    </div>
    <div class="sb-section-lbl">1. Khía cạnh phân tích sâu (SHAP &amp; CART)</div>
    """)
    selected_aspect_label = st.selectbox(
        "Chọn khía cạnh trọng tâm:",
        list(ASPECT_INFO.keys()),
        help="Hệ thống luôn chấm đồng thời cả 3 khía cạnh và giải thích chi tiết SHAP + Luật cây cho khía cạnh bạn chọn.",
    )
    active_bundle = all_models[selected_aspect_label]
    col_y = active_bundle["col_y"]
    aspect_key = active_bundle["aspect_key"]
    ours_lr = active_bundle["lr"]
    ours_dt = active_bundle["dt"]
    df_test = active_bundle["df_test"]
    live_metrics = active_bundle["metrics"]

    render_html('<div class="sb-section-lbl">2. Kiểm thử nâng cao</div>')
    with st.expander("Giả lập nhãn Giai đoạn 1 (ỹ)", expanded=False):
        st.caption(
            "Mặc định hệ thống tự dự đoán Giai đoạn 1 (Zero-Leakage NLP). "
            "Chọn giả lập để kiểm chứng khả năng hiệu chỉnh của Giai đoạn 2 khi GĐ1 đoán lệch."
        )
        stage1_mode = st.radio(
            "Nguồn nhãn sơ bộ Giai đoạn 1 (ỹ):",
            [
                "Tự động (Zero-Leakage NLP)",
                "Giả lập GĐ1 = Tiêu cực (−1)",
                "Giả lập GĐ1 = Trung tính (0)",
                "Giả lập GĐ1 = Tích cực (+1)",
            ],
            label_visibility="collapsed",
        )

    render_html(f"""
    <div class="sb-section-lbl">3. Thông số mô hình trực tiếp</div>
    <div class="sb-info-card">
      <div class="sb-info-row">
        <span>Tệp dữ liệu</span>
        <span class="sb-code-pill">{html.escape(os.path.basename(data_path))}</span>
      </div>
      <div class="sb-info-row">
        <span>Quy mô chuẩn hóa</span>
        <span class="sb-info-val">2.000 phản hồi</span>
      </div>
      <div class="sb-info-row">
        <span>Phân chia Train / Test</span>
        <span class="sb-info-val">1.600 / 400 (seed 42)</span>
      </div>
      <div class="sb-info-row">
        <span>Live Ours-LR (Chế độ B)</span>
        <span class="sb-info-val">F1 {live_metrics['lr_f1']:.4f}</span>
      </div>
      <div class="sb-info-row">
        <span>Độ hiệu chuẩn (ECE)</span>
        <span class="sb-info-val">{live_metrics['lr_ece']:.4f}</span>
      </div>
    </div>
    """)

# Khởi tạo session_state an toàn tuyệt đối bằng callbacks
CUSTOM_OPT = "(Tự nhập văn bản ở ô bên dưới)"
if "demo_text" not in st.session_state:
    st.session_state["demo_text"] = PRESETS["Ví dụ Việt 1 — Trong báo cáo ('rất hiệu quả, không gây buồn nôn')"]
if "preset_choice" not in st.session_state:
    st.session_state["preset_choice"] = "Ví dụ Việt 1 — Trong báo cáo ('rất hiệu quả, không gây buồn nôn')"
if "ground_truth_meta" not in st.session_state:
    st.session_state["ground_truth_meta"] = None
if "batch_text" not in st.session_state:
    st.session_state["batch_text"] = (
        "Thuốc giảm đau rất hiệu quả và không gây buồn nôn, nhưng viên hơi khó nuốt.\n"
        "Uống thuốc này bị buồn nôn, chóng mặt và đau đầu dữ dội, không có tác dụng!\n"
        "Works great for my migraines with no side effects at all. Highly recommend!\n"
        "Terrible headache and dizziness after two days, had to stop taking it."
    )


def on_preset_change():
    choice = st.session_state["preset_choice"]
    if choice in PRESETS:
        st.session_state["demo_text"] = PRESETS[choice]
        st.session_state["ground_truth_meta"] = None
    else:
        st.session_state["demo_text"] = ""
        st.session_state["ground_truth_meta"] = None


def on_clear_text():
    st.session_state["demo_text"] = ""
    st.session_state["preset_choice"] = CUSTOM_OPT
    st.session_state["ground_truth_meta"] = None


def on_pick_random_sample():
    current_txt = str(st.session_state.get("demo_text", "")).strip()
    candidates = df_test[df_test["Reviews"].astype(str).str.strip() != current_txt]
    pool = candidates if len(candidates) > 0 else df_test
    sample_row = pool.sample(1).iloc[0]
    review_txt = str(sample_row["Reviews"])
    drug_name = str(sample_row.get("Drug", "N/A"))
    if drug_name.lower() == "nan":
        drug_name = "Không rõ tên thuốc"
    st.session_state["demo_text"] = review_txt
    st.session_state["preset_choice"] = CUSTOM_OPT
    st.session_state["ground_truth_meta"] = {
        "drug": drug_name,
        "true_label": int(sample_row[col_y]),
        "text": review_txt.strip(),
        "col_y": col_y,
    }


def on_load_batch_samples():
    sampled = df_test.sample(min(10, len(df_test)))["Reviews"].astype(str).tolist()
    cleaned_lines = [re.sub(r"\s+", " ", s).strip() for s in sampled if s.strip()]
    st.session_state["batch_text"] = "\n".join(cleaned_lines)


# ==============================================================================
# 4 TABS CHÍNH CHUYÊN NGHIỆP
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Phân tích & Giải thích Trực tiếp",
    "2. Phân tích Hàng loạt (Batch CSV)",
    "3. Bảng kết quả, Biểu đồ & Công bằng",
    "4. Kiến trúc & Phương pháp (2026IE46)",
])

# ------------------------------------------------------------------------------
# TAB 1: PHÂN TÍCH ĐƠN LẺ + ĐA KHÍA CẠNH ĐỒNG THỜI + SHAP & CART
# ------------------------------------------------------------------------------
with tab1:
    render_html("""
    <div class="flow-strip">
      <div class="flow-step"><span class="flow-num">1</span><span><b>Nhập phản hồi thuốc</b> (Tiếng Việt hoặc Tiếng Anh)</span></div>
      <span class="flow-arrow">&rarr;</span>
      <div class="flow-step"><span class="flow-num">2</span><span><b>Giai đoạn 1</b> dự đoán nhãn cảm xúc sơ bộ (ỹ)</span></div>
      <span class="flow-arrow">&rarr;</span>
      <div class="flow-step"><span class="flow-num">3</span><span><b>Giai đoạn 2</b> chấm đa khía cạnh &amp; giải thích <b>SHAP / Luật cây</b></span></div>
    </div>
    """)

    render_html(f"""
    <div class="mode-note">
      <b>Minh bạch kỹ thuật:</b> Bản demo trực tiếp chạy mô hình <b>Chế độ B (Zero-Leakage 5-Fold OOF NLP &mdash; Macro-F1 = {live_metrics['lr_f1']:.4f}, ECE = {live_metrics['lr_ece']:.4f})</b>
      trên cả 3 khía cạnh WebMD để phản hồi tức thì không cần API trả phí. Kết quả đối sánh Chế độ A (Macro-F1 = <b>0.8863</b>) nằm tại <b>Tab 3</b>.
    </div>
    """)

    with st.container(border=True):
        c_sel, c_btn1, c_btn2 = st.columns([2.9, 1.25, 0.95])
        with c_sel:
            st.selectbox(
                "Chọn nhanh ví dụ có sẵn (hoặc chọn mục đầu để xóa trắng và tự nhập bên dưới):",
                [CUSTOM_OPT] + list(PRESETS.keys()),
                key="preset_choice",
                on_change=on_preset_change,
            )
        with c_btn1:
            render_html("<div style='height:28px;'></div>")
            st.button("Lấy 1 mẫu thật WebMD", use_container_width=True, on_click=on_pick_random_sample)
        with c_btn2:
            render_html("<div style='height:28px;'></div>")
            st.button("Xóa để tự nhập", use_container_width=True, on_click=on_clear_text)

        user_text = st.text_area(
            "Ô nhập nội dung phản hồi của bệnh nhân (gõ trực tiếp Tiếng Việt hoặc Tiếng Anh vào đây):",
            key="demo_text",
            height=110,
            placeholder="Ví dụ: Thuốc giảm đau rất hiệu quả, không gây buồn nôn — hoặc: Works great with no side effects!",
        )

        b_left, b_right = st.columns([1.45, 2.95])
        with b_left:
            st.button("Phân tích & Giải thích kết quả", type="primary", use_container_width=True)
        with b_right:
            render_html(
                "<div style='padding-top:10px; font-size:12.4px; color:#64748B;'>"
                "Hệ thống tự động cập nhật phân tích đa khía cạnh, SHAP tuyến tính và luật cây CART ngay khi nội dung thay đổi."
                "</div>"
            )

    if not user_text.strip():
        st.info("Ô phản hồi đang trống — hãy gõ một câu đánh giá thuốc bằng Tiếng Việt hoặc Tiếng Anh vào ô bên trên (hoặc bấm **Lấy 1 mẫu thật WebMD**).")
    else:
        is_vi = is_vietnamese_text(user_text)
        model_text = translate_vi_to_clinical_en(user_text) if is_vi else user_text

        # Chấm đồng thời cả 3 khía cạnh WebMD (True ABSA)
        multi_results = {}
        for asp_lbl, bundle_item in all_models.items():
            ov = stage1_mode if asp_lbl == selected_aspect_label else "Tự động (Zero-Leakage NLP)"
            multi_results[asp_lbl] = predict_single_aspect(bundle_item, model_text, override_mode=ov)

        res = multi_results[selected_aspect_label]
        v_llm_val = res["v_llm"]
        source_short = res["source_short"]
        X_in = res["X_in"]
        lr_pred = res["lr_pred"]
        lr_proba = res["lr_proba"]
        dt_pred = res["dt_pred"]
        dt_proba = res["dt_proba"]
        shap_contrib = res["shap"]

        # 1. TỔNG QUAN ĐA KHÍA CẠNH ĐỒNG THỜI (3 ASPECTS AT ONCE)
        ma_cards_html = ""
        short_asp_names = {
            "Mức độ hài lòng & Tác dụng phụ (Satisfaction / Side Effects)": "Hài lòng & Tác dụng phụ",
            "Hiệu quả điều trị (Effectiveness)": "Hiệu quả điều trị",
            "Mức độ dễ sử dụng (Ease of Use)": "Mức độ dễ sử dụng",
        }
        for asp_lbl, m_res in multi_results.items():
            p_cls = m_res["lr_pred"]
            p_conf = float(np.max(m_res["lr_proba"]) * 100.0)
            is_act = asp_lbl == selected_aspect_label
            card_cls = "ma-card ma-card-active" if is_act else "ma-card"
            act_tag = '<span class="ma-active-tag">Đang giải thích sâu</span>' if is_act else ""
            sname = short_asp_names.get(asp_lbl, asp_lbl)
            ma_cards_html += (
                f'<div class="{card_cls}">'
                f'<div class="ma-name"><span>{html.escape(sname)}</span>{act_tag}</div>'
                f'<div class="ma-val-row">'
                f'<span class="ma-lbl" style="color:{LABEL_COLOR[p_cls]} !important;">{LABEL_MAP[p_cls]}</span>'
                f'<span class="ma-pct">{p_conf:.1f}%</span>'
                f'</div>'
                f'<div class="conf-track"><div class="conf-fill" style="width:{p_conf:.1f}%; background:{LABEL_COLOR[p_cls]};"></div></div>'
                f'</div>'
            )

        render_html(f"""
        <div class="multi-aspect-wrap">
          <div class="ma-header">
            <div class="ma-title">Kết quả Phân tích Đa khía cạnh đồng thời (True Medical ABSA &mdash; Ours-LR)</div>
            <div class="ma-sub">Đổi khía cạnh trọng tâm ở thanh bên trái để xem chi tiết SHAP &amp; Luật cây tương ứng</div>
          </div>
          <div class="ma-grid">{ma_cards_html}</div>
        </div>
        """)

        # 2. KHUNG BẰNG CHỨNG TỪ VỰNG SONG NGỮ (AN TOÀN TUYỆT ĐỐI)
        if is_vi:
            vi_highlighted = highlight_vietnamese_html(user_text, aspect_key=aspect_key)
            en_highlighted = highlight_evidence_html(model_text, aspect_key=aspect_key)
            neg_warn_vi = ""
            if int(X_in.iloc[0]["v_neg"]) == 1 and int(X_in.iloc[0]["neg_cnt"]) > 0:
                neg_warn_vi = (
                    '<div class="neg-note">'
                    '<b>Phát hiện cấu trúc phủ định lâm sàng (v_neg = 1):</b> Câu có từ phủ định đi kèm triệu chứng/từ tiêu cực '
                    '&mdash; đây là trường hợp đảo ngược cực tính điển hình mà Giai đoạn 2 sử dụng đặc trưng <b>v_neg</b> để hiệu chỉnh.'
                    '</div>'
                )
            ev_inner_html = (
                '<div class="evidence-sub-lbl">Câu gốc (Tiếng Việt &mdash; Tự động nhận diện):</div>'
                f'<div class="evidence-text">{vi_highlighted}</div>'
                '<div class="evidence-vn-box">'
                '<div class="evidence-sub-lbl" style="color:#0369A1 !important;">Chuẩn hóa sang thuật ngữ lâm sàng tiếng Anh (đưa vào mô hình WebMD):</div>'
                f'<div style="font-size:13.6px; color:#0F172A; line-height:1.7;">{en_highlighted}</div>'
                f'{neg_warn_vi}'
                '</div>'
            )
        else:
            highlighted_html = highlight_evidence_html(user_text, aspect_key=aspect_key)
            vn_evidence_html = build_vietnamese_evidence_html(user_text, aspect_key=aspect_key)
            ev_inner_html = (
                '<div class="evidence-sub-lbl">Câu gốc (Tiếng Anh &mdash; WebMD):</div>'
                f'<div class="evidence-text">{highlighted_html}</div>'
                '<div class="evidence-vn-box">'
                '<div class="evidence-sub-lbl" style="color:#0369A1 !important;">Diễn giải bằng tiếng Việt:</div>'
                f'{vn_evidence_html}'
                '</div>'
            )

        render_html(f"""
        <div class="evidence-box">
          <div class="evidence-title">Bằng chứng từ vựng trích xuất cho khía cạnh: {html.escape(short_asp_names.get(selected_aspect_label, selected_aspect_label))}</div>
          {ev_inner_html}
          <div class="legend-row">
            <span><span class="tok-pos">Từ tích cực</span></span>
            <span><span class="tok-neg">Từ tiêu cực / triệu chứng</span></span>
            <span><span class="tok-negation">Từ phủ định</span></span>
            <span><span class="tok-asp">Từ khóa đúng khía cạnh</span></span>
          </div>
        </div>
        """)

        # Thanh đối chiếu nhãn thực tế WebMD (nếu đang xem mẫu thật)
        gt = st.session_state.get("ground_truth_meta")
        if gt and gt.get("text") == user_text.strip() and gt.get("col_y") == col_y:
            true_lbl = gt["true_label"]
            lr_match = (
                "<span class='gt-badge-ok'>Ours-LR: Khớp nhãn thực tế</span>"
                if lr_pred == true_lbl else "<span class='gt-badge-miss'>Ours-LR: Lệch nhãn thực tế</span>"
            )
            dt_match = (
                "<span class='gt-badge-ok'>Ours-DT: Khớp nhãn thực tế</span>"
                if dt_pred == true_lbl else "<span class='gt-badge-miss'>Ours-DT: Lệch nhãn thực tế</span>"
            )
            render_html(f"""
            <div class="gt-banner">
              <div>
                <b>Mẫu kiểm thử thật từ WebMD</b> &mdash; Thuốc: <b>{html.escape(gt['drug'])}</b> &nbsp;|&nbsp;
                Nhãn bệnh nhân chấm thực tế: <b style="color:{LABEL_COLOR[true_lbl]} !important;">{LABEL_MAP[true_lbl]}</b>
              </div>
              <div style="display:flex; gap:8px; flex-wrap:wrap;">{lr_match}{dt_match}</div>
            </div>
            """)

        # 3. 3 THẺ KPI THEO LUỒNG BƯỚC 1 -> BƯỚC 2A / 2B
        lr_conf = float(np.max(lr_proba) * 100.0)
        dt_conf = float(np.max(dt_proba) * 100.0)
        lr_status = (
            "<span class='status-pill pill-keep'>Giữ nguyên nhãn GĐ1</span>"
            if lr_pred == v_llm_val
            else f"<span class='status-pill pill-fix'>Đã hiệu chỉnh từ {LABEL_MAP[v_llm_val]}</span>"
        )
        dt_status = (
            "<span class='status-pill pill-keep'>Giữ nguyên nhãn GĐ1</span>"
            if dt_pred == v_llm_val
            else f"<span class='status-pill pill-fix'>Đã hiệu chỉnh từ {LABEL_MAP[v_llm_val]}</span>"
        )

        k1, k2, k3 = st.columns(3)
        with k1:
            render_html(f"""
            <div class="result-card" style="border-top: 4px solid #0284C7;">
              <div class="card-title">Bước 1 &bull; Dự đoán sơ bộ (GĐ1)</div>
              <div class="card-value" style="color:{LABEL_COLOR[v_llm_val]} !important;">{LABEL_MAP[v_llm_val]}</div>
              <div class="card-sub">Nguồn tín hiệu: <b>{source_short}</b><br/>Làm đầu vào đặc trưng <b>v_llm</b> cho Giai đoạn 2.</div>
            </div>
            """)
        with k2:
            render_html(f"""
            <div class="result-card" style="border-top: 4px solid {LABEL_COLOR[lr_pred]};">
              <div class="card-title">Bước 2A &bull; Tuyến tính (Ours-LR)</div>
              <div class="card-value" style="color:{LABEL_COLOR[lr_pred]} !important;">{LABEL_MAP[lr_pred]}</div>
              <div class="card-sub">Độ tin cậy Softmax: <b>{lr_conf:.1f}%</b></div>
              <div class="conf-track"><div class="conf-fill" style="width:{lr_conf:.1f}%; background:{LABEL_COLOR[lr_pred]};"></div></div>
              <div>{lr_status}</div>
            </div>
            """)
        with k3:
            render_html(f"""
            <div class="result-card" style="border-top: 4px solid {LABEL_COLOR[dt_pred]};">
              <div class="card-title">Bước 2B &bull; Luật cây (Ours-DT)</div>
              <div class="card-value" style="color:{LABEL_COLOR[dt_pred]} !important;">{LABEL_MAP[dt_pred]}</div>
              <div class="card-sub">Độ tin cậy nút lá: <b>{dt_conf:.1f}%</b></div>
              <div class="conf-track"><div class="conf-fill" style="width:{dt_conf:.1f}%; background:{LABEL_COLOR[dt_pred]};"></div></div>
              <div>{dt_status}</div>
            </div>
            """)

        render_html("<div style='height:14px;'></div>")

        # 4. HAI CỘT GIẢI THÍCH XAI ĐỒNG BỘ
        col_l, col_r = st.columns([1.15, 1.0])
        with col_l:
            with st.container(border=True):
                render_html("""
                <div class="panel-heading">Vì sao Ours-LR chọn kết quả này? (Biểu đồ SHAP)</div>
                <div class="panel-caption">Thanh <b>xanh dương</b> đẩy dự đoán ủng hộ kết quả cuối; thanh <b>đỏ</b> kéo ngược lại.</div>
                """)
                shap_df = pd.DataFrame({
                    "Nhãn": [FEATURE_SHORT_VN[c] for c in FEATURE_COLS],
                    "SHAP": shap_contrib,
                }).sort_values("SHAP", key=np.abs, ascending=True)

                fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=160)
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#FFFFFF")
                bar_colors = ["#0284C7" if v >= 0 else "#E11D48" for v in shap_df["SHAP"]]
                bars = ax.barh(shap_df["Nhãn"], shap_df["SHAP"], color=bar_colors, height=0.58)
                ax.axvline(0, color="#334155", linewidth=1.0)
                max_abs = max(0.35, float(np.max(np.abs(shap_df["SHAP"]))))
                pad = max_abs * 0.04
                for bar, val in zip(bars, shap_df["SHAP"]):
                    offset = pad if val >= 0 else -pad
                    ha = "left" if val >= 0 else "right"
                    ax.text(
                        val + offset,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:+.2f}",
                        va="center",
                        ha=ha,
                        fontsize=8.0,
                        color="#0F172A",
                        fontweight="bold",
                    )
                ax.set_xlim(-max_abs * 1.32, max_abs * 1.34)
                ax.set_xlabel(f"Mức đóng góp SHAP vào lớp {LABEL_MAP[lr_pred]}", fontsize=8.8, color="#334155", fontweight="bold")
                ax.tick_params(colors="#1E293B", labelsize=8.3)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["left"].set_color("#CBD5E1")
                ax.spines["bottom"].set_color("#CBD5E1")
                ax.grid(axis="x", linestyle="--", color="#E2E8F0", alpha=0.8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with col_r:
            with st.container(border=True):
                steps_vn, leaf_cls = get_dt_decision_path(ours_dt, X_in)
                steps_html = "".join(
                    f"<div class='rule-step'><b>Điều kiện {idx_s}:</b> {desc} "
                    f"<span class='rule-code'>{formula}</span></div>"
                    for idx_s, (desc, formula) in enumerate(steps_vn, start=1)
                )
                leaf_html = (
                    f"<div class='rule-leaf' style='background:{LABEL_BG[leaf_cls]}; color:{LABEL_COLOR[leaf_cls]} !important;'>"
                    f"&rarr; Kết luận cuối tại nút lá: {LABEL_MAP[leaf_cls]} ({dt_conf:.1f}%)</div>"
                )

                class_meta = [
                    ("Tiêu cực (−1)", "#DC2626", lr_proba[0] * 100, dt_proba[0] * 100),
                    ("Trung tính (0)", "#D97706", lr_proba[1] * 100, dt_proba[1] * 100),
                    ("Tích cực (+1)", "#16A34A", lr_proba[2] * 100, dt_proba[2] * 100),
                ]
                prob_rows_html = ""
                for cname, ccol, p_lr, p_dt in class_meta:
                    prob_rows_html += (
                        '<div class="prob-row">'
                        '<div class="prob-head">'
                        f'<span>{cname}</span>'
                        f'<span>LR: <b>{p_lr:.1f}%</b> &nbsp;|&nbsp; DT: <b>{p_dt:.1f}%</b></span>'
                        '</div>'
                        '<div class="prob-bars">'
                        '<div class="prob-bar-line">'
                        '<span style="width:24px;">LR</span>'
                        f'<div class="prob-bar-track"><div class="prob-bar-fill" style="width:{p_lr:.1f}%; background:{ccol};"></div></div>'
                        '</div>'
                        '<div class="prob-bar-line">'
                        '<span style="width:24px;">DT</span>'
                        f'<div class="prob-bar-track"><div class="prob-bar-fill" style="width:{p_dt:.1f}%; background:#64748B;"></div></div>'
                        '</div>'
                        '</div>'
                        '</div>'
                    )

                render_html(f"""
                <div class="panel-heading">Cách cây quyết định Ours-DT suy luận (Luật IF–THEN)</div>
                <div class="panel-caption">Mỗi nhánh kiểm tra một đặc trưng cụ thể trước khi chốt nhãn cảm xúc.</div>
                {steps_html}
                {leaf_html}
                <div class="evidence-sub-lbl" style="margin-top:6px;">Phân bố xác suất 3 lớp (Ours-LR vs Ours-DT):</div>
                <div class="prob-card">{prob_rows_html}</div>
                """)

        with st.expander("Xem chi tiết bảng số liệu 9 đặc trưng Φ trích xuất từ câu vừa nhập"):
            feat_table = pd.DataFrame({
                "Đặc trưng": [FEATURE_SHORT_VN[c] for c in FEATURE_COLS],
                "Giá trị thực tế": [X_in.iloc[0][c] for c in FEATURE_COLS],
                "Đóng góp SHAP": np.round(shap_contrib, 4),
            })
            st.dataframe(feat_table, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 2: PHÂN TÍCH HÀNG LOẠT (BATCH CSV / NHIỀU PHẢN HỒI)
# ------------------------------------------------------------------------------
with tab2:
    st.markdown("#### Phân tích hàng loạt nhiều phản hồi bệnh nhân (Hỗ trợ Tiếng Việt, Tiếng Anh & Tải lên CSV)")
    render_html("""
    <div class="mode-note">
      <b>Ứng dụng thực tế:</b> Cho phép bệnh viện / dược sĩ dán đồng thời nhiều phản hồi (mỗi dòng 1 câu) hoặc tải lên tệp <b>.csv</b>,
      hệ thống sẽ chấm tự động <b>cả 3 khía cạnh WebMD</b>, vẽ biểu đồ phân bố và cho phép xuất tệp báo cáo <b>CSV</b> ngay lập tức.
    </div>
    """)

    with st.container(border=True):
        bc1, bc2 = st.columns([1.2, 2.8])
        with bc1:
            input_source = st.radio(
                "Nguồn dữ liệu hàng loạt:",
                ["Dán danh sách phản hồi (mỗi dòng 1 câu)", "Tải lên tệp CSV"],
            )
            st.button("Nạp nhanh 10 mẫu thật WebMD", use_container_width=True, on_click=on_load_batch_samples)
        with bc2:
            batch_reviews = []
            if input_source == "Dán danh sách phản hồi (mỗi dòng 1 câu)":
                raw_batch = st.text_area(
                    "Danh sách phản hồi (mỗi dòng là 1 đánh giá của bệnh nhân):",
                    key="batch_text",
                    height=145,
                )
                batch_reviews = [ln.strip() for ln in raw_batch.splitlines() if ln.strip()]
            else:
                up_csv = st.file_uploader("Chọn tệp CSV (có cột `Reviews`, `review`, `text` hoặc cột văn bản đầu tiên):", type=["csv"])
                if up_csv is not None:
                    try:
                        df_up = pd.read_csv(up_csv)
                        text_col = next((c for c in ["Reviews", "review", "text", "Text", "comment", "Comment"] if c in df_up.columns), df_up.columns[0])
                        batch_reviews = df_up[text_col].dropna().astype(str).str.strip().tolist()[:100]
                        st.success(f"Đã đọc {len(batch_reviews)} phản hồi từ cột `{text_col}` (giới hạn tối đa 100 dòng mỗi lượt).")
                    except Exception as exc:
                        st.error(f"Không thể đọc tệp CSV: {exc}")

    if batch_reviews:
        rows_out = []
        asp_keys_ordered = list(ASPECT_INFO.keys())
        for idx_r, rev in enumerate(batch_reviews, start=1):
            vi_flag = is_vietnamese_text(rev)
            m_txt = translate_vi_to_clinical_en(rev) if vi_flag else rev
            row_rec = {
                "STT": idx_r,
                "Ngôn ngữ": "Tiếng Việt" if vi_flag else "Tiếng Anh",
                "Phản hồi gốc": rev[:140] + ("..." if len(rev) > 140 else ""),
            }
            for asp_lbl, short_col in zip(asp_keys_ordered, ["Hài lòng & Tác dụng phụ", "Hiệu quả điều trị", "Dễ sử dụng"]):
                r_item = predict_single_aspect(all_models[asp_lbl], m_txt)
                row_rec[short_col] = LABEL_MAP[r_item["lr_pred"]]
                if asp_lbl == selected_aspect_label:
                    row_rec["Độ tin cậy (LR)"] = f"{np.max(r_item['lr_proba'])*100:.1f}%"
                    row_rec["_primary_cls"] = r_item["lr_pred"]
            rows_out.append(row_rec)

        df_batch = pd.DataFrame(rows_out)
        total_n = len(df_batch)
        pos_n = int((df_batch["_primary_cls"] == 1).sum())
        neu_n = int((df_batch["_primary_cls"] == 0).sum())
        neg_n = int((df_batch["_primary_cls"] == -1).sum())

        m1, m2, m3, m4 = st.columns(4)
        for box, t_lbl, val_str, sub_str, col_hex in [
            (m1, "Tổng số phản hồi", f"{total_n}", "Đã phân tích đồng thời 3 khía cạnh", "#0056B3"),
            (m2, "Tích cực (+1)", f"{pos_n} ({pos_n/total_n*100:.0f}%)", "Theo khía cạnh trọng tâm", "#16A34A"),
            (m3, "Trung tính (0)", f"{neu_n} ({neu_n/total_n*100:.0f}%)", "Theo khía cạnh trọng tâm", "#D97706"),
            (m4, "Tiêu cực (−1)", f"{neg_n} ({neg_n/total_n*100:.0f}%)", "Cần bác sĩ / dược sĩ lưu ý", "#DC2626"),
        ]:
            with box:
                render_html(f"""
                <div class="result-card" style="border-top: 4px solid {col_hex};">
                  <div class="card-title">{t_lbl}</div>
                  <div class="card-value" style="color:{col_hex} !important;">{val_str}</div>
                  <div class="card-sub">{sub_str}</div>
                </div>
                """)

        render_html("<div style='height:14px;'></div>")
        ch_l, ch_r = st.columns([1.0, 1.8])
        with ch_l:
            with st.container(border=True):
                render_html('<div class="panel-heading">Phân bố cảm xúc lô phản hồi</div>')
                fig_b, ax_b = plt.subplots(figsize=(4.6, 3.1), dpi=150)
                fig_b.patch.set_facecolor("#FFFFFF")
                ax_b.set_facecolor("#FFFFFF")
                cats = ["Tiêu cực (−1)", "Trung tính (0)", "Tích cực (+1)"]
                vals = [neg_n, neu_n, pos_n]
                cols = ["#DC2626", "#D97706", "#16A34A"]
                bars_b = ax_b.bar(cats, vals, color=cols, width=0.52)
                for b, v in zip(bars_b, vals):
                    ax_b.text(b.get_x() + b.get_width() / 2, v + 0.15, str(v), ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#0F172A")
                ax_b.set_ylim(0, max(vals + [1]) * 1.25)
                ax_b.set_ylabel("Số lượng phản hồi", fontsize=8.8, color="#334155")
                ax_b.tick_params(colors="#1E293B", labelsize=8.5)
                ax_b.spines["top"].set_visible(False)
                ax_b.spines["right"].set_visible(False)
                ax_b.grid(axis="y", linestyle="--", color="#E2E8F0")
                plt.tight_layout()
                st.pyplot(fig_b)
                plt.close(fig_b)
        with ch_r:
            with st.container(border=True):
                render_html('<div class="panel-heading">Bảng kết quả chi tiết theo 3 khía cạnh</div>')
                df_show = df_batch.drop(columns=["_primary_cls"])
                st.dataframe(df_show, use_container_width=True, hide_index=True, height=250)
                csv_bytes = df_show.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Tải xuống báo cáo kết quả (.CSV)",
                    data=csv_bytes,
                    file_name="ket_qua_phan_tich_hang_loat_absa.csv",
                    mime="text/csv",
                )

# ------------------------------------------------------------------------------
# TAB 3: BẢNG KẾT QUẢ, BIỂU ĐỒ & CÔNG BẰNG (WEBMD BENCHMARK)
# ------------------------------------------------------------------------------
with tab3:
    st.markdown("#### Chỉ số thực nghiệm trọng tâm trên tập kiểm thử WebMD (n = 400, seed = 42)")
    s1, s2, s3, s4 = st.columns(4)
    kpi_cards = [
        (s1, "Ours-LR (Chế độ A)", "0.8863", "Macro-F1 | Acc 90.75% (+0.3534 vs SVM)", "#0056B3"),
        (s2, "Độ hiệu chuẩn Ours-DT", "0.0254", "ECE thấp hơn 4 lần so với Ours-LR (0.1061)", "#16A34A"),
        (s3, "Ours-LR (Zero-Leakage)", f"{live_metrics['lr_f1']:.4f}", f"Chế độ B (5-Fold OOF) | ECE {live_metrics['lr_ece']:.4f}", "#0284C7"),
        (s4, "Chênh lệch công bằng tuổi", "9.80 điểm %", "Nhóm 35–44 (0.9323) vs 25–34 (0.8343)", "#D97706"),
    ]
    for col_box, title, val, sub, color in kpi_cards:
        with col_box:
            render_html(f"""
            <div class="result-card" style="border-top: 4px solid {color};">
              <div class="card-title">{title}</div>
              <div class="card-value" style="color:{color} !important;">{val}</div>
              <div class="card-sub">{sub}</div>
            </div>
            """)

    fig1_path = find_existing_file([
        "confusion_matrix_ours_lr_dt.png",
        os.path.join("figures", "confusion_matrix_ours_lr_dt.png"),
        "bieu_do_so_sanh_va_hieu_chuan.png",
    ])
    fig2_path = find_existing_file([
        "shap_importance_ours_lr.png",
        os.path.join("figures", "shap_importance_ours_lr.png"),
        "bieu_do_shap_va_cong_bang.png",
    ])
    if fig1_path or fig2_path:
        render_html("<div style='height:14px;'></div>")
        st.markdown("#### Biểu đồ thực nghiệm trực quan (Xuất từ Notebook Colab)")
        fc1, fc2 = st.columns(2)
        if fig1_path:
            with fc1:
                with st.container(border=True):
                    st.image(
                        fig1_path,
                        caption="Hình 4.1 — Ma trận nhầm lẫn Ours-LR (chuẩn hóa) và Ours-DT (max_depth = 4)",
                        use_container_width=True,
                    )
        if fig2_path:
            with fc2:
                with st.container(border=True):
                    st.image(
                        fig2_path,
                        caption="Hình 4.2 — Tầm quan trọng đặc trưng trung bình Mean |SHAP| (Ours-LR)",
                        use_container_width=True,
                    )

    render_html("<div style='height:14px;'></div>")
    st.markdown("#### Bảng số liệu đối sánh & Kiểm toán chi tiết")
    bt1, bt2, bt3, bt4 = st.tabs([
        "Bảng 4.1 • Đối sánh 8 mô hình",
        "Bảng 4.2 • Cắt bỏ (Ablation)",
        "Bảng 4.3 • Đa khía cạnh WebMD",
        "Bảng 4.4 • Công bằng phân nhóm",
    ])
    table_specs = [
        (bt1, "ket_qua_doi_sanh_webmd.csv", "Đối sánh 8 cấu hình mô hình (TF-IDF+SVM/XGBoost, Chế độ A & Chế độ B) kèm chỉ số hiệu chuẩn ECE và Brier Score."),
        (bt2, "ket_qua_ablation_webmd.csv", "Nghiên cứu cắt bỏ từng nhóm đặc trưng trên Ours-LR (bỏ v_llm khiến Macro-F1 tụt từ 0.8863 xuống 0.4008)."),
        (bt3, "ket_qua_da_khia_canh_webmd.csv", "Mở rộng đánh giá đồng thời trên cả 3 khía cạnh có nhãn thực tế của WebMD: Satisfaction, Effectiveness và Ease of Use."),
        (bt4, "ket_qua_cong_bang_phan_nhom.csv", "Kiểm toán công bằng phân nhóm theo Giới tính (Sex: lệch 1.59 điểm %) và Độ tuổi (Age: lệch 9.80 điểm %)."),
    ]
    for t_box, fname, desc in table_specs:
        with t_box:
            fpath = find_existing_file([fname, os.path.join("results", fname)])
            if fpath:
                st.caption(desc)
                st.dataframe(pd.read_csv(fpath), use_container_width=True, hide_index=True)
            else:
                st.info(f"Chưa tìm thấy tệp `{fname}` trong kho lưu trữ.")

# ------------------------------------------------------------------------------
# TAB 4: KIẾN TRÚC & PHƯƠNG PHÁP (2026IE46)
# ------------------------------------------------------------------------------
with tab4:
    st.markdown("#### Kiến trúc Lai Hai Giai đoạn (Zhang et al., 2025) & Khung Kiểm toán (Kim & Bartolini, 2026)")
    a1, a2, a3 = st.columns(3)
    with a1:
        render_html("""
        <div class="arch-card" style="border-top: 4px solid #0056B3;">
          <div class="arch-step-badge">GIAI ĐOẠN 1</div>
          <div class="arch-title">Trích xuất &amp; Dự đoán sơ bộ cục bộ</div>
          <div class="arch-body">
            Mô hình ngôn ngữ lớn mã nguồn mở chạy cục bộ (LLaMA-7B/13B) thực hiện nối chuỗi nhắc lệnh 2 bước (2-shot) để liệt kê khía cạnh và gán nhãn sơ bộ <b>ỹ &isin; {&minus;1, 0, +1}</b> mà vẫn bảo mật tuyệt đối dữ liệu bệnh nhân (HIPAA/PHI).
          </div>
        </div>
        """)
    with a2:
        render_html("""
        <div class="arch-card" style="border-top: 4px solid #0284C7;">
          <div class="arch-step-badge">GIAI ĐOẠN 2</div>
          <div class="arch-title">Hiệu chỉnh bằng Mô hình Khả giải</div>
          <div class="arch-body">
            Kết hợp nhãn sơ bộ <b>v_llm</b> với 8 đặc trưng ngôn ngữ tường minh (từ tích cực/tiêu cực, phủ định <b>v_neg</b>, từ khóa khía cạnh <b>v_asp</b>, độ dài, cường độ) qua <b>Pipeline(StandardScaler, LogisticRegression)</b> hoặc <b>CART (max_depth=4)</b>.
          </div>
        </div>
        """)
    with a3:
        render_html("""
        <div class="arch-card" style="border-top: 4px solid #16A34A;">
          <div class="arch-step-badge">KIỂM TOÁN XAI &amp; FAIRNESS</div>
          <div class="arch-title">SHAP, Hiệu chuẩn &amp; Công bằng</div>
          <div class="arch-body">
            Giải thích từng dự đoán bằng <b>SHAP tuyến tính</b> và luật <b>IF&ndash;THEN</b>; bổ sung đầy đủ chỉ số hiệu chuẩn xác suất (<b>ECE, Brier Score</b>) và kiểm toán công bằng theo nhóm nhân khẩu học (<b>Sex, Age</b>) theo Kim &amp; Bartolini (2026).
          </div>
        </div>
        """)

    render_html("<div style='height:14px;'></div>")
    feat_doc = pd.DataFrame([
        ("v_llm", "Nhãn cảm xúc sơ bộ GĐ1", "Nhãn {−1, 0, +1} do Giai đoạn 1 dự đoán — tín hiệu ngữ nghĩa chủ đạo."),
        ("pos_cnt / neg_cnt / diff_cnt", "Cực tính từ vựng y tế", "Đếm từ tích cực, từ tiêu cực/triệu chứng và hiệu số giữa hai nhóm."),
        ("v_neg", "Cờ phủ định lâm sàng", "Phát hiện cấu trúc đảo ngược cực tính (not, no, never, without...)."),
        ("v_asp", "Từ khóa đặc thù khía cạnh", "Thuật ngữ gắn riêng cho Satisfaction/Side Effects, Effectiveness, Ease of Use."),
        ("len / excl_cnt / upper_cnt", "Độ dài & Cường độ cảm xúc", "Độ dài câu, số dấu chấm than và số từ viết hoa nhấn mạnh."),
    ], columns=["Ký hiệu đặc trưng", "Nhóm đặc trưng Φ", "Vai trò trong hiệu chỉnh & giải thích XAI"])
    st.dataframe(feat_doc, use_container_width=True, hide_index=True)

import html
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
# CẤU HÌNH TRANG & GIAO DIỆN HỌC THUẬT SÁNG, CHUẨN PHẢN BIỆN (QNU THEME v4)
# ==============================================================================
st.set_page_config(
    page_title="Medical ABSA — XAI Demo | Ngô Gia Bảo (2026IE46)",
    page_icon="Q",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #F4F7FB !important;
            color: #1E293B !important;
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        [data-testid="stSidebar"] * {
            color: #1E293B !important;
        }
        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1180px !important;
        }
        /* Header banner QNU gọn đẹp */
        .qnu-hero {
            background: linear-gradient(135deg, #004A99 0%, #0068C9 100%);
            padding: 20px 26px;
            border-radius: 14px;
            color: #FFFFFF;
            box-shadow: 0 6px 20px rgba(0, 74, 153, 0.16);
            margin-bottom: 14px;
        }
        .qnu-badge {
            display: inline-block;
            background: rgba(255, 217, 84, 0.18);
            color: #FFD954;
            border: 1px solid rgba(255, 217, 84, 0.45);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 600;
            letter-spacing: 0.4px;
            margin-bottom: 8px;
        }
        .qnu-hero h1 {
            margin: 0;
            font-size: 23px;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.3;
        }
        .qnu-hero p {
            margin: 6px 0 0 0;
            font-size: 13.5px;
            color: #E2EEFF !important;
        }
        /* Dải quy trình 3 bước & ghi chú minh bạch Chế độ B */
        .flow-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px 16px;
            margin-bottom: 10px;
            font-size: 12.8px;
            color: #334155;
        }
        .flow-step {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .flow-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: #E0F2FE;
            color: #0369A1;
            font-weight: 700;
            font-size: 12px;
            flex-shrink: 0;
        }
        .flow-arrow {
            color: #94A3B8;
            font-weight: 700;
        }
        .mode-note {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 8px;
            padding: 8px 14px;
            font-size: 12.3px;
            color: #1E3A8A;
            margin-bottom: 14px;
            line-height: 1.5;
        }
        /* Thẻ đối chiếu nhãn thực tế khi lấy mẫu WebMD */
        .gt-banner {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0284C7;
            border-radius: 10px;
            padding: 10px 15px;
            margin-bottom: 12px;
            font-size: 13px;
            color: #0F172A;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
        }
        .gt-badge-ok {
            background: #DCFCE7;
            color: #166534;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
        }
        .gt-badge-miss {
            background: #FEF3C7;
            color: #92400E;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
        }
        /* Thẻ kết quả KPI */
        .result-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .card-title {
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.45px;
            color: #64748B;
            margin-bottom: 6px;
        }
        .card-value {
            font-size: 21px;
            font-weight: 700;
            margin: 0;
        }
        .card-sub {
            font-size: 12.8px;
            color: #475569;
            margin-top: 6px;
            line-height: 1.45;
        }
        .status-pill {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 600;
            margin-top: 6px;
        }
        .pill-keep {
            background: #F1F5F9;
            color: #475569;
        }
        .pill-fix {
            background: #FEF3C7;
            color: #B45309;
        }
        /* Khung tô sáng bằng chứng từ vựng song ngữ */
        .evidence-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 15px 18px;
            margin-top: 12px;
            margin-bottom: 14px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        }
        .evidence-title {
            font-size: 13px;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 8px;
        }
        .evidence-sub-lbl {
            font-size: 11.2px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.35px;
            color: #64748B;
            margin-bottom: 5px;
        }
        .evidence-text {
            font-size: 14px;
            line-height: 1.75;
            color: #0F172A;
            background: #F8FAFC;
            padding: 10px 14px;
            border-radius: 8px;
            border: 1px solid #E2E8F0;
        }
        .evidence-vn-box {
            margin-top: 10px;
            background: #F0F7FF;
            border: 1px solid #BFDBFE;
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 13px;
            color: #1E293B;
            line-height: 1.65;
        }
        .vn-trans {
            color: #0F172A;
            margin-bottom: 6px;
            padding-bottom: 6px;
            border-bottom: 1px dashed #BFDBFE;
        }
        .vn-gloss-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 8px 16px;
            margin-top: 4px;
            font-size: 12.5px;
        }
        .neg-note {
            margin-top: 8px;
            padding: 7px 10px;
            background: #FFFBEB;
            border-left: 3px solid #D97706;
            border-radius: 5px;
            font-size: 12.2px;
            color: #78350F;
        }
        .tok-pos {
            background: #DCFCE7;
            color: #166534;
            padding: 1px 5px;
            border-radius: 4px;
            font-weight: 600;
        }
        .tok-neg {
            background: #FEE2E2;
            color: #991B1B;
            padding: 1px 5px;
            border-radius: 4px;
            font-weight: 600;
        }
        .tok-negation {
            background: #FEF3C7;
            color: #92400E;
            padding: 1px 5px;
            border-radius: 4px;
            font-weight: 600;
        }
        .tok-asp {
            border-bottom: 2px solid #0068C9;
            padding-bottom: 1px;
        }
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
            margin-top: 9px;
            font-size: 12px;
            color: #475569;
        }
        /* Container viền trắng đồng nhất cho 2 cột XAI */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
        }
        .panel-heading {
            font-size: 15px;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 4px 0;
        }
        .panel-caption {
            font-size: 12.5px;
            color: #64748B;
            margin: 0 0 10px 0;
        }
        .rule-step {
            background: #F8FAFC;
            border-left: 3px solid #0068C9;
            border-radius: 6px;
            padding: 8px 12px;
            margin-bottom: 8px;
            font-size: 13px;
            color: #1E293B;
            line-height: 1.45;
        }
        .rule-code {
            display: inline-block;
            background: #E2E8F0;
            color: #334155;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 11.5px;
            padding: 1px 6px;
            border-radius: 4px;
            margin-left: 6px;
        }
        .rule-leaf {
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 13.5px;
            font-weight: 700;
            margin-top: 8px;
            margin-bottom: 12px;
        }
        /* Nút bấm đồng bộ xanh QNU */
        .stButton > button[kind="primary"] {
            background-color: #0068C9 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.55rem 1.4rem !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 6px rgba(0, 104, 201, 0.25) !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #004F9A !important;
        }
        .stButton > button:not([kind="primary"]) {
            background-color: #FFFFFF !important;
            color: #0052A5 !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #CBD5E1;
        }
        .stTabs [data-baseweb="tab"] {
            color: #475569 !important;
            font-weight: 600 !important;
            padding: 8px 16px !important;
        }
        .stTabs [aria-selected="true"] {
            color: #0068C9 !important;
            border-bottom-color: #0068C9 !important;
        }
        textarea, input, [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        label, p, span, li, h2, h3, h4 {
            color: #1E293B;
        }
        #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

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

PRESETS = {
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


# ==============================================================================
# HEADER HERO
# ==============================================================================
st.markdown(
    """
    <div class="qnu-hero">
        <div class="qnu-badge">SEMINAR MACHINE LEARNING (2026IE46) • TRƯỜNG ĐẠI HỌC QUY NHƠN</div>
        <h1>Hệ thống Phân tích Cảm xúc Y tế Khả giải (Medical ABSA — XAI)</h1>
        <p>Sinh viên: <b>Ngô Gia Bảo</b> (MSSV: 4651130003 — Sư phạm Tin học K46) &nbsp;|&nbsp; GVHD: <b>TS. Lê Quang Hùng</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)

data_path = find_existing_file([
    "webmd_2000_samples.csv",
    os.path.join("data", "webmd_2000_samples.csv"),
    "webmd.csv",
    os.path.join("data", "webmd.csv"),
])
if data_path is None:
    st.error("Không tìm thấy tệp dữ liệu `webmd_2000_samples.csv` trong kho lưu trữ.")
    st.stop()

# ==============================================================================
# SIDEBAR TINH GỌN, DỄ HIỂU NGAY LẦN ĐẦU
# ==============================================================================
with st.sidebar:
    st.markdown("### Thiết lập đánh giá")
    selected_aspect_label = st.selectbox(
        "1. Chọn khía cạnh muốn phân tích:",
        list(ASPECT_INFO.keys()),
        help="Mô hình sẽ đánh giá cảm xúc của bệnh nhân theo đúng khía cạnh thuốc bạn chọn.",
    )
    col_y, aspect_key = ASPECT_INFO[selected_aspect_label]

    with st.expander("Kiểm thử nâng cao: Giả lập GĐ1", expanded=False):
        st.caption(
            "Mặc định hệ thống tự dự đoán Giai đoạn 1 (không rò rỉ dữ liệu). "
            "Chỉ chọn giả lập khi muốn kiểm tra xem Giai đoạn 2 có tự sửa sai được nếu GĐ1 đoán lệch hay không."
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

    st.markdown("---")
    st.markdown(
        f"**Thông tin dữ liệu huấn luyện**  \n"
        f"- Tệp nguồn: `{data_path}`  \n"
        f"- Quy mô: 2.000 phản hồi WebMD  \n"
        f"- Chia tập: 1.600 train / 400 test (`seed = 42`)"
    )

stage1_nlp, ours_lr, ours_dt, z_mean, df_test, live_metrics = load_and_train_models(
    data_path, col_y, aspect_key
)

# Khởi tạo session_state an toàn bằng callback (KHÔNG BAO GIỜ ghi đè câu người dùng gõ)
if "demo_text" not in st.session_state:
    st.session_state["demo_text"] = PRESETS["Ví dụ 1 — Có từ phủ định ('no nausea or headache')"]
if "preset_choice" not in st.session_state:
    st.session_state["preset_choice"] = "Ví dụ 1 — Có từ phủ định ('no nausea or headache')"
if "ground_truth_meta" not in st.session_state:
    st.session_state["ground_truth_meta"] = None


def on_preset_change():
    choice = st.session_state["preset_choice"]
    if choice in PRESETS:
        st.session_state["demo_text"] = PRESETS[choice]
        st.session_state["ground_truth_meta"] = None


def on_pick_random_sample():
    sample_row = df_test.sample(1).iloc[0]
    review_txt = str(sample_row["Reviews"])
    st.session_state["demo_text"] = review_txt
    st.session_state["preset_choice"] = "(Tự nhập văn bản)"
    st.session_state["ground_truth_meta"] = {
        "drug": str(sample_row.get("Drug", "N/A")),
        "true_label": int(sample_row[col_y]),
        "text": review_txt.strip(),
        "col_y": col_y,
    }


# ==============================================================================
# TABS CHÍNH
# ==============================================================================
tab1, tab2 = st.tabs([
    "1. Dự đoán & Giải thích trực tiếp",
    "2. Bảng kết quả, Biểu đồ & Công bằng (WebMD)",
])

with tab1:
    st.markdown(
        """
        <div class="flow-strip">
            <div class="flow-step"><span class="flow-num">1</span><span><b>Nhập phản hồi thuốc</b> (tiếng Anh chuẩn WebMD)</span></div>
            <span class="flow-arrow">→</span>
            <div class="flow-step"><span class="flow-num">2</span><span><b>Giai đoạn 1</b> đoán nhãn cảm xúc sơ bộ (ỹ)</span></div>
            <span class="flow-arrow">→</span>
            <div class="flow-step"><span class="flow-num">3</span><span><b>Giai đoạn 2</b> hiệu chỉnh &amp; giải thích bằng <b>SHAP / Luật cây</b></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="mode-note">
            <b>Minh bạch kỹ thuật:</b> Bản demo trực tiếp sử dụng mô hình <b>Chế độ B (Zero-Leakage 5-Fold OOF NLP — Macro-F1 = {live_metrics['lr_f1']:.4f}, ECE = {live_metrics['lr_ece']:.4f})</b>
            để chạy tức thì không cần API LLM trả phí. Toàn bộ kết quả đối sánh Chế độ A (Macro-F1 = <b>0.8863</b>) và Chế độ B được trình bày đầy đủ ở <b>Tab 2</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_sel, c_btn = st.columns([3.4, 1.1])
    with c_sel:
        st.selectbox(
            "Chọn nhanh một câu mẫu hoặc tự gõ phản hồi mới bên dưới:",
            ["(Tự nhập văn bản)"] + list(PRESETS.keys()),
            key="preset_choice",
            on_change=on_preset_change,
        )
    with c_btn:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        st.button(
            "Lấy 1 mẫu thật từ WebMD",
            use_container_width=True,
            on_click=on_pick_random_sample,
        )

    user_text = st.text_area(
        "Nội dung phản hồi của bệnh nhân (tiếng Anh):",
        key="demo_text",
        height=92,
    )

    run_clicked = st.button("Phân tích & Giải thích kết quả", type="primary")

    if run_clicked or "has_run_once" not in st.session_state:
        st.session_state["has_run_once"] = True
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung phản hồi bệnh nhân.")
        else:
            auto_v_llm = int(stage1_nlp.predict([user_text])[0])
            if stage1_mode == "Tự động (Zero-Leakage NLP)":
                v_llm_val = auto_v_llm
                source_short = "Tự động (Zero-Leakage NLP)"
            elif "−1" in stage1_mode:
                v_llm_val = -1
                source_short = "Giả lập thủ công (−1)"
            elif "(0)" in stage1_mode:
                v_llm_val = 0
                source_short = "Giả lập thủ công (0)"
            else:
                v_llm_val = 1
                source_short = "Giả lập thủ công (+1)"

            X_in = extract_text_features([user_text], aspect_key=aspect_key)
            X_in.insert(0, "v_llm", v_llm_val)

            lr_pred = int(ours_lr.predict(X_in)[0])
            lr_proba = ours_lr.predict_proba(X_in)[0]
            dt_pred = int(ours_dt.predict(X_in)[0])
            dt_proba = ours_dt.predict_proba(X_in)[0]

            scaler = ours_lr.named_steps["scaler"]
            clf = ours_lr.named_steps["clf"]
            z_in = scaler.transform(X_in)[0]
            cls_idx = int(np.where(clf.classes_ == lr_pred)[0][0])
            shap_contrib = clf.coef_[cls_idx] * (z_in - z_mean)

            # 1. KHUNG TÔ SÁNG TỪ KHÓA SONG NGỮ (TIẾNG ANH GỐC + GIẢI NGHĨA TIẾNG VIỆT)
            highlighted_html = highlight_evidence_html(user_text, aspect_key=aspect_key)
            vn_evidence_html = build_vietnamese_evidence_html(user_text, aspect_key=aspect_key)
            st.markdown(
                f"""
                <div class="evidence-box">
                    <div class="evidence-title">Bằng chứng từ vựng hệ thống trích xuất được từ câu phản hồi</div>
                    <div class="evidence-sub-lbl">Câu gốc (Tiếng Anh — WebMD):</div>
                    <div class="evidence-text">{highlighted_html}</div>
                    <div class="evidence-vn-box">
                        <div class="evidence-sub-lbl" style="color:#0369A1;">Diễn giải bằng tiếng Việt:</div>
                        {vn_evidence_html}
                    </div>
                    <div class="legend-row">
                        <span><span class="tok-pos">Từ tích cực</span></span>
                        <span><span class="tok-neg">Từ tiêu cực / triệu chứng</span></span>
                        <span><span class="tok-negation">Từ phủ định</span></span>
                        <span><span class="tok-asp">Từ khóa đúng khía cạnh</span></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Nếu đang xem mẫu thật lấy từ tập kiểm thử WebMD -> hiện thanh đối chiếu Nhãn thực tế vs Dự đoán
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
                st.markdown(
                    f"""
                    <div class="gt-banner">
                        <div>
                            <b>Mẫu kiểm thử thật từ WebMD</b> — Thuốc: <b>{html.escape(gt['drug'])}</b> &nbsp;|&nbsp;
                            Nhãn bệnh nhân chấm thực tế: <b style="color:{LABEL_COLOR[true_lbl]};">{LABEL_MAP[true_lbl]}</b>
                        </div>
                        <div style="display:flex; gap:8px; flex-wrap:wrap;">{lr_match}{dt_match}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 2. 3 THẺ KPI THEO LUỒNG BƯỚC 1 -> BƯỚC 2A / 2B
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
                st.markdown(
                    f"""
                    <div class="result-card" style="border-left: 4px solid #0068C9;">
                        <div class="card-title">Bước 1 • Dự đoán sơ bộ (GĐ1)</div>
                        <div class="card-value" style="color:{LABEL_COLOR[v_llm_val]};">{LABEL_MAP[v_llm_val]}</div>
                        <div class="card-sub">Nguồn: <b>{source_short}</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="result-card" style="border-left: 4px solid {LABEL_COLOR[lr_pred]};">
                        <div class="card-title">Bước 2A • Hiệu chỉnh Tuyến tính (Ours-LR)</div>
                        <div class="card-value" style="color:{LABEL_COLOR[lr_pred]};">{LABEL_MAP[lr_pred]}</div>
                        <div class="card-sub">Độ tin cậy Softmax: <b>{np.max(lr_proba)*100:.1f}%</b><br/>{lr_status}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""
                    <div class="result-card" style="border-left: 4px solid {LABEL_COLOR[dt_pred]};">
                        <div class="card-title">Bước 2B • Luật cây quyết định (Ours-DT)</div>
                        <div class="card-value" style="color:{LABEL_COLOR[dt_pred]};">{LABEL_MAP[dt_pred]}</div>
                        <div class="card-sub">Độ tin cậy nút lá: <b>{np.max(dt_proba)*100:.1f}%</b><br/>{dt_status}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

            # 3. HAI CỘT GIẢI THÍCH XAI ĐÓNG KHUNG ĐỒNG NHẤT
            col_l, col_r = st.columns([1.15, 1.0])

            with col_l:
                with st.container(border=True):
                    st.markdown(
                        """
                        <div class="panel-heading">Vì sao Ours-LR chọn kết quả này? (Biểu đồ SHAP)</div>
                        <div class="panel-caption">Thanh <b>xanh dương</b> đẩy dự đoán ủng hộ kết quả cuối; thanh <b>đỏ</b> kéo ngược lại.</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    shap_df = pd.DataFrame({
                        "Nhãn": [FEATURE_SHORT_VN[c] for c in FEATURE_COLS],
                        "SHAP": shap_contrib,
                    }).sort_values("SHAP", key=np.abs, ascending=True)

                    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
                    fig.patch.set_facecolor("#FFFFFF")
                    ax.set_facecolor("#FFFFFF")
                    bar_colors = ["#0068C9" if v >= 0 else "#DC2626" for v in shap_df["SHAP"]]
                    bars = ax.barh(shap_df["Nhãn"], shap_df["SHAP"], color=bar_colors, height=0.60)
                    ax.axvline(0, color="#334155", linewidth=0.9)
                    for bar, val in zip(bars, shap_df["SHAP"]):
                        offset = 0.02 if val >= 0 else -0.02
                        ha = "left" if val >= 0 else "right"
                        ax.text(
                            val + offset,
                            bar.get_y() + bar.get_height() / 2,
                            f"{val:+.2f}",
                            va="center",
                            ha=ha,
                            fontsize=7.8,
                            color="#334155",
                            fontweight="bold",
                        )
                    max_abs = max(0.3, float(np.max(np.abs(shap_df["SHAP"]))))
                    ax.set_xlim(-max_abs * 1.25, max_abs * 1.28)
                    ax.set_xlabel(f"Mức đóng góp SHAP vào lớp {LABEL_MAP[lr_pred]}", fontsize=8.8, color="#334155")
                    ax.tick_params(colors="#1E293B", labelsize=8.3)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.spines["left"].set_color("#CBD5E1")
                    ax.spines["bottom"].set_color("#CBD5E1")
                    ax.grid(axis="x", linestyle="--", color="#E2E8F0")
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
                        f"<div class='rule-leaf' style='background:{LABEL_BG[leaf_cls]}; color:{LABEL_COLOR[leaf_cls]};'>"
                        f"→ Kết luận cuối tại nút lá: {LABEL_MAP[leaf_cls]} ({np.max(dt_proba)*100:.1f}%)</div>"
                    )
                    st.markdown(
                        f"""
                        <div class="panel-heading">Cách cây quyết định Ours-DT suy luận (Luật IF–THEN)</div>
                        <div class="panel-caption">Mỗi nhánh kiểm tra một đặc trưng cụ thể trước khi chốt nhãn cảm xúc.</div>
                        {steps_html}
                        {leaf_html}
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown("**So sánh xác suất 3 lớp giữa Ours-LR và Ours-DT**")
                    prob_df = pd.DataFrame({
                        "Lớp cảm xúc": ["Tiêu cực (−1)", "Trung tính (0)", "Tích cực (+1)"],
                        "Ours-LR (%)": [f"{p*100:.1f}%" for p in lr_proba],
                        "Ours-DT (%)": [f"{p*100:.1f}%" for p in dt_proba],
                    })
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)

            with st.expander("Xem chi tiết bảng số liệu 9 đặc trưng Φ trích xuất từ câu vừa nhập"):
                feat_table = pd.DataFrame({
                    "Đặc trưng": [FEATURE_SHORT_VN[c] for c in FEATURE_COLS],
                    "Giá trị thực tế": [X_in.iloc[0][c] for c in FEATURE_COLS],
                    "Đóng góp SHAP": np.round(shap_contrib, 4),
                })
                st.dataframe(feat_table, use_container_width=True, hide_index=True)

with tab2:
    st.markdown("#### Chỉ số thực nghiệm trọng tâm trên tập kiểm thử WebMD (n = 400, seed = 42)")
    s1, s2, s3, s4 = st.columns(4)
    kpi_cards = [
        (s1, "Ours-LR (Chế độ A)", "0.8863", "Macro-F1 | Acc 90.75% (+0.3534 vs SVM)", "#0068C9"),
        (s2, "Độ hiệu chuẩn Ours-DT", "0.0254", "ECE thấp hơn 4 lần so với Ours-LR (0.1061)", "#16A34A"),
        (s3, "Ours-LR (Zero-Leakage)", f"{live_metrics['lr_f1']:.4f}", f"Chế độ B (5-Fold OOF) | ECE {live_metrics['lr_ece']:.4f}", "#0284C7"),
        (s4, "Chênh lệch công bằng tuổi", "9.80 điểm %", "Nhóm 35–44 (0.9323) vs 25–34 (0.8343)", "#D97706"),
    ]
    for col_box, title, val, sub, color in kpi_cards:
        with col_box:
            st.markdown(
                f"""
                <div class="result-card" style="border-top: 3px solid {color};">
                    <div class="card-title">{title}</div>
                    <div class="card-value" style="color:{color};">{val}</div>
                    <div class="card-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Hiển thị 2 biểu đồ thực nghiệm Colab độ phân giải cao (nếu có trong kho)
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
        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
        st.markdown("#### Biểu đồ thực nghiệm trực quan (Xuất từ Notebook Colab)")
        fc1, fc2 = st.columns(2)
        if fig1_path:
            with fc1:
                with st.container(border=True):
                    st.image(fig1_path, caption="Hình 4.1 — Ma trận nhầm lẫn Ours-LR (chuẩn hóa) và Ours-DT (max_depth = 4)", use_container_width=True)
        if fig2_path:
            with fc2:
                with st.container(border=True):
                    st.image(fig2_path, caption="Hình 4.2 — Tầm quan trọng đặc trưng trung bình Mean |SHAP| (Ours-LR)", use_container_width=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    for title, fname in [
        ("Bảng 4.1 — Đối sánh 8 cấu hình mô hình & Hiệu chuẩn xác suất", "ket_qua_doi_sanh_webmd.csv"),
        ("Bảng 4.2 — Nghiên cứu cắt bỏ đặc trưng (Ablation Study)", "ket_qua_ablation_webmd.csv"),
        ("Bảng 4.3 — Mở rộng Đa khía cạnh WebMD (Satisfaction / Effectiveness / EaseofUse)", "ket_qua_da_khia_canh_webmd.csv"),
        ("Bảng 4.4 — Kiểm toán Công bằng phân nhóm (Giới tính & Độ tuổi)", "ket_qua_cong_bang_phan_nhom.csv"),
    ]:
        fpath = find_existing_file([fname, os.path.join("results", fname)])
        if fpath:
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(fpath), use_container_width=True, hide_index=True)

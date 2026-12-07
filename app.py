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
# CẤU HÌNH TRANG & TÁI LẬP (REPRODUCIBILITY)
# ==============================================================================
st.set_page_config(
    page_title="ABSA Y tế Khả giải (2026IE46) — Ngô Gia Bảo",
    page_icon="🩺",
    layout="wide",
)

RANDOM_STATE = 42
FEATURE_COLS = [
    "v_llm", "pos_cnt", "neg_cnt", "diff_cnt",
    "v_neg", "v_asp", "len", "excl_cnt", "upper_cnt"
]
FEATURE_LABELS_VN = {
    "v_llm": "Cảm xúc sơ bộ Giai đoạn 1 (v_llm)",
    "pos_cnt": "Số từ tích cực y tế (pos_cnt)",
    "neg_cnt": "Số từ tiêu cực / triệu chứng (neg_cnt)",
    "diff_cnt": "Hiệu số từ tích cực − tiêu cực (diff_cnt)",
    "v_neg": "Cờ từ phủ định (v_neg)",
    "v_asp": "Số từ khóa đặc thù khía cạnh (v_asp)",
    "len": "Độ dài văn bản (len)",
    "excl_cnt": "Số dấu chấm than (excl_cnt)",
    "upper_cnt": "Số từ viết hoa nhấn mạnh (upper_cnt)",
}
LABEL_MAP = {-1: "Tiêu cực (−1)", 0: "Trung tính (0)", 1: "Tích cực (+1)"}
LABEL_COLOR = {-1: "#C62828", 0: "#EF6C00", 1: "#2E7D32"}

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
ASPECT_INFO = {
    "Satisfaction / Side Effects (Mức độ hài lòng & Tác dụng phụ)": ("y_satisfaction", "side_effects"),
    "Effectiveness (Hiệu quả điều trị)": ("y_effectiveness", "effectiveness"),
    "Ease of Use (Mức độ dễ sử dụng)": ("y_easeofuse", "ease_of_use"),
}
TOKEN_RE = re.compile(r"[a-zA-Z']+")


def find_data_path():
    candidates = [
        "webmd_2000_samples.csv",
        os.path.join("data", "webmd_2000_samples.csv"),
        "webmd.csv",
        os.path.join("data", "webmd.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def map_rating_to_sentiment(val):
    val = float(val)
    if val <= 2:
        return -1
    if val == 3:
        return 0
    return 1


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


@st.cache_resource(show_spinner="Đang nạp dữ liệu WebMD và huấn luyện mô hình Ours-LR & Ours-DT...")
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

    # Giai đoạn 1 không rò rỉ dữ liệu (Zero-Leakage 5-Fold OOF NLP) để suy luận trực tiếp văn bản mới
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

    # Trung bình đặc trưng đã chuẩn hóa dùng cho SHAP tuyến tính: phi_i,c = w_i,c * (z_i - E[z_i])
    X_tr_scaled = ours_lr.named_steps["scaler"].transform(X_tr)
    z_mean = np.mean(X_tr_scaled, axis=0)

    lr_pred = ours_lr.predict(X_te)
    lr_proba = ours_lr.predict_proba(X_te)
    dt_pred = ours_dt.predict(X_te)
    dt_proba = ours_dt.predict_proba(X_te)

    metrics = {
        "lr_f1": round(f1_score(y_test, lr_pred, average="macro"), 4),
        "lr_acc": round(accuracy_score(y_test, lr_pred), 4),
        "lr_ece": round(compute_ece(y_test, lr_proba), 4),
        "dt_f1": round(f1_score(y_test, dt_pred, average="macro"), 4),
        "dt_acc": round(accuracy_score(y_test, dt_pred), 4),
        "dt_ece": round(compute_ece(y_test, dt_proba), 4),
    }

    return stage1_nlp, ours_lr, ours_dt, z_mean, df_test, metrics


def get_dt_decision_path(dt_model, x_df):
    tree = dt_model.tree_
    node_indicator = dt_model.decision_path(x_df)
    node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
    steps = []
    x_row = x_df.iloc[0]
    for nid in node_ids:
        if tree.feature[nid] != -2:  # not a leaf
            fname = FEATURE_COLS[tree.feature[nid]]
            thresh = tree.threshold[nid]
            val = x_row[fname]
            op = "<=" if val <= thresh else ">"
            steps.append(f"`{fname}` = **{val}** {op} {thresh:.2f}")
        else:
            counts = tree.value[nid][0]
            pred_cls = dt_model.classes_[int(np.argmax(counts))]
            steps.append(f"**→ Kết luận lá cây:** {LABEL_MAP[int(pred_cls)]}")
    return steps


# ==============================================================================
# GIAO DIỆN CHÍNH
# ==============================================================================
st.markdown(
    """
    <div style="background-color:#0068C9; padding:18px 24px; border-radius:10px; color:white; margin-bottom:18px;">
        <h2 style="margin:0; color:#FFD954;">🩺 DEMO PHÂN TÍCH CẢM XÚC Y TẾ KHẢ GIẢI (MEDICAL ABSA — XAI)</h2>
        <p style="margin:6px 0 0 0; font-size:15px;">
            Học phần <b>Seminar Machine Learning (2026IE46)</b> — Sinh viên: <b>Ngô Gia Bảo (4651130003)</b> — Lớp: Sư phạm Tin học K46 — GVHD: <b>TS. Lê Quang Hùng</b>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

data_path = find_data_path()
if data_path is None:
    st.error(
        "Không tìm thấy tệp `webmd_2000_samples.csv` (hoặc `webmd.csv`) trong thư mục hiện tại hoặc thư mục `data/`. "
        "Vui lòng đặt tệp dữ liệu cùng thư mục với `app.py` rồi tải lại trang."
    )
    st.stop()

# Sidebar cấu hình
with st.sidebar:
    st.header("Cấu hình Demo")
    selected_aspect_label = st.selectbox("1. Chọn khía cạnh đánh giá:", list(ASPECT_INFO.keys()))
    col_y, aspect_key = ASPECT_INFO[selected_aspect_label]

    stage1_mode = st.radio(
        "2. Nguồn dự đoán Giai đoạn 1 (ỹ):",
        [
            "Tự động (Zero-Leakage NLP Stage 1)",
            "Giả lập LLM Giai đoạn 1 = Tiêu cực (−1)",
            "Giả lập LLM Giai đoạn 1 = Trung tính (0)",
            "Giả lập LLM Giai đoạn 1 = Tích cực (+1)",
        ],
        help="Chọn chế độ giả lập để minh họa cơ chế hiệu chỉnh ở Giai đoạn 2 khi LLM đoán lệch.",
    )

    st.markdown("---")
    st.caption(f"Dữ liệu đang dùng: `{data_path}` (2.000 mẫu chuẩn hóa, chia 1.600/400, seed = 42)")

stage1_nlp, ours_lr, ours_dt, z_mean, df_test, live_metrics = load_and_train_models(
    data_path, col_y, aspect_key
)

tab1, tab2 = st.tabs([
    "🔍 Dự đoán & Giải thích XAI trực tiếp",
    "📊 Bảng Kết quả Thực nghiệm & Công bằng (WebMD)",
])

with tab1:
    st.subheader("Nhập phản hồi đánh giá thuốc của bệnh nhân (tiếng Anh — chuẩn WebMD)")

    presets = {
        "Ví dụ 1 — Đảo ngược cực tính phủ định (Slide 5)": (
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

    col_p1, col_p2 = st.columns([3, 1])
    with col_p1:
        chosen_preset = st.selectbox(
            "Chọn nhanh ví dụ minh họa hoặc tự nhập bên dưới:",
            ["(Tự nhập văn bản)"] + list(presets.keys()),
        )
    with col_p2:
        st.write("")
        st.write("")
        pick_random = st.button("🎲 Lấy 1 mẫu thật từ WebMD")

    if "demo_text" not in st.session_state:
        st.session_state["demo_text"] = presets["Ví dụ 1 — Đảo ngược cực tính phủ định (Slide 5)"]

    if pick_random:
        sample_row = df_test.sample(1).iloc[0]
        st.session_state["demo_text"] = str(sample_row["Reviews"])
        st.info(
            f"Mẫu thật từ tập kiểm thử WebMD — Thuốc: **{sample_row.get('Drug', 'N/A')}** | "
            f"Nhãn thực tế ({col_y}): **{LABEL_MAP[int(sample_row[col_y])]}**"
        )
    elif chosen_preset != "(Tự nhập văn bản)":
        st.session_state["demo_text"] = presets[chosen_preset]

    user_text = st.text_area("Nội dung phản hồi bệnh nhân:", value=st.session_state["demo_text"], height=110)

    if st.button("🚀 Phân tích & Giải thích SHAP / Luật Cây", type="primary"):
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung phản hồi bệnh nhân.")
        else:
            # 1. Dự đoán Giai đoạn 1
            auto_v_llm = int(stage1_nlp.predict([user_text])[0])
            if stage1_mode == "Tự động (Zero-Leakage NLP Stage 1)":
                v_llm_val = auto_v_llm
            elif "−1" in stage1_mode:
                v_llm_val = -1
            elif "(0)" in stage1_mode:
                v_llm_val = 0
            else:
                v_llm_val = 1

            # 2. Trích xuất vector 9 đặc trưng Φ
            X_in = extract_text_features([user_text], aspect_key=aspect_key)
            X_in.insert(0, "v_llm", v_llm_val)

            # 3. Dự đoán Giai đoạn 2 (Ours-LR và Ours-DT)
            lr_pred = int(ours_lr.predict(X_in)[0])
            lr_proba = ours_lr.predict_proba(X_in)[0]
            dt_pred = int(ours_dt.predict(X_in)[0])
            dt_proba = ours_dt.predict_proba(X_in)[0]

            # 4. Tính đóng góp SHAP tuyến tính chính xác cho lớp dự đoán: phi_i,c = w_i,c * (z_i - E[z_i])
            scaler = ours_lr.named_steps["scaler"]
            clf = ours_lr.named_steps["clf"]
            z_in = scaler.transform(X_in)[0]
            cls_idx = int(np.where(clf.classes_ == lr_pred)[0][0])
            shap_contrib = clf.coef_[cls_idx] * (z_in - z_mean)

            st.markdown("### Kết quả dự đoán Hai Giai đoạn")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Giai đoạn 1 (Nhãn sơ bộ ỹ)", LABEL_MAP[v_llm_val])
            with c2:
                st.markdown(
                    f"**Giai đoạn 2 — Ours-LR (Chuẩn hóa):**  \n"
                    f"<span style='font-size:22px; font-weight:bold; color:{LABEL_COLOR[lr_pred]};'>"
                    f"{LABEL_MAP[lr_pred]}</span> (Độ tin cậy: **{np.max(lr_proba)*100:.1f}%**)",
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f"**Giai đoạn 2 — Ours-DT (max_depth = 4):**  \n"
                    f"<span style='font-size:22px; font-weight:bold; color:{LABEL_COLOR[dt_pred]};'>"
                    f"{LABEL_MAP[dt_pred]}</span> (Độ tin cậy: **{np.max(dt_proba)*100:.1f}%**)",
                    unsafe_allow_html=True,
                )

            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("#### Giải thích định lượng SHAP tuyến tính (Ours-LR)")
                shap_df = pd.DataFrame({
                    "Đặc trưng": FEATURE_COLS,
                    "SHAP": shap_contrib,
                }).sort_values("SHAP", key=np.abs, ascending=True)

                fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=140)
                colors = ["#0068C9" if v >= 0 else "#C62828" for v in shap_df["SHAP"]]
                ax.barh(shap_df["Đặc trưng"], shap_df["SHAP"], color=colors, edgecolor="#000000", linewidth=0.5)
                ax.axvline(0, color="#000000", linewidth=0.8)
                ax.set_xlabel(f"Đóng góp SHAP vào log-odds lớp {LABEL_MAP[lr_pred]}", fontsize=9)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(axis="x", linestyle="--", alpha=0.4)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_right:
                st.markdown("#### Phân bố xác suất 3 lớp (Ours-LR vs Ours-DT)")
                prob_df = pd.DataFrame({
                    "Lớp cảm xúc": ["Tiêu cực (−1)", "Trung tính (0)", "Tích cực (+1)"],
                    "Ours-LR (%)": np.round(lr_proba * 100, 2),
                    "Ours-DT (%)": np.round(dt_proba * 100, 2),
                })
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

                st.markdown("#### Đường đi luật quyết định IF–THEN (Ours-DT)")
                for step_i, step_txt in enumerate(get_dt_decision_path(ours_dt, X_in), start=1):
                    st.markdown(f"{step_i}. {step_txt}")

            with st.expander("Xem chi tiết vector 9 đặc trưng Φ trích xuất từ câu vừa nhập"):
                feat_table = pd.DataFrame({
                    "Mã đặc trưng": FEATURE_COLS,
                    "Ý nghĩa": [FEATURE_LABELS_VN[c] for c in FEATURE_COLS],
                    "Giá trị thực tế": [X_in.iloc[0][c] for c in FEATURE_COLS],
                    "Đóng góp SHAP": np.round(shap_contrib, 4),
                })
                st.dataframe(feat_table, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Tổng hợp kết quả thực nghiệm chính thức trên WebMD (n_test = 400, seed = 42)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ours-LR Chế độ A (Macro-F1)", "0.8863", "+0.0570 vs bản cũ")
    m2.metric("Ours-DT Chế độ A (ECE)", "0.0254", "Tốt hơn 4x LR")
    m3.metric("Ours-LR Chế độ B (OOF)", f"{live_metrics['lr_f1']:.4f}", f"ECE: {live_metrics['lr_ece']:.4f}")
    m4.metric("Chênh lệch tuổi (Fairness)", "9.80 điểm %", "35–44 vs 25–34")

    csv_files = [
        ("Bảng 4.1 — Đối sánh 8 cấu hình mô hình & Hiệu chuẩn xác suất", "ket_qua_doi_sanh_webmd.csv"),
        ("Bảng 4.2 — Nghiên cứu cắt bỏ (Ablation Study)", "ket_qua_ablation_webmd.csv"),
        ("Bảng 4.3 — Mở rộng Đa khía cạnh WebMD", "ket_qua_da_khia_canh_webmd.csv"),
        ("Bảng 4.4 — Kiểm toán Công bằng phân nhóm (Sex & Age)", "ket_qua_cong_bang_phan_nhom.csv"),
    ]
    for title, fname in csv_files:
        fpath = fname if os.path.exists(fname) else os.path.join("results", fname)
        if os.path.exists(fpath):
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(fpath), use_container_width=True, hide_index=True)

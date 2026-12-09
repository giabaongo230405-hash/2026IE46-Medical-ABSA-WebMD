# Kết hợp Mô hình Ngôn ngữ Lớn và Mô hình Khả giải cho Phân tích Cảm xúc theo Khía cạnh trong Lĩnh vực Y tế (WebMD)

> **Web Demo trực tiếp (Streamlit):** [https://2026ie46-medical-absa-webmd-kkfyqkqemszbasmzudgvat.streamlit.app](https://www.google.com/search?q=https://2026ie46-medical-absa-webmd-kkfyqkqemszbasmzudgvat.streamlit.app)

Repository mã nguồn và dữ liệu thực nghiệm phục vụ Tiểu luận cuối kỳ học phần **Seminar Machine Learning (Mã học phần: 2026IE46)** tại **Khoa Sư phạm, Trường Đại học Quy Nhơn**.

## Thông tin học phần & Tác giả

* **Sinh viên thực hiện:** Ngô Gia Bảo (MSSV: `4651130003`)

* **Lớp / Ngành:** Sư phạm Tin học K46 — Khoa Sư phạm, Trường Đại học Quy Nhơn

* **Giảng viên hướng dẫn:** TS. Lê Quang Hùng

* **Bài báo trọng tâm:** Zhang et al. (2025), *Combining large language models with interpretable models for explainable aspect-based sentiment analysis in the medical domain*, *Journal of King Saud University – Computer and Information Sciences*, 37:175.

* **Khung kiểm toán đối chiếu:** Kim & Bartolini (2026), *Reframing sentiment analysis in the LLM Era: a comprehensive review of methods, evaluation, and sustainability*, *Artificial Intelligence Review*.

## Cấu trúc kho lưu trữ

Toàn bộ tệp được đặt tại thư mục gốc để Google Colab và Streamlit Cloud nạp trực tiếp không lỗi đường dẫn, chia thành **4 nhóm chức năng rõ ràng**:

| Nhóm chức năng | Tên tệp | Vai trò & Nội dung chính |
| :--- | :--- | :--- |
| **1. Web Demo (Streamlit)** | [`app.py`](app.py) | Ứng dụng **Medical ABSA — XAI Studio v6.0** (chấm 3 khía cạnh, song ngữ Việt/Anh, SHAP, luật cây CART, phân tích hàng loạt CSV) |
| | [`.streamlit/config.toml`](.streamlit/config.toml) | Khóa giao diện nền sáng (Light Mode) đồng bộ trên Streamlit Cloud |
| **2. Mã nguồn & Cài đặt** | [`Thuc_nghiem_ABSA_Y_te_WebMD_2026IE46_Ngo_Gia_Bao.ipynb`](Thuc_nghiem_ABSA_Y_te_WebMD_2026IE46_Ngo_Gia_Bao.ipynb) | Notebook thực nghiệm hoàn chỉnh (18 cell, đã chạy sạch trên Google Colab) |
| | [`requirements.txt`](requirements.txt) | Danh sách thư viện Python cho cả Colab và Streamlit |
| | [`README.md`](README.md) | Tài liệu mô tả, hướng dẫn tái lập và tổng hợp kết quả |
| **3. Dữ liệu Thực nghiệm** | [`webmd_2000_samples.csv`](webmd_2000_samples.csv) | 2.000 mẫu chuẩn hóa trích từ `webmd.csv` gốc (138.296 dòng) để tái lập 100% |
| **4. Kết quả & Biểu đồ** | [`ket_qua_doi_sanh_webmd.csv`](ket_qua_doi_sanh_webmd.csv) | Bảng 4.1 — Đối sánh 8 cấu hình mô hình (Macro-F1, Accuracy, ECE, Brier) |
| | [`ket_qua_ablation_webmd.csv`](ket_qua_ablation_webmd.csv) | Bảng 4.2 — Nghiên cứu cắt bỏ đặc trưng (Ablation Study) |
| | [`ket_qua_da_khia_canh_webmd.csv`](ket_qua_da_khia_canh_webmd.csv) | Bảng 4.3 — Đánh giá đồng thời 3 khía cạnh WebMD |
| | [`ket_qua_cong_bang_phan_nhom.csv`](ket_qua_cong_bang_phan_nhom.csv) | Bảng 4.4 — Kiểm toán công bằng phân nhóm (Sex, Age) |
| | [`confusion_matrix_ours_lr_dt.png`](confusion_matrix_ours_lr_dt.png) | Hình 4.1 — Ma trận nhầm lẫn của Ours-LR và Ours-DT |
| | [`shap_importance_ours_lr.png`](shap_importance_ours_lr.png) | Hình 4.2 — Tầm quan trọng đặc trưng trung bình Mean \|SHAP\| |

> **Lưu ý về tệp dữ liệu `webmd.csv`:** Tệp gốc gồm **138.296 dòng** và 12 cột (`Age`, `Condition`, `Date`, `Drug`, `DrugId`, `EaseofUse`, `Effectiveness`, `Reviews`, `Satisfaction`, `Sex`, `Sides`, `UsefulCount`) từ bộ **WebMD Drug Reviews (Kaggle)**. Thực nghiệm lọc các dòng không khuyết trên 4 trường thiết yếu, lấy **2.000 mẫu đầu tiên** (822 Tiêu cực, 283 Trung tính, 895 Tích cực) và chia phân tầng 80/20 (**1.600 huấn luyện / 400 kiểm thử**, `RANDOM_STATE = 42`) nhằm khớp đúng quy mô 2.000 đánh giá WebMD của bài báo gốc Zhang et al. (2025). Do tệp `webmd.csv` gốc nặng \~169 MB (vượt giới hạn 100 MB/tệp của GitHub), kho lưu trực tiếp tệp chuẩn hóa `webmd_2000_samples.csv` để tái lập tức thì 100% đến 4 chữ số thập phân; toàn bộ tệp dữ liệu gốc đầy đủ (138.296 bản ghi) được chia sẻ qua Google Drive tại [link tải webmd.csv gốc](https://drive.google.com/file/d/1xKZl6ckfFoK_G3OV5Ex9JZ6Q7M5z0TbS/view?usp=sharing).

## Chạy ứng dụng Web Demo trực tiếp hoặc cục bộ

* **Truy cập trực tuyến (không cần cài đặt):** [Medical ABSA — XAI Studio (Streamlit)](https://www.google.com/search?q=https://2026ie46-medical-absa-webmd-kkfyqkqemszbasmzudgvat.streamlit.app) — hỗ trợ phân tích đồng thời 3 khía cạnh y tế, nhập song ngữ Việt/Anh, giải thích SHAP & Luật cây CART, và phân tích hàng loạt theo tệp CSV.

* **Chạy cục bộ trên máy cá nhân:**

  ```
  pip install -r requirements.txt
  streamlit run app.py
  
  ```

## Hướng dẫn chạy tái lập thực nghiệm

### Cách 1: Chạy trực tiếp trên Google Colab (Khuyến nghị)

1. Tải tệp `Thuc_nghiem_ABSA_Y_te_WebMD_2026IE46_Ngo_Gia_Bao.ipynb` lên [Google Colab](https://colab.research.google.com/).

2. Chạy lần lượt từ Ô 1 đến Ô 10 (`Runtime` → `Run all`). Khi đến Ô nạp dữ liệu, tải lên tệp `webmd.csv` từ thư mục `data/`.

3. Toàn bộ bảng kết quả (4 tệp `.csv`) và 2 biểu đồ (`.png`) sẽ được sinh tự động và hiển thị trực tiếp trong notebook.

### Cách 2: Chạy trên máy cá nhân (Python 3.10+)

```
pip install -r requirements.txt
jupyter notebook Thuc_nghiem_ABSA_Y_te_WebMD_2026IE46_Ngo_Gia_Bao.ipynb

```

*(Đặt tệp `webmd.csv` cùng thư mục với notebook hoặc cập nhật biến `DATA_PATH` ở Ô nạp dữ liệu.)*

## Tóm tắt kết quả thực nghiệm chính (n_test = 400, `RANDOM_STATE = 42`)

### 1. Đối sánh 8 cấu hình mô hình & Hiệu chuẩn xác suất

| Mô hình | Macro-F1 | Accuracy | Recall (+1) | F1 (+1) | ECE | Brier | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Baseline: TF-IDF + SVM | 0.5329 | 0.6200 | 0.6760 | 0.6836 | — | — | 
| Baseline: TF-IDF + XGBoost | 0.5296 | 0.6350 | 0.7654 | 0.6990 | 0.0154 | 0.5015 | 
| Stage 1 Only (Mô phỏng 85% — Chế độ A) | 0.8863 | 0.9075 | 0.9218 | 0.9322 | — | — | 
| **Ours-LR (Chuẩn hóa — Chế độ A)** | **0.8863** | **0.9075** | **0.9218** | **0.9322** | **0.1061** | **0.2048** | 
| **Ours-DT (max_depth=4 — Chế độ A)** | **0.8779** | **0.9025** | **0.9218** | **0.9270** | **0.0254** | **0.1742** | 
| Stage 1 Only (NLP OOF — Chế độ B) | 0.5571 | 0.6200 | 0.6760 | 0.6875 | — | — | 
| Ours-LR (Chuẩn hóa — Chế độ B) | 0.5510 | 0.6125 | 0.6704 | 0.6838 | 0.0751 | 0.5641 | 
| Ours-DT (max_depth=4 — Chế độ B) | 0.4640 | 0.6325 | 0.8101 | 0.6988 | 0.0607 | 0.5159 | 

### 2. Giải thích SHAP, Cắt bỏ, Đa khía cạnh & Công bằng phân nhóm

* **SHAP Perturbation Faithfulness (Ours-LR Chế độ A):** Độ chính xác gốc **90,75%** → bỏ top-1 còn **16,00%** (−74,75 điểm %) → bỏ top-2 còn **14,75%** (−76,00 điểm %).

* **Ablation Study (WebMD Chế độ A):** Bỏ cảm xúc LLM (`v_llm`) làm Macro-F1 rơi từ **0,8863** xuống **0,4008** (−0,4856).

* **Mở rộng đa khía cạnh WebMD (Ours-LR Macro-F1):** `Satisfaction` **0,9095**, `Effectiveness` **0,9032**, `Ease of Use` **0,8719** (đều vượt `Ours-DT`).

* **Kiểm toán công bằng phân nhóm (Subgroup Fairness):** Chênh lệch theo giới tính (`Sex`) là **1,59 điểm %** (Nữ 0,8933 vs Nam 0,8774); chênh lệch theo độ tuổi (`Age`) lên tới **9,80 điểm %** (35–44 tuổi: **0,9323** vs 25–34 tuổi: **0,8343** và 55–64 tuổi: **0,8384**).

## Tài liệu tham khảo chính

1. Zhang, Y., Wen, S., Zhu, Y., Li, Z., & Wang, X. (2025). Combining large language models with interpretable models for explainable aspect-based sentiment analysis in the medical domain. *Journal of King Saud University – Computer and Information Sciences*, 37, 175. https://doi.org/10.1007/s44443-025-00194-0

2. Kim, Y., & Bartolini, I. (2026). Reframing sentiment analysis in the LLM Era: a comprehensive review of methods, evaluation, and sustainability. *Artificial Intelligence Review*. https://doi.org/10.1007/s10462-026-11684-6
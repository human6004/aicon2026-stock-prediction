# AICON 2026 — HOSE Stock Trend Prediction

Mã nguồn, dữ liệu và tài liệu kèm theo bài nộp cho **EAI AICON 2026** (The 6th EAI International Conference on Artificial Intelligence for Communications and Networks, 20–22/11/2026, Phú Quốc, An Giang, Việt Nam).

Chủ đề: hệ thống hỗ trợ dự báo xu hướng ngắn hạn cổ phiếu sàn HOSE bằng Machine Learning, kèm chatbot Action Decision dựa trên LLM và web demo Flask.

## Bài toán

Phân loại nhị phân: một mã cổ phiếu có tăng hơn `1%` trong `5` phiên giao dịch tiếp theo hay không (`UP` / `NOT_UP`).

## Kết quả trên TEST (snapshot đã publish)

Model được chọn: Random Forest, decision threshold `0.48`.

| Chỉ số | Giá trị |
| --- | --- |
| Accuracy | 0.558 |
| Precision (UP) | 0.328 |
| Recall (UP) | 0.630 |
| F1 (UP) | 0.431 |
| F1 (NOT_UP) | 0.639 |

Baseline cùng TEST split: `Always UP` cho F1(UP) = 0.420 (accuracy 0.266), `Always NOT_UP` cho accuracy 0.734 nhưng F1(UP) = 0. Số liệu gốc ở [reports/final_model_evaluation.csv](stock-prediction-ml/reports/final_model_evaluation.csv); mốc split thực tế của snapshot ở [models/model_metadata.json](stock-prediction-ml/models/model_metadata.json).

## Cấu trúc repo

```text
shared_dataset/         dữ liệu HOSE thô dùng chung + roadmap đề tài
stock-prediction-ml/    toàn bộ hệ thống: pipeline ML, Flask web, chatbot, test, báo cáo
```

- [shared_dataset/hose_stock_raw.csv](shared_dataset/hose_stock_raw.csv) — dữ liệu giá HOSE thô (24 MB), đầu vào của pipeline.
- [shared_dataset/roadmap_nien_luan_HOSE_5_phien.md](shared_dataset/roadmap_nien_luan_HOSE_5_phien.md) — roadmap và định nghĩa bài toán.
- [stock-prediction-ml/README.md](stock-prediction-ml/README.md) — hướng dẫn cài đặt, chạy pipeline, chạy test, chạy web. **Đọc file này trước khi chạy code.**

## Tài liệu

| Tài liệu | Nội dung |
| --- | --- |
| [GIAI_THICH_PROJECT.md](stock-prediction-ml/docs/GIAI_THICH_PROJECT.md) | Giải thích chi tiết toàn bộ project |
| [SO_DO_KIEN_TRUC_HE_THONG.md](stock-prediction-ml/docs/SO_DO_KIEN_TRUC_HE_THONG.md) | Sơ đồ kiến trúc hệ thống |
| [CHATBOT_ARCHITECTURE.md](stock-prediction-ml/docs/CHATBOT_ARCHITECTURE.md) | Kiến trúc chatbot Action Decision (2 LLM call, không tool loop) |
| [docs/diagrams/](stock-prediction-ml/docs/diagrams/) | Các lưu đồ export HTML/PNG/drawio |

## Chạy nhanh

```powershell
cd stock-prediction-ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.lock.txt
python app.py
```

Web demo tại http://127.0.0.1:5000. Chatbot cần cấu hình LLM qua `.env` (copy từ `.env.example`); thiếu `.env` thì pipeline và trang dự báo vẫn chạy bình thường.

Chi tiết pipeline, tuning và test: xem [stock-prediction-ml/README.md](stock-prediction-ml/README.md).

## Ghi chú

- Repo này không chứa credential. `.env` bị gitignore ở mọi cấp; chỉ `.env.example` được commit.
- Kết quả dự báo mang tính nghiên cứu học thuật, không phải lời khuyên đầu tư.
- History phát triển trước đó của phần code nằm ở repo [human6004/stock-prediction-ml](https://github.com/human6004/stock-prediction-ml).

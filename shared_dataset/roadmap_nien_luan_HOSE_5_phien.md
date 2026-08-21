# ROADMAP NIÊN LUẬN CƠ SỞ NGÀNH

## Đề tài

**Xây dựng hệ thống hỗ trợ dự báo xu hướng cổ phiếu trên sàn HOSE bằng Machine Learning**

---

## 1. Mục tiêu project

Project xây dựng một hệ thống hỗ trợ dự báo xu hướng ngắn hạn của cổ phiếu trên sàn HOSE bằng Machine Learning.

Hướng dự báo chính:

```text
Dự báo cổ phiếu có tăng hơn 1% trong 5 phiên giao dịch tiếp theo hay không
```

Khi người dùng nhập một mã cổ phiếu, hệ thống sẽ dự báo mã đó thuộc nhóm:

```text
UP     → có khả năng tăng hơn 1% sau 5 phiên giao dịch
NOT_UP → không tăng hơn 1% sau 5 phiên giao dịch
```

Trọng tâm của project:

```text
Dữ liệu cổ phiếu HOSE
→ Lưu database
→ Tiền xử lý dữ liệu
→ Kiểm tra chất lượng dữ liệu
→ Tạo feature Machine Learning
→ Tạo nhãn UP / NOT_UP
→ Chia train/test theo thời gian
→ Cross Validation phù hợp với chuỗi thời gian
→ Hyperparameter Tuning cho từng mô hình chính
→ So sánh các mô hình tốt nhất
→ Chọn final_model.pkl
→ Web demo dự báo xu hướng cổ phiếu
```

Web chỉ dùng để demo kết quả dự báo. Trọng tâm chính vẫn là pipeline dữ liệu, huấn luyện mô hình, tuning, đánh giá và lựa chọn mô hình.

### Mục tiêu cụ thể

- Thu thập dữ liệu lịch sử của **toàn bộ mã cổ phiếu trên sàn HOSE**.
- Lưu dữ liệu thô, dữ liệu sạch, feature, kết quả train, tuning, evaluation và prediction vào database.
- Xây dựng pipeline xử lý dữ liệu rõ ràng, có thể chạy lại từ đầu.
- Tạo bộ dữ liệu Machine Learning từ dữ liệu OHLCV.
- Tạo nhãn dự báo **UP / NOT_UP** với horizon 5 phiên giao dịch và threshold 1%.
- Huấn luyện nhiều mô hình Machine Learning.
- Có baseline để kiểm tra mô hình có tốt hơn dự đoán đơn giản hay không.
- Áp dụng Cross Validation phù hợp với dữ liệu chuỗi thời gian.
- Không kết luận mô hình tốt nhất dựa trên tham số mặc định.
- Hyperparameter Tuning cho tất cả mô hình học máy chính được đưa vào so sánh.
- So sánh các phiên bản tốt nhất của từng mô hình trên test set.
- Chọn mô hình cuối cùng theo chỉ số ưu tiên **F1_UP**.
- Xuất report đầy đủ để phục vụ báo cáo và bảo vệ.
- Xây dựng web demo đơn giản để người dùng nhập mã cổ phiếu và xem kết quả.

---

## 2. Phạm vi project

### 2.1. Phạm vi dữ liệu

Project sử dụng dữ liệu của:

```text
Toàn bộ mã cổ phiếu thuộc sàn HOSE
```

Không giới hạn ở VN30 và không chỉ lấy một vài mã lớn.

| Hạng mục | Lựa chọn |
|---|---|
| Sàn chứng khoán | HOSE |
| Số mã cổ phiếu | Toàn bộ mã cổ phiếu HOSE có dữ liệu |
| Loại dữ liệu | Dữ liệu ngày |
| Dữ liệu đầu vào | OHLCV |
| Khoảng thời gian khuyến nghị | 2021-01-01 đến ngày gần nhất có dữ liệu |
| Bài toán | Phân loại nhị phân UP / NOT_UP |
| Horizon | 5 phiên giao dịch |
| Threshold | 1% |

### 2.2. Cách hiểu về “lấy nguyên sàn HOSE”

Project sẽ:

```text
Thu thập toàn bộ mã HOSE
→ Lưu toàn bộ dữ liệu lấy được vào database
→ Làm sạch dữ liệu
→ Kiểm tra chất lượng dữ liệu
→ Chỉ đưa các mã đủ điều kiện vào dataset huấn luyện
```

Điều này có nghĩa là:

- Dữ liệu toàn bộ HOSE vẫn được thu thập và lưu lại.
- Không thu hẹp phạm vi thành VN30.
- Không chỉ lấy vài mã để train cho dễ.
- Các mã quá thiếu dữ liệu, mới niêm yết hoặc thanh khoản quá thấp sẽ được ghi nhận trong báo cáo chất lượng dữ liệu.
- Dataset huấn luyện chỉ sử dụng các mã đủ điều kiện để đảm bảo chất lượng mô hình.

### 2.3. Những phần không làm

Project không làm:

- Không khuyến nghị mua / bán cổ phiếu.
- Không tự động đặt lệnh giao dịch.
- Không làm hệ thống realtime.
- Không lấy dữ liệu intraday.
- Không phân tích tin tức.
- Không sentiment analysis.
- Không phân tích báo cáo tài chính doanh nghiệp.
- Không làm dashboard tài chính chuyên nghiệp.
- Không login / register / phân quyền.
- Không dùng Deep Learning trong bản chính.
- Không dùng LSTM, Transformer hoặc Reinforcement Learning trong bản chính.

Lý do: project tập trung vào pipeline dữ liệu và Machine Learning, không biến thành sản phẩm tài chính hoàn chỉnh.

---

## 3. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ chính | Python |
| Xử lý dữ liệu | pandas, numpy |
| Machine Learning | scikit-learn |
| Cross Validation | TimeSeriesSplit hoặc custom date-based time split |
| Hyperparameter Tuning | RandomizedSearchCV / GridSearchCV |
| Database | SQLite |
| Web demo | Flask |
| Lưu model | joblib hoặc pickle |
| Biểu đồ đánh giá | matplotlib |
| Nguồn dữ liệu | vnstock / vnstock3 |
| Model nâng cao tùy chọn | XGBoost hoặc LightGBM |

Lý do chọn:

- Python phù hợp để xử lý dữ liệu và Machine Learning.
- scikit-learn có Pipeline, TimeSeriesSplit, GridSearchCV, RandomizedSearchCV và các chỉ số đánh giá phù hợp cho project.
- SQLite nhẹ, dễ cài, không cần server riêng, phù hợp project sinh viên.
- Flask đủ dùng để demo kết quả dự báo.

---

## 4. Dữ liệu đầu vào

Dữ liệu đầu vào là dữ liệu lịch sử theo ngày của cổ phiếu HOSE.

| Cột | Ý nghĩa |
|---|---|
| `symbol` | Mã cổ phiếu |
| `trading_date` | Ngày giao dịch |
| `open` | Giá mở cửa |
| `high` | Giá cao nhất |
| `low` | Giá thấp nhất |
| `close` | Giá đóng cửa |
| `volume` | Khối lượng giao dịch |

Khoảng thời gian khuyến nghị:

```text
2021-01-01 → ngày gần nhất có dữ liệu
```

Nếu cần báo cáo ổn định và dễ tái lập kết quả, có thể chốt dữ liệu:

```text
2021-01-01 → 2025-12-31
```

Lý do cần dữ liệu đủ dài:

- Dữ liệu vài tháng quá ngắn cho Machine Learning.
- Cần đủ dữ liệu để tính rolling feature như SMA20, SMA50, RSI14.
- Cần đủ dữ liệu để chia train/test theo thời gian.
- Cần đủ dữ liệu để Cross Validation trên tập train.
- Cần đủ dữ liệu để đánh giá mô hình đáng tin hơn.

---

## 5. Thiết kế database

Database dùng để lưu dữ liệu và kết quả qua từng giai đoạn pipeline.

```text
SQLite
File: database/stock_prediction.db
```

### 5.1. Các bảng chính

| Bảng | Vai trò |
|---|---|
| `stock_symbols` | Lưu danh sách toàn bộ mã cổ phiếu HOSE |
| `stock_prices_raw` | Lưu dữ liệu OHLCV thô |
| `stock_prices_clean` | Lưu dữ liệu sau tiền xử lý |
| `stock_features` | Lưu feature và target cho Machine Learning |
| `trained_models` | Lưu thông tin các model đã train/tune |
| `model_tuning_results` | Lưu kết quả Cross Validation và tuning |
| `model_evaluations` | Lưu kết quả đánh giá trên test set |
| `predictions` | Lưu lịch sử dự báo từ web demo |
| `data_quality_report` | Lưu thống kê chất lượng dữ liệu nếu cần |

### 5.2. Lưu ý về model

Database không lưu trực tiếp object model Machine Learning.

Model được lưu trong thư mục:

```text
models/
```

Model cuối cùng:

```text
models/final_model.pkl
```

Database chỉ lưu metadata:

- Tên model.
- Đường dẫn model.
- Danh sách feature.
- Thứ tự feature.
- Thời gian train/test.
- `target_horizon = 5`.
- `target_threshold = 0.01`.
- Phương pháp Cross Validation.
- Bộ tham số tốt nhất.
- Kết quả Cross Validation.
- Kết quả đánh giá trên test set.
- Model nào là final model.

---

## 6. Pipeline tổng thể

```text
PHASE 1: Thu thập dữ liệu toàn bộ HOSE
        ↓
PHASE 2: Lưu dữ liệu thô vào SQLite
        ↓
PHASE 3: Tiền xử lý dữ liệu
        ↓
PHASE 4: Kiểm tra chất lượng dữ liệu và lọc mã đủ điều kiện
        ↓
PHASE 5: Feature Engineering
        ↓
PHASE 6: Tạo nhãn UP / NOT_UP
        ↓
PHASE 7: Chia train/test theo thời gian
        ↓
PHASE 8: Thiết lập Cross Validation theo thời gian
        ↓
PHASE 9: Huấn luyện và tuning từng mô hình chính
        ↓
PHASE 10: Đánh giá các best model trên test set
        ↓
PHASE 11: Chọn và lưu final model
        ↓
PHASE 12: Tài liệu hóa kết quả tuning và hyperparameter
        ↓
PHASE 13: Xây dựng chức năng dự báo
        ↓
PHASE 14: Web demo
```

---

## 7. Phase 1: Thu thập dữ liệu toàn bộ HOSE

### Mục tiêu

Thu thập dữ liệu lịch sử OHLCV của toàn bộ mã cổ phiếu trên sàn HOSE.

### Luồng xử lý

```text
Input:
- Danh sách mã cổ phiếu HOSE
- Khoảng thời gian lấy dữ liệu

Xử lý:
1. Lấy danh sách toàn bộ mã cổ phiếu HOSE.
2. Lặp qua từng mã cổ phiếu.
3. Gọi vnstock / vnstock3 để lấy dữ liệu OHLCV.
4. Nếu mã nào lỗi hoặc không có dữ liệu thì ghi log.
5. Chuẩn hóa tên cột.
6. Gộp dữ liệu tất cả mã.
7. Lưu vào stock_prices_raw.
8. Export ra data/raw/hose_stock_raw.csv để dễ kiểm tra.

Output:
- Bảng stock_prices_raw
- File data/raw/hose_stock_raw.csv
- Log danh sách mã lấy thành công / thất bại
```

### Ghi chú kỹ thuật

- Có cơ chế retry khi tải lỗi.
- Có sleep giữa các request để tránh gọi API quá nhanh.
- Có cache CSV để không phải tải lại từ đầu.
- Ghi log số mã lấy được dữ liệu thành công.
- Ghi log số mã thất bại và lý do thất bại.

---

## 8. Phase 2: Tiền xử lý dữ liệu

### Mục tiêu

Làm sạch dữ liệu trước khi tạo feature.

### Các bước xử lý

```text
1. Đọc dữ liệu từ stock_prices_raw.
2. Chuẩn hóa symbol thành chữ hoa.
3. Chuẩn hóa trading_date về kiểu datetime và định dạng YYYY-MM-DD.
4. Ép kiểu open, high, low, close thành số thực.
5. Ép kiểu volume thành số nguyên.
6. Xóa dòng trùng theo symbol + trading_date.
7. Loại dòng thiếu open, high, low, close hoặc volume.
8. Loại dòng có open <= 0.
9. Loại dòng có high <= 0.
10. Loại dòng có low <= 0.
11. Loại dòng có close <= 0.
12. Loại dòng có volume < 0.
13. Loại dòng có high < low.
14. Kiểm tra open và close có nằm ngoài khoảng high/low bất thường không.
15. Sắp xếp theo symbol và trading_date.
16. Lưu vào stock_prices_clean.
```

Output:

```text
Bảng stock_prices_clean
File data/processed/hose_stock_clean.csv
```

---

## 9. Phase 3: Kiểm tra chất lượng dữ liệu và lọc mã

### 9.1. Mục tiêu

Đánh giá chất lượng dữ liệu sau khi làm sạch và chọn các mã đủ điều kiện để đưa vào dataset Machine Learning.

### 9.2. Các vấn đề thường gặp khi lấy toàn bộ HOSE

- Mã mới niêm yết.
- Mã có quá ít phiên giao dịch.
- Mã thanh khoản thấp.
- Mã thiếu dữ liệu nhiều.
- Mã có dữ liệu bất thường.
- Mã có khoảng trống giao dịch dài.

### 9.3. Tiêu chí lọc mã để train

Một mã được đưa vào dataset ML nếu thỏa:

```text
- Có tối thiểu 250 phiên giao dịch hợp lệ
- Có đủ dữ liệu để tính SMA50, RSI14, volatility
- Không thiếu quá nhiều dữ liệu close
- Không có lỗi dữ liệu nghiêm trọng sau cleaning
- Volume trung bình không quá thấp
```

Cấu hình gợi ý:

```text
min_trading_days = 250
min_average_volume = tùy dữ liệu thực tế
```

### 9.4. Output

```text
reports/data_quality_report.csv
reports/eligible_symbols.csv
reports/excluded_symbols.csv
```

Trong `excluded_symbols.csv`, cần có lý do loại mã:

```text
symbol, reason
ABC, not_enough_trading_days
XYZ, too_low_average_volume
```

---

## 10. Phase 4: Feature Engineering

Feature phải được tính riêng theo từng mã cổ phiếu, sau khi đã sắp xếp theo thời gian.

### 10.1. Nhóm lợi suất

| Feature | Ý nghĩa |
|---|---|
| `return_1d` | Tỷ suất sinh lợi 1 phiên |
| `return_3d` | Tỷ suất sinh lợi 3 phiên |
| `return_5d` | Tỷ suất sinh lợi 5 phiên |
| `close_open_return` | Chênh lệch giữa giá đóng cửa và mở cửa |

### 10.2. Nhóm xu hướng

| Feature | Ý nghĩa |
|---|---|
| `sma5` | Trung bình giá đóng cửa 5 phiên |
| `sma20` | Trung bình giá đóng cửa 20 phiên |
| `sma50` | Trung bình giá đóng cửa 50 phiên |
| `close_vs_sma20` | Giá hiện tại so với SMA20 |
| `sma20_vs_sma50` | Xu hướng trung hạn so với dài hạn |

### 10.3. Nhóm động lượng

| Feature | Ý nghĩa |
|---|---|
| `rsi14` | Chỉ báo sức mạnh tương đối 14 phiên |

### 10.4. Nhóm biến động

| Feature | Ý nghĩa |
|---|---|
| `volatility_5d` | Độ biến động 5 phiên |
| `volatility_20d` | Độ biến động 20 phiên |
| `price_range` | Biên độ dao động trong ngày |

### 10.5. Nhóm khối lượng

| Feature | Ý nghĩa |
|---|---|
| `volume_change_1d` | Thay đổi volume so với phiên trước |
| `volume_ratio_20` | Volume hiện tại so với volume trung bình 20 phiên |

### 10.6. Feature tùy chọn

Nếu còn thời gian có thể thêm:

```text
macd
macd_signal
bollinger_width
```

Không bắt buộc trong bản chính để tránh project quá nặng.

### 10.7. Quy tắc tạo feature

- Feature tại ngày `t` chỉ dùng dữ liệu từ ngày `t` trở về trước.
- Feature rolling phải tính riêng theo từng `symbol`.
- Không dùng dữ liệu tương lai để tạo feature.
- Không đưa `future_return_5d`, `future_close_5d` hoặc `target` vào tập feature.
- Sau khi tạo feature, loại các dòng bị thiếu do rolling window ở đầu mỗi mã.
- Lưu danh sách feature cuối cùng vào metadata để lúc predict dùng đúng thứ tự.

Output:

```text
Bảng stock_features
File data/processed/ml_dataset.csv
```

---

## 11. Phase 5: Tạo nhãn dự báo UP / NOT_UP

### 11.1. Horizon chính

Project chọn horizon chính:

```text
target_horizon = 5 phiên giao dịch
```

Hệ thống dùng dữ liệu tại ngày `t` để dự báo xu hướng sau **5 phiên giao dịch tiếp theo**.

Lưu ý:

```text
5 phiên giao dịch không hoàn toàn giống 5 ngày lịch.
Nếu có cuối tuần hoặc ngày nghỉ lễ, hệ thống vẫn hiểu là 5 phiên giao dịch thực tế tiếp theo.
```

### 11.2. Công thức tạo nhãn

```text
future_close_5d = close[t+5]
future_return_5d = (close[t+5] - close[t]) / close[t]

target = 1 nếu future_return_5d > 0.01
target = 0 nếu future_return_5d <= 0.01
```

Quy ước:

```text
1 → UP
0 → NOT_UP
```

Ý nghĩa:

- `UP`: sau 5 phiên giao dịch, giá đóng cửa tăng hơn 1% so với ngày hiện tại.
- `NOT_UP`: sau 5 phiên giao dịch, giá đóng cửa không tăng hơn 1%, có thể là giảm, đi ngang hoặc tăng nhẹ dưới 1%.

### 11.3. Lý do chọn horizon 5 phiên và threshold 1%

Chọn 5 phiên giao dịch vì:

- Dễ hiểu là dự báo xu hướng trong 1 tuần giao dịch.
- Ít nhiễu hơn so với dự báo chỉ 1 phiên.
- Phù hợp với mục tiêu demo xu hướng ngắn hạn.
- Không quá rộng như dự báo 1 tháng hoặc 1 năm.

Chọn threshold 1% vì:

- Nếu chỉ cần tăng rất nhẹ cũng tính là `UP`, nhãn dễ bị nhiễu.
- Ngưỡng 1% giúp `UP` mang ý nghĩa tăng rõ hơn trong 1 tuần giao dịch.
- Phù hợp hơn so với threshold quá nhỏ khi horizon là 5 phiên.

### 11.4. Lưu ý khi tạo target

- Tạo target theo từng `symbol`, không trộn dữ liệu giữa các mã.
- Các dòng cuối cùng của mỗi mã sẽ bị loại nếu không có đủ `close[t+5]`.
- Không được đưa `future_return_5d`, `future_close_5d` hoặc `target` vào feature.
- Cần lưu thêm `label_end_date` nếu có thể.
- Sau khi tạo target, thống kê tỷ lệ `UP / NOT_UP` để kiểm tra mất cân bằng lớp.

Gợi ý tạo `label_end_date`:

```text
label_end_date = ngày giao dịch ở vị trí t+5 của cùng symbol
```

`label_end_date` giúp chia train/test và Cross Validation an toàn hơn, vì nhãn của ngày `t` thực chất dùng thông tin đến ngày `t+5`.

---

## 12. Phase 6: Chia train/test theo thời gian

### 12.1. Nguyên tắc chính

Không dùng random split.

Không dùng:

```text
train_test_split(..., shuffle=True)
```

Cách chia đúng:

```text
1. Sort dataset theo trading_date.
2. Chọn một split_date chung cho toàn bộ HOSE.
3. Train set là dữ liệu quá khứ.
4. Test set là dữ liệu tương lai.
5. Test set chỉ dùng để đánh giá cuối cùng.
```

Ví dụ:

```text
Train: 2021-01-01 → 2024-12-31
Test: 2025-01-01 → 2025-12-31
```

### 12.2. Chia theo label_end_date để tránh rò rỉ nhãn

Vì target tại ngày `t` dùng `close[t+5]`, train set không nên chứa những dòng có nhãn kết thúc sau mốc train.

Quy tắc an toàn:

```text
Train: label_end_date <= split_date
Test:  trading_date > split_date
```

Nếu chưa tạo `label_end_date`, có thể dùng cách đơn giản hơn:

```text
Train: trading_date <= split_date - 5 phiên giao dịch
Test:  trading_date > split_date
```

Cách này tạo một khoảng cách giữa train và test để tránh việc nhãn của train dùng dữ liệu nằm trong giai đoạn test.

### 12.3. Lưu ý khi lấy toàn HOSE

Không chia 80/20 riêng từng mã rồi gộp lại.

Dùng:

```text
Một mốc ngày chung cho toàn bộ mã cổ phiếu
```

Lý do:

- Đảm bảo toàn bộ train nằm trong quá khứ.
- Đảm bảo toàn bộ test nằm trong tương lai.
- Tránh data leakage giữa các giai đoạn thời gian.
- Giữ test set là dữ liệu chưa dùng trong tuning.

Output:

```text
reports/train_test_summary.csv
```

---

## 13. Phase 7: Cross Validation và chống data leakage

### 13.1. Cross Validation phù hợp với dữ liệu cổ phiếu

Project sử dụng Cross Validation trong quá trình training và tuning.

Vì dữ liệu cổ phiếu là dữ liệu chuỗi thời gian, không dùng `KFold` hoặc `StratifiedKFold` ngẫu nhiên cho phần chính.

Phương pháp chính:

```text
TimeSeriesSplit
```

Cách dùng:

```text
- Chỉ áp dụng TimeSeriesSplit trên tập train.
- Không áp dụng Cross Validation trên toàn bộ dataset.
- Không dùng test set để chọn hyperparameter.
- Mỗi fold phải bảo toàn thứ tự thời gian.
- Fold sau được train bằng dữ liệu quá khứ nhiều hơn fold trước.
```

Luồng đúng:

```text
Dataset đã có feature + target
→ Chia train/test theo thời gian
→ Dùng TimeSeriesSplit trong train set để tuning
→ Chốt best_params của từng model
→ Đánh giá lần cuối trên test set
```

### 13.2. Gap giữa train fold và validation fold

Vì target là 5 phiên giao dịch tiếp theo, có thể dùng gap trong Cross Validation:

```text
cv = TimeSeriesSplit(n_splits=5, gap=5)
```

Ý nghĩa:

```text
Loại một khoảng 5 dòng/phiên ở cuối train fold trước khi bước sang validation fold.
```

Mục tiêu là giảm nguy cơ rò rỉ thông tin do label horizon 5 phiên.

Nếu dữ liệu được gộp nhiều mã HOSE, cần kiểm tra fold theo ngày:

```text
max(train.trading_date) < min(validation.trading_date)
```

Nếu dùng `label_end_date`, điều kiện an toàn hơn:

```text
max(train.label_end_date) < min(validation.trading_date)
```

### 13.3. Quy tắc chống leakage

```text
- Feature tại ngày t chỉ dùng dữ liệu từ ngày t trở về trước.
- Target có thể dùng close[t+5], nhưng close[t+5] không được đưa vào feature.
- Không fit scaler trên toàn bộ dataset.
- Không fit imputer trên toàn bộ dataset.
- Không dùng future_return_5d làm feature.
- Không random shuffle train/test.
- Không dùng test set để chọn hyperparameter.
- Không lấy điểm Cross Validation làm kết quả cuối cùng thay cho test set.
- Không tạo feature bằng dữ liệu toàn bộ dataset nếu feature đó cần fit/thống kê.
```

### 13.4. Dùng Pipeline của scikit-learn

Với model cần scaling như Logistic Regression, dùng Pipeline:

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])
```

Pipeline giúp đảm bảo các bước preprocessing như scaling chỉ được fit trên train fold, sau đó transform trên validation fold hoặc test set đúng cách.

### 13.5. Lưu nguyên Pipeline

Không chỉ lưu riêng model.

Phải lưu:

```text
final_model.pkl = preprocessing + model
```

Đi kèm metadata:

```text
feature_columns
feature_order
target_horizon
target_threshold
model_name
best_params
```

---

## 14. Phase 8: Mô hình Machine Learning sử dụng

Project sử dụng **một model chung cho toàn bộ mã HOSE đủ điều kiện**.

Không train mỗi mã một model riêng.

Lý do:

- Dễ triển khai hơn.
- Có nhiều dữ liệu hơn để train.
- Phù hợp niên luận cơ sở ngành.
- Dễ demo.
- Dễ quản lý model.

### 14.1. Baseline tối thiểu: Dummy Classifier

Vai trò:

- Làm mốc tối thiểu.
- Ví dụ luôn đoán lớp phổ biến nhất.
- Dùng để kiểm tra model ML có tốt hơn dự đoán đơn giản hay không.
- Không cần hyperparameter tuning.

### 14.2. Baseline ML: Logistic Regression

Lý do chọn:

- Đơn giản.
- Dễ giải thích.
- Phù hợp phân loại nhị phân.
- Làm mốc so sánh với model phức tạp hơn.

Dùng Pipeline:

```text
StandardScaler → LogisticRegression
```

### 14.3. Mô hình chính 1: Random Forest

Lý do chọn:

- Phù hợp dữ liệu bảng.
- Không bắt buộc scaling.
- Có thể xem feature importance.
- Dễ giải thích hơn Deep Learning.

### 14.4. Mô hình chính 2: Gradient Boosting

Lý do chọn:

- Phù hợp dữ liệu dạng bảng.
- Thường hoạt động tốt với feature kỹ thuật.
- Có thể fine-tune với số lượng tham số vừa phải.
- Phù hợp mức niên luận.

### 14.5. Mô hình nâng cao tùy chọn

Nếu cài đặt thuận lợi, có thể dùng thêm:

```text
XGBoost hoặc LightGBM
```

Không bắt buộc trong bản chính.

---

## 15. Phase 9: Huấn luyện và Hyperparameter Tuning

### 15.1. Chuẩn bị dữ liệu

Từ bảng `stock_features`, tách:

```text
X = các feature
y = target
```

Không đưa các cột sau vào X:

```text
symbol
trading_date
target
future_return_5d
future_close_5d
label_end_date
```

Các cột `symbol`, `trading_date`, `label_end_date` có thể giữ riêng để chia dữ liệu, kiểm tra fold và ghi report, nhưng không đưa vào feature nếu không có xử lý phù hợp.

### 15.2. Cross Validation trên tập train

Cấu hình gợi ý:

```text
cv = TimeSeriesSplit(n_splits=5, gap=5)
```

Nếu dữ liệu ít hoặc máy yếu:

```text
n_splits = 3
gap = 5
```

### 15.3. Tuning tất cả mô hình học máy chính

Không kết luận model tốt nhất dựa trên bản default.

Các mô hình chính cần tuning:

```text
1. Logistic Regression Pipeline
2. Random Forest
3. Gradient Boosting
```

Dummy Classifier chỉ dùng làm baseline, không cần tuning.

### 15.4. Phương pháp tuning

Có thể dùng:

```text
RandomizedSearchCV
```

hoặc:

```text
GridSearchCV
```

Với dữ liệu toàn HOSE, ưu tiên:

```text
RandomizedSearchCV
```

Lý do:

- Nhẹ hơn GridSearchCV.
- Có thể giới hạn `n_iter`.
- Vẫn thể hiện được quá trình tìm tham số tốt.
- Phù hợp khi máy cá nhân không quá mạnh.

Cấu hình chung:

```text
cv = TimeSeriesSplit(n_splits=5, gap=5)
scoring = "f1"
n_iter = 10 đến 30 tùy máy
n_jobs = -1 nếu máy cho phép
random_state = 42
```

Vì nhãn UP được mã hóa là `1`, scoring `f1` sẽ ưu tiên F1 của lớp dương trong bài toán nhị phân.

### 15.5. Gợi ý hyperparameter cần tuning

#### Logistic Regression Pipeline

| Tham số | Giá trị thử | Ý nghĩa |
|---|---|---|
| `model__C` | `[0.01, 0.1, 1, 10]` | Mức regularization |
| `model__penalty` | `['l2']` | Kiểu phạt để giảm overfitting |
| `model__solver` | `['lbfgs', 'liblinear']` | Thuật toán tối ưu |
| `model__class_weight` | `[None, 'balanced']` | Cân bằng lớp nếu dữ liệu lệch |

#### Random Forest

| Tham số | Giá trị thử | Ý nghĩa |
|---|---|---|
| `n_estimators` | `[100, 200, 300]` | Số lượng cây trong rừng |
| `max_depth` | `[None, 5, 10, 20]` | Độ sâu tối đa của cây |
| `min_samples_split` | `[2, 5, 10]` | Số mẫu tối thiểu để tách node |
| `min_samples_leaf` | `[1, 2, 5]` | Số mẫu tối thiểu ở node lá |
| `class_weight` | `[None, 'balanced']` | Cân bằng lớp nếu dữ liệu lệch |

#### Gradient Boosting

| Tham số | Giá trị thử | Ý nghĩa |
|---|---|---|
| `n_estimators` | `[100, 200, 300]` | Số lượng cây boosting |
| `learning_rate` | `[0.01, 0.05, 0.1]` | Tốc độ học |
| `max_depth` | `[2, 3, 5]` | Độ sâu của từng cây yếu |
| `subsample` | `[0.8, 1.0]` | Tỷ lệ mẫu dùng cho mỗi vòng boosting |

### 15.6. Output

```text
models/dummy.pkl
models/logistic_regression_tuned.pkl
models/random_forest_tuned.pkl
models/gradient_boosting_tuned.pkl
reports/tuning_results.csv
reports/best_params.json
reports/cv_fold_results.csv
Bảng model_tuning_results trong database
```

---

## 16. Phase 10: Đánh giá mô hình sau tuning

### 16.1. Nguyên tắc đánh giá

Sau khi tuning, lấy phiên bản tốt nhất của từng mô hình để đánh giá trên test set.

Không dùng điểm Cross Validation làm kết quả cuối cùng.

Luồng đánh giá:

```text
Dummy Classifier
Best Logistic Regression
Best Random Forest
Best Gradient Boosting
        ↓
Đánh giá trên test set
        ↓
So sánh metrics
        ↓
Chọn final model theo F1_UP
```

### 16.2. Chỉ số đánh giá

| Chỉ số | Ý nghĩa |
|---|---|
| Accuracy | Tỷ lệ dự đoán đúng |
| Precision_UP | Khi model dự báo UP, có bao nhiêu lần đúng |
| Recall_UP | Trong các phiên thật sự UP, model bắt được bao nhiêu |
| F1_UP | Cân bằng Precision_UP và Recall_UP |
| Confusion Matrix | Xem model đúng/sai ở từng lớp |
| Class Distribution | Kiểm tra tỷ lệ UP / NOT_UP |

Có thể bổ sung nếu còn thời gian:

```text
ROC-AUC
PR-AUC
```

### 16.3. Tiêu chí chọn model

Chọn model theo:

```text
Ưu tiên F1_UP trên test set
```

Nếu kết quả gần nhau:

```text
1. Chọn model ít overfitting hơn
2. Chọn model ổn định hơn giữa Cross Validation và test set
3. Chọn model đơn giản hơn
4. Chọn model dễ giải thích hơn
5. Chọn model dễ triển khai hơn trên web demo
```

### 16.4. Bảng so sánh model

Không ghi số đẹp nếu chưa chạy thực nghiệm.

Bảng trong báo cáo nên có dạng:

| Model | Tuning | CV_F1_UP | Accuracy | Precision_UP | Recall_UP | F1_UP | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| Dummy Classifier | Không tuning | Không áp dụng | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Baseline tối thiểu |
| Logistic Regression | Đã tuning | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Baseline ML |
| Random Forest | Đã tuning | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Model chính |
| Gradient Boosting | Đã tuning | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Kết quả thực nghiệm | Model chính |

### 16.5. Quality gate

Kết quả cần được kiểm tra trung thực:

```text
- Nếu Precision_UP = 0 thì phải phân tích nguyên nhân.
- Nếu Recall_UP = 0 thì phải phân tích nguyên nhân.
- Nếu model không tốt hơn Dummy Classifier thì phải ghi nhận trung thực.
- Nếu kết quả test quá cao bất thường thì phải kiểm tra leakage.
- Nếu train score cao nhưng test score thấp thì phân tích overfitting.
```

Output:

```text
reports/model_comparison.csv
reports/final_model_evaluation.csv
reports/classification_report.csv
reports/confusion_matrix.png
reports/feature_importance.csv nếu model hỗ trợ
Bảng model_evaluations trong database
```

---

## 17. Phase 11: Chọn và lưu mô hình cuối cùng

### 17.1. Chọn final model

Sau khi đánh giá trên test set:

```text
final_model = model có F1_UP tốt nhất trên test set
```

Nếu nhiều model có kết quả gần nhau, ưu tiên:

```text
1. Ít overfitting hơn
2. Ổn định hơn giữa Cross Validation và test set
3. Dễ giải thích hơn
4. Dễ triển khai hơn
```

### 17.2. Lưu final model

Lưu model cuối cùng:

```text
models/final_model.pkl
```

`final_model.pkl` phải bao gồm:

```text
- Preprocessing nếu có
- Model đã tuning
- Thứ tự feature
```

### 17.3. Lưu metadata

Lưu metadata đi kèm:

```text
models/model_metadata.json
```

Nội dung metadata:

```text
model_name
feature_columns
feature_order
target_horizon
target_threshold
split_date
cv_method
cv_n_splits
cv_gap
best_params
cv_metrics
test_metrics
created_at
```

---

## 18. Phase 12: Tài liệu hóa tham số và kết quả tuning

### 18.1. Mục tiêu

Ghi rõ quá trình tuning và ý nghĩa các tham số quan trọng để giải thích trong báo cáo.

### 18.2. Nội dung cần có

```text
- Danh sách model được tuning.
- Bộ tham số đã thử cho từng model.
- Bộ tham số tốt nhất của từng model.
- Điểm Cross Validation tốt nhất của từng model.
- Điểm test set cuối cùng của từng model.
- Giải thích ý nghĩa các hyperparameter quan trọng.
```

### 18.3. Bảng giải thích hyperparameter tối thiểu

| Model | Hyperparameter | Ý nghĩa ngắn gọn |
|---|---|---|
| Logistic Regression | `C` | Điều chỉnh mức regularization, C nhỏ thì phạt mạnh hơn |
| Logistic Regression | `penalty` | Cách phạt để giảm overfitting |
| Logistic Regression | `solver` | Thuật toán tối ưu hệ số |
| Logistic Regression | `class_weight` | Cân bằng trọng số giữa UP và NOT_UP nếu dữ liệu lệch |
| Random Forest | `n_estimators` | Số lượng cây trong rừng |
| Random Forest | `max_depth` | Độ sâu tối đa của mỗi cây |
| Random Forest | `min_samples_split` | Số mẫu tối thiểu để tách một node |
| Random Forest | `min_samples_leaf` | Số mẫu tối thiểu tại node lá |
| Gradient Boosting | `n_estimators` | Số lượng cây yếu được cộng dần |
| Gradient Boosting | `learning_rate` | Mức đóng góp của mỗi cây vào mô hình cuối |
| Gradient Boosting | `max_depth` | Độ phức tạp của từng cây yếu |
| Gradient Boosting | `subsample` | Tỷ lệ mẫu dùng trong mỗi vòng boosting |

Output:

```text
reports/tuning_results.csv
reports/best_params.json
reports/cv_fold_results.csv
reports/hyperparameter_explanation.md
```

---

## 19. Phase 13: Dự báo cho người dùng

Input:

```text
Mã cổ phiếu người dùng nhập, ví dụ FPT
```

Luồng xử lý:

```text
1. Chuẩn hóa mã cổ phiếu.
2. Kiểm tra mã có tồn tại trong stock_symbols không.
3. Kiểm tra mã có đủ dữ liệu sạch không.
4. Lấy dữ liệu mới nhất từ stock_prices_clean.
5. Tính lại đúng bộ feature giống lúc train.
6. Nạp final_model.pkl.
7. Nạp model_metadata.json để lấy danh sách feature đúng thứ tự.
8. Dự báo UP / NOT_UP.
9. Lấy xác suất dự báo nếu model hỗ trợ.
10. Lưu kết quả vào predictions.
11. Hiển thị trên web demo.
```

Output mẫu:

```text
Mã cổ phiếu: FPT
Ngày dữ liệu đầu vào: 2026-05-29
Ngày tham chiếu: 2026-05-29
Khoảng dự báo: 5 phiên giao dịch tiếp theo
Kết quả dự báo: UP
Ý nghĩa: Model dự báo FPT có khả năng tăng hơn 1% trong 5 phiên giao dịch tới.
Xác suất mô hình cho UP: 0.68
Mô hình sử dụng: Gradient Boosting Tuned
Lưu ý: Kết quả chỉ mang tính tham khảo, không phải khuyến nghị đầu tư.
```

Không gọi xác suất mô hình là “độ tin cậy tuyệt đối”.

Gọi đúng là:

```text
Xác suất dự báo của mô hình
```

---

## 20. Phase 14: Web demo

Web chỉ là phần demo.

### 20.1. Chức năng cần có

- Nhập mã cổ phiếu.
- Hiển thị kết quả UP / NOT_UP.
- Hiển thị xác suất dự báo của mô hình nếu model hỗ trợ.
- Hiển thị ngày dữ liệu đầu vào.
- Hiển thị khoảng dự báo là 5 phiên giao dịch tiếp theo.
- Hiển thị model đang dùng.
- Hiển thị bảng so sánh model.
- Hiển thị Confusion Matrix hoặc link report.
- Hiển thị lịch sử dự báo gần nhất nếu còn thời gian.

### 20.2. Không làm trên web demo

- Không login.
- Không register.
- Không phân quyền.
- Không dashboard realtime.
- Không khuyến nghị mua/bán.
- Không quản lý danh mục đầu tư.
- Không phân tích tin tức.

---

## 21. Cấu trúc source code đề xuất

```text
stock-prediction-ml/
│
├── app.py
├── requirements.txt
├── README.md
│
├── config/
│   └── config.yaml
│
├── database/
│   ├── stock_prediction.db
│   ├── init_db.sql
│   ├── init_db.py
│   └── db_connection.py
│
├── data/
│   ├── raw/
│   │   └── hose_stock_raw.csv
│   └── processed/
│       ├── hose_stock_clean.csv
│       └── ml_dataset.csv
│
├── scripts/
│   ├── run_pipeline.py
│   ├── fetch_hose_data.py
│   ├── preprocess_data.py
│   ├── build_features.py
│   ├── train_tune_models.py
│   ├── evaluate_models.py
│   ├── select_final_model.py
│   └── predict_stock.py
│
├── services/
│   ├── database_service.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_tuning.py
│   ├── model_evaluation.py
│   ├── model_selection.py
│   └── prediction_service.py
│
├── models/
│   ├── dummy.pkl
│   ├── logistic_regression_tuned.pkl
│   ├── random_forest_tuned.pkl
│   ├── gradient_boosting_tuned.pkl
│   ├── final_model.pkl
│   └── model_metadata.json
│
├── reports/
│   ├── data_quality_report.csv
│   ├── eligible_symbols.csv
│   ├── excluded_symbols.csv
│   ├── train_test_summary.csv
│   ├── tuning_results.csv
│   ├── best_params.json
│   ├── cv_fold_results.csv
│   ├── model_comparison.csv
│   ├── final_model_evaluation.csv
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   └── hyperparameter_explanation.md
│
├── templates/
│   ├── index.html
│   ├── result.html
│   └── evaluation.html
│
└── static/
    └── style.css
```

---

## 22. Luồng chạy project

```bash
python database/init_db.py
python scripts/fetch_hose_data.py
python scripts/preprocess_data.py
python scripts/build_features.py
python scripts/train_tune_models.py
python scripts/evaluate_models.py
python scripts/select_final_model.py
python scripts/predict_stock.py --symbol FPT
python app.py
```

Có thể gom lại bằng:

```bash
python scripts/run_pipeline.py
```

---

## 23. Kết quả đầu ra cần có

### 23.1. Dữ liệu

```text
data/raw/hose_stock_raw.csv
data/processed/hose_stock_clean.csv
data/processed/ml_dataset.csv
reports/data_quality_report.csv
reports/eligible_symbols.csv
reports/excluded_symbols.csv
```

### 23.2. Database

```text
database/stock_prediction.db
```

### 23.3. Model

```text
models/dummy.pkl
models/logistic_regression_tuned.pkl
models/random_forest_tuned.pkl
models/gradient_boosting_tuned.pkl
models/final_model.pkl
models/model_metadata.json
```

### 23.4. Report

```text
reports/train_test_summary.csv
reports/tuning_results.csv
reports/best_params.json
reports/cv_fold_results.csv
reports/model_comparison.csv
reports/final_model_evaluation.csv
reports/classification_report.csv
reports/confusion_matrix.png
reports/feature_importance.csv
reports/hyperparameter_explanation.md
```

### 23.5. Web demo

```text
http://127.0.0.1:5000
```

---

## 24. Roadmap tổng thể cuối cùng

```text
PHASE 1: Thu thập dữ liệu toàn bộ HOSE
- Lấy danh sách toàn bộ mã cổ phiếu HOSE
- Lấy OHLCV tối thiểu 3 năm
- Lưu vào stock_prices_raw

        ↓

PHASE 2: Tiền xử lý dữ liệu
- Chuẩn hóa dữ liệu
- Xóa trùng
- Xử lý missing
- Loại dữ liệu bất thường
- Lưu vào stock_prices_clean

        ↓

PHASE 3: Kiểm tra chất lượng dữ liệu
- Thống kê số mã lấy được
- Thống kê số dòng raw / clean
- Lọc mã đủ điều kiện train
- Ghi lý do mã bị loại
- Xuất data_quality_report.csv

        ↓

PHASE 4: Feature Engineering
- Tạo return features
- Tạo trend features
- Tạo volatility features
- Tạo volume features
- Tạo RSI14
- Tính theo từng symbol, chỉ dùng dữ liệu quá khứ

        ↓

PHASE 5: Tạo nhãn UP / NOT_UP
- Horizon = 5 phiên giao dịch
- Threshold = 1%
- UP nếu future_return_5d > 1%
- NOT_UP nếu future_return_5d <= 1%
- Lưu label_end_date nếu có thể

        ↓

PHASE 6: Chia train/test theo thời gian
- Dùng split_date chung cho toàn bộ HOSE
- Train là dữ liệu quá khứ
- Test là dữ liệu tương lai
- Không random shuffle
- Không dùng test set để tuning

        ↓

PHASE 7: Cross Validation và chống data leakage
- Dùng TimeSeriesSplit trên tập train
- Có thể dùng gap = 5 vì horizon là 5 phiên
- Không dùng KFold ngẫu nhiên cho dữ liệu cổ phiếu
- Không fit scaler/imputer trên toàn bộ dataset

        ↓

PHASE 8: Chọn danh sách model
- Dummy Classifier làm baseline tối thiểu
- Logistic Regression Pipeline
- Random Forest
- Gradient Boosting

        ↓

PHASE 9: Train và tuning các model chính
- Tune Logistic Regression
- Tune Random Forest
- Tune Gradient Boosting
- Dùng RandomizedSearchCV hoặc GridSearchCV
- Lưu tuning_results.csv và best_params.json

        ↓

PHASE 10: Đánh giá model sau tuning
- Đánh giá best model của từng thuật toán trên test set
- Accuracy
- Precision_UP
- Recall_UP
- F1_UP
- Confusion Matrix
- So sánh với baseline

        ↓

PHASE 11: Chọn final model
- Chọn model có F1_UP tốt nhất trên test set
- Lưu final_model.pkl
- Lưu model_metadata.json

        ↓

PHASE 12: Tài liệu hóa tuning
- Lưu bộ tham số tốt nhất
- Lưu điểm Cross Validation
- Giải thích ý nghĩa hyperparameter
- Xuất hyperparameter_explanation.md

        ↓

PHASE 13: Dự báo
- Người dùng nhập mã cổ phiếu
- Tính feature mới nhất
- Nạp final_model.pkl
- Dự báo UP / NOT_UP trong 5 phiên giao dịch tiếp theo
- Lưu predictions

        ↓

PHASE 14: Web demo
- Hiển thị kết quả dự báo
- Hiển thị xác suất mô hình
- Hiển thị bảng đánh giá model
- Web chỉ là demo
```

---

## 25. Checklist nghiệm thu

### 25.1. Dữ liệu

```text
[ ] Có dữ liệu toàn bộ HOSE hoặc toàn bộ mã lấy được từ nguồn dữ liệu.
[ ] Có file raw CSV.
[ ] Có bảng stock_prices_raw trong database.
[ ] Có file clean CSV.
[ ] Có bảng stock_prices_clean trong database.
[ ] Có data_quality_report.csv.
[ ] Có danh sách mã đủ điều kiện và mã bị loại.
```

### 25.2. Feature và label

```text
[ ] Feature được tính theo từng symbol.
[ ] Feature tại ngày t không dùng dữ liệu tương lai.
[ ] Target được tạo theo horizon 5 phiên.
[ ] Threshold UP là 1%.
[ ] Không đưa future_return_5d hoặc future_close_5d vào feature.
[ ] Có thống kê tỷ lệ UP / NOT_UP.
```

### 25.3. Train/test và Cross Validation

```text
[ ] Train/test chia theo thời gian.
[ ] Không random shuffle.
[ ] Test set không dùng để tuning.
[ ] Cross Validation chỉ dùng trên tập train.
[ ] Dùng TimeSeriesSplit hoặc custom time-based CV.
[ ] Có kiểm tra chống data leakage.
```

### 25.4. Model và tuning

```text
[ ] Có Dummy Classifier baseline.
[ ] Có Logistic Regression Pipeline.
[ ] Có Random Forest.
[ ] Có Gradient Boosting.
[ ] Logistic Regression được tuning.
[ ] Random Forest được tuning.
[ ] Gradient Boosting được tuning.
[ ] Có tuning_results.csv.
[ ] Có best_params.json.
[ ] Không kết luận dựa trên model default.
```

### 25.5. Evaluation và final model

```text
[ ] Có model_comparison.csv.
[ ] Có classification_report.csv.
[ ] Có confusion_matrix.png.
[ ] Có final_model_evaluation.csv.
[ ] Chọn final model theo F1_UP trên test set.
[ ] Có final_model.pkl.
[ ] Có model_metadata.json.
```

### 25.6. Web demo

```text
[ ] Người dùng nhập được mã cổ phiếu.
[ ] Hệ thống kiểm tra mã tồn tại và đủ dữ liệu.
[ ] Hệ thống tính feature mới nhất đúng thứ tự.
[ ] Hệ thống load final_model.pkl.
[ ] Hệ thống trả về UP / NOT_UP.
[ ] Hiển thị ngày tham chiếu và khoảng dự báo 5 phiên.
[ ] Có lưu lịch sử dự báo vào predictions.
[ ] Có ghi chú không phải khuyến nghị đầu tư.
```

---

## 26. Ghi chú về kỳ vọng kết quả

Dự báo xu hướng giá cổ phiếu chỉ từ dữ liệu OHLCV là bài toán khó. Project không nên cam kết Accuracy rất cao.

Mục tiêu chính của niên luận là:

```text
Xây dựng đúng pipeline Machine Learning
Làm sạch dữ liệu
Áp dụng Cross Validation phù hợp
Tuning các mô hình học máy chính
Tránh data leakage
Đánh giá mô hình trung thực
So sánh model với baseline
Lưu đầy đủ dữ liệu và kết quả vào database
Demo được kết quả dự báo trên web
```

Nếu kết quả chỉ nhỉnh hơn baseline một chút thì vẫn có thể báo cáo được, miễn là quy trình làm đúng và đánh giá trung thực.

---

## 27. Tài liệu tham khảo

- Vnstock GitHub: https://github.com/thinh-vu/vnstock
- scikit-learn Pipeline: https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- scikit-learn Cross Validation: https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn TimeSeriesSplit: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
- scikit-learn GridSearchCV: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
- scikit-learn RandomizedSearchCV: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html
- scikit-learn Common Pitfalls / Data Leakage: https://scikit-learn.org/stable/common_pitfalls.html
- SQLite official website: https://sqlite.org/

# Streamlit App - Dự đoán Đăng ký Tiền gửi & Phân cụm Khách hàng

Ứng dụng Streamlit để dự đoán khách hàng đăng ký tiền gửi và phân cụm khách hàng sử dụng mô hình Random Forest và K-Means.

## Tính năng chính

- **Nhập dữ liệu gốc:** Người dùng chỉ cần nhập các cột gốc (raw data), hệ thống tự động xử lý
- **Tự động xử lý:** Hệ thống tự động chuyển đổi từ dữ liệu gốc sang định dạng đã được huấn luyện
- **Giải thích quá trình:** Hiển thị chi tiết các bước xử lý dữ liệu
- **Kết quả đơn giản:** Chỉ hiển thị "Có thể đăng ký" hoặc "Không đăng ký" (không hiển thị phần trăm)
- **Tính khả giải thích:** Giữ nguyên phân tích đặc điểm cụm và gợi ý tiếp thị

## Yêu cầu

- Python 3.8+
- Các thư viện:
  - streamlit>=1.28.0
  - pandas>=2.0.0
  - numpy>=1.24.0
  - scikit-learn>=1.3.0
  - joblib>=1.3.0

## Cài đặt

1. Cài đặt các thư viện cần thiết

2. Đảm bảo các file mô hình có trong thư mục:
   - `rf_model.pkl` - Mô hình Random Forest
   - `kmeans_model.pkl` - Mô hình K-Means

## Chạy ứng dụng

```bash
streamlit run app.py
```

Ứng dụng sẽ mở trong trình duyệt tại `http://localhost:8501`

## Hướng dẫn sử dụng

### 1. Nhập thông tin cơ bản
- Tuổi, số lần liên hệ, thông tin nghề nghiệp, học vấn, v.v.

### 2. Các cột được tính toán

#### month_sin và month_cos
- Nhập tháng (1-12)
- Ứng dụng sẽ tự động tính:
  - `month_sin = sin(2π × tháng / 12)`
  - `month_cos = cos(2π × tháng / 12)`

#### day_sin và day_cos
- Nhập ngày trong tuần (0-4, tương ứng Thứ 2 - Thứ 6)
- Ứng dụng sẽ tự động tính:
  - `day_sin = sin(2π × ngày / 7)`
  - `day_cos = cos(2π × ngày / 7)`

#### pca0 và pca1
- **Lưu ý:** Các giá trị này cần được tính từ xử lý nâng cao
- PCA được áp dụng trên 5 chỉ số kinh tế vĩ mô:
  - `emp.var.rate` - Tỷ lệ thay đổi việc làm
  - `cons.price.idx` - Chỉ số giá tiêu dùng
  - `cons.conf.idx` - Chỉ số niềm tin tiêu dùng
  - `euribor3m` - Lãi suất Euribor 3 tháng
  - `nr.employed` - Số lượng nhân viên

### 3. Xem kết quả
- **Tỷ lệ đăng ký:** Xác suất khách hàng sẽ đăng ký tiền gửi (từ Random Forest)
- **Cụm khách hàng:** Cụm mà khách hàng được phân vào (từ K-Means)

## Tính năng mới

### Gợi ý Chiến lược Tiếp thị
- **Nếu dự đoán đăng ký:** Hiển thị gợi ý tiếp thị chi tiết theo từng cụm:
  - Sản phẩm đề xuất phù hợp với đặc điểm cụm
  - Thông điệp tiếp thị tùy chỉnh
  - Kênh tiếp thị tối ưu
  - Thời điểm tiếp thị hiệu quả
- **Nếu dự đoán không đăng ký:** Hiển thị cảnh báo "Không cần tiếp cận khách hàng" để tránh lãng phí nguồn lực

### Phân cụm Khách hàng (K=2)
- **Cụm 0:** Nhóm Khách hàng Lớn tuổi - Tiềm năng
- **Cụm 1:** Nhóm Khách hàng Trẻ - Năng động

## Cấu trúc dữ liệu

Mô hình sử dụng 25 cột sau khi feature selection:

1. campaign
2. previous
3. pdays_clean
4. pca0
5. pca1
6. job_admin.
7. job_blue-collar
8. job_technician
9. marital_married
10. marital_single
11. education_basic.9y
12. education_high.school
13. education_professional.course
14. education_university.degree
15. housing_no
16. housing_yes
17. loan_no
18. loan_yes
19. poutcome_success
20. has_prev_contact
21. age
22. month_sin
23. month_cos
24. day_sin
25. day_cos

## Lưu ý

- Đảm bảo các giá trị one-hot encoding (job, marital, education, housing, loan) chỉ có một giá trị = 1 trong mỗi nhóm
- Các giá trị pca0 và pca1 cần được tính từ cùng mô hình PCA đã sử dụng khi huấn luyện
- Tất cả các giá trị phải khớp với định dạng dữ liệu đã được sử dụng khi huấn luyện mô hình
# **Overall**
## **Tóm tắt chương**
- Có 10 chương trong file code:
    - Chương 1: **Giới thiệu về bộ dữ liệu**. Mô tả tổng quan về bài toán dự đoán tiền gửi có kỳ hạn, xác định mục tiêu nghiên cứu là phân loại (Classification) và gom nhóm (Clustering). Giới thiệu chi tiết 41,188 dòng dữ liệu với các nhóm thuộc tính: thông tin khách hàng, lịch sử liên hệ, và bối cảnh kinh tế xã hội.
    - Chương 2: **Kiểm tra thông tin dữ liệu**. Thực hiện các bước kiểm tra chất lượng dữ liệu ban đầu (Data Quality Check). Kiểm tra kiểu dữ liệu, phát hiện và xử lý các giá trị bị thiếu (missing values) hoặc không hợp lệ để đảm bảo tính toàn vẹn của dữ liệu trước khi phân tích.
    - Chương 3: **EDA (Phân tích khám phá dữ liệu)**. Phân tích chi tiết sự phân bố của các biến mấu chốt và mối quan hệ của chúng với quyết định đăng ký (biến mục tiêu). Sử dụng biểu đồ và ma trận tương quan (Correlation Matrix) để nhận diện các yếu tố ảnh hưởng mạnh nhất (như thời gian liên hệ, lãi suất).
    - Chương 4: **Xây dựng hướng đi**. Xác định chiến lược phân tích và lựa chọn mô hình. Quyết định các thang đo hiệu suất (Metrics) phù hợp (ví dụ: F1-Score cho bài toán mất cân bằng). Định hướng các phương pháp xử lý dữ liệu nâng cao cần áp dụng.
    - Chương 5: **Xử lý dữ liệu nâng cao**. Thực hiện Feature Engineering chuyên sâu: Mã hóa biến phân loại (Encoding), chuẩn hóa dữ liệu (Scaling), và áp dụng kỹ thuật giảm chiều dữ liệu (PCA) cho các chỉ số kinh tế. Xử lý mất cân bằng dữ liệu (nếu có) để cải thiện độ nhạy của mô hình.
    - Chương 6: **Xây dựng mô hình**. Huấn luyện và tối ưu hóa các mô hình học máy. Phần 1: Xây dựng mô hình Phân lớp (như Random Forest, XGBoost) để dự đoán đăng ký. Phần 2: Xây dựng mô hình Gom cụm (K-Means) để phân khúc khách hàng theo hành vi và đặc điểm.
    - Chương 7: **Trực quan hoá kết quả mô hình**. Đánh giá và trình bày hiệu quả của các mô hình đã xây dựng. Sử dụng các công cụ trực quan (biểu đồ phân cụm, ROC curves) và phân tích lợi ích kinh tế (ROI) để chứng minh giá trị thực tế của giải pháp.
    - Chương 8: **Tính khả giải thích (Explainability)**. Áp dụng các kỹ thuật XAI (như Feature Importance) để làm rõ "hộp đen" của mô hình, giải thích tại sao mô hình đưa ra dự đoán cụ thể, giúp tăng độ tin cậy và hỗ trợ ra quyết định kinh doanh.
    - Chương 9: **Kết luận và Đề xuất**. Tổng hợp các phát hiện chính, trả lời các câu hỏi nghiên cứu đặt ra từ đầu. Rút ra các Insight quan trọng về nhóm khách hàng tiềm năng và đề xuất các chiến lược tiếp thị cải tiến, phân hóa theo từng cụm khách hàng.

### **Chi tiết**
- **Chương 1:** Giới thiệu bộ dữ liệu, link dataset.
- **Chương 2:** kiểm tra unique value, missing value, thống kê cơ bản, xử lý duration leakage, phân loại "unknow" thành biến phân loại riêng,pdays = 999 tạo cột mới tính toán, xoá hàng trùng lặp, encode target y thành y_encoded.
- **Chương 3:** EDA các biểu đồ sau:
    - Biến phân loại (làm lại sau khi encoded).
    - Phân tích lại phân bố và giá trị ngoại lệ.
    - Phân tích quan hệ biến phân loại và mục tiêu.
    - Ma trận tương quan.
        - Tỷ lệ đăng ký đóng góp theo kết quả chiến dịch trước, theo độ tuổi(thêm cột mới xong rồi sẽ xoá) biến phân loại, và tỷ lệ theo số lần liên lạc.
        - Phân tích.
- **Chương 4:** 
    - Giới thiệu thuật toán, thang đo đánh giá mô hình.
    - Giới thiệu hướng xử lý nâng cao sau xử lý cơ bản ở chương 2
        - Mất cân bằng lớp khi mà số khách hàng thành công chiếm ~10 chiến dịch trước: SMOTE 1:4.
        - Biến định tính: poutcome,job,marital,contact,month,..: OHE.
        - Biến có nhiều giá trị: Target encoding hoặc OHE.
        - Biến lệch: biến đổi log/can hoặc robust scaler.
        - Giảm chiều/đa cộng tuyến: PCA và feature select bằng random forest.
        - Tối ưu bằng optuna thay vì gridcv, tập trung f1, chọn kết quả mà không quá lệch với nhau.
- **Chương 5:**
    - Xử lý ngoại lai bằng robus scaler.
    - chia tập thành test train split 80 10 10 .
    - Chuẩn hoá bằng robust scaler.
    - mã hoá phân loại ohe.
    - pca 5 cột vĩ mô còn 2 thành pca0 và pca1 tránh đa cộng tuyến.
    - mã hoá biến chu kỳ.
    - Lựa chọn đặc trưng bằng rf, tầm quan trọng > median của tất cả đặc trưng.
        - SMOTE 1:4 trên tập train.
- **Chương 6:**
    - Chạy 3 mô hình phân lớp,chọn rf tốt nhất tối ưu bằng optuna với n=50 lần ra kết quả lưu.
    - Chạy 2 mô hình gom cụm, chọn k means tốt nhất với k=2, lưu mô hình.
- **Chương 7:**
    - Trực quan PCA
    - Trực quan T-SNE (fast)
    - elbow lại 
        - silhouette
        - confusion matrix của rf
        - precision-recall curve
        - f1 và threshold
        - roc curve
        - probability distribution
        - final metrics rf
        - giải thích
- **Chương 8:** 
    - Giải thích tính giả khả thích
    - Kết hợp gom cụm
    - Thực hiện trên dataframe xử lý cơ bản không nâng cao
    - OHE
    - bỏ biến có variance thấp
    - tính mean(trung vị)
    - in ra top 10 thuộc tính quan trọng của 2 cụm
    - trực quan đơn giản theo từng cột và cụm,pca
    - giải thích
- **Chương 9:**
    - Xây app streamlit
- **Chương 10:**
    - Trả lời 4 câu hỏi nghiên cứu
        - Câu 1 dựa từ top cột quan trọng ở tính giải khả thích
        - Cau 2 dựa từ tính kết quả phân lớp rf
        - Câu 3 dựa từ tính gom cụm và tính giải khả thích và trực quan kết quả
        - Câu 4 dựa từ tính kết quả cụm và tính giải khả thích và trực quan kết quả

## App streamlit
**Tóm tắt hoạt động:** Ứng dụng được xây dựng bằng **Streamlit** nhằm đưa mô hình học máy vào thực tế, hỗ trợ nhân viên ngân hàng tra cứu nhanh khả năng khách hàng đăng ký dịch vụ.

**Quy trình hoạt động:**
1.  **Nhập liệu:** Người dùng nhập thông tin thô của khách hàng (Tuổi, Nghề nghiệp, Tình trạng hôn nhân, v.v.) và các chỉ số kinh tế vĩ mô thông qua giao diện web thân thiện.

2. **Xử lý dữ liệu:** Hệ thống backend tự động thực hiện các bước Feature Engineering phức tạp:
    - Tính toán biến thời gian chu kỳ `sin/cos`.
    - Áp dụng PCA cho các chỉ số kinh tế.
    - Chuẩn hóa dữ liệu đầu vào khớp với định dạng huấn luyện.

3.  **Dự đoán & phân cụm (Core AI):**
    - Sử dụng mô hình **Random Forest** để dự đoán xác suất khách hàng đồng ý đăng ký (Yes/No).
    - Sử dụng mô hình **K-Means** để phân loại khách hàng vào các nhóm đặc thù (ví dụ: Nhóm lớn tuổi tiềm năng vs Nhóm trẻ năng động). Cụm 0 là mới mẻ tăng động cụm 1 là an nghỉ tuổi già. Bê nhận xét và insight trong code vô.

4.  **Hiển thị kết quả & Gợi ý:**
    - Trả về kết quả dự đoán rõ ràng ("Có thể đăng ký" / "Không").
    - Hiển thị các Gợi ý chiến lược tiếp thị (Marketing Strategy) được cá nhân hóa cho từng cụm khách hàng để tối ưu hóa tỷ lệ chuyển đổi.

5. **Lưu ý**
    - Phải code logic xử lý lại từ đầu vì lúc dầu bê nguyên code thành pkl bị lỗi.
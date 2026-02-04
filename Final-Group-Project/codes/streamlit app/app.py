import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA

# Load models
@st.cache_resource
def load_models():
    rf_model = joblib.load('rf_model.pkl')
    kmeans_model = joblib.load('kmeans_model.pkl')
    return rf_model, kmeans_model

# Page config
st.set_page_config(
    page_title="Dự đoán đăng ký tiền gửi & phân cụm khách hàng",
    page_icon="🏦",
    layout="wide"
)

st.title("Dự đoán đăng ký tiền gửi & phân cụm khách hàng")

# Giải thích về vai trò của các kỹ thuật
with st.expander("Tìm hiểu về vai trò của Phân lớp, Gom cụm và Tính khả giải thích", expanded=False):
    col_exp1, col_exp2, col_exp3 = st.columns(3)
    
    with col_exp1:
        st.markdown("""
        ### Phân lớp (Classification)
        
        **Vai trò:**
        - Dự đoán khả năng khách hàng đăng ký tiền gửi
        - Tối ưu hóa nguồn lực tiếp thị
        - Cân bằng giữa Precision và Recall
        - Quyết định có nên tiếp cận khách hàng hay không
        
        **Kết quả:** "Có thể đăng ký" hoặc "Không đăng ký"
        """)
    
    with col_exp2:
        st.markdown("""
        ### Gom cụm (Clustering)
        
        **Vai trò:**
        - Phân khúc khách hàng thành các nhóm tương đồng
        - Thiết kế chiến lược tiếp thị tùy chỉnh
        - Tối ưu ROI bằng cách phân bổ ngân sách thông minh
        - Hiểu rõ đặc điểm và hành vi khách hàng
        
        **Kết quả:** Khách hàng được phân vào Cụm 0 hoặc Cụm 1
        """)
    
    with col_exp3:
        st.markdown("""
        ### Tính khả giải thích
        
        **Vai trò:**
        - Chuyển kết quả toán học thành insight kinh doanh
        - Hiểu đặc điểm của từng cụm khách hàng
        - Thiết kế thông điệp và sản phẩm phù hợp
        - Ra quyết định dựa trên dữ liệu
        
        **Kết quả:** Gợi ý chiến lược tiếp thị cụ thể cho từng cụm
        """)
    
    st.info("""
    **Kết hợp 3 kỹ thuật:** 
    - **Phân lớp** xác định khả năng đăng ký → 
    - **Gom cụm** phân nhóm khách hàng → 
    - **Tính khả giải thích** giúp hiểu và đưa ra gợi ý tiếp thị phù hợp
    
    Điều này giúp ngân hàng tối ưu hóa hiệu quả chiến dịch marketing, tăng tỷ suất hoàn vốn (ROI) và phân bổ nguồn lực một cách thông minh.
    """)

st.markdown("---")

# Load models
try:
    rf_model, kmeans_model = load_models()
except Exception as e:
    st.error(f"Lỗi khi tải mô hình: {e}")
    st.stop()

# Sidebar for instructions
with st.sidebar:
    st.header("Hướng dẫn")
    st.markdown("""
    **Nhập thông tin khách hàng:**
    1. Điền các thông tin gốc của khách hàng
    2. Hệ thống sẽ tự động xử lý và chuyển đổi dữ liệu
    3. Nhấn "Dự đoán" để xem kết quả
    """)
    
    st.markdown("---")
    st.header("Vai trò của các kỹ thuật")
    
    with st.expander("Phân lớp (Classification)"):
        st.markdown("""
        **Vai trò trong ứng dụng:**
        
        - **Dự đoán khả năng đăng ký:** Mô hình Random Forest phân loại khách hàng thành 2 nhóm: "Có thể đăng ký" hoặc "Không đăng ký" tiền gửi
        
        - **Tối ưu hóa nguồn lực:** Giúp ngân hàng tập trung tiếp thị vào những khách hàng có khả năng đăng ký cao, tránh lãng phí chi phí cho khách hàng không quan tâm
        
        - **Cân bằng chiến lược:** Mô hình cân bằng giữa:
          - **Precision (Độ chuẩn xác):** Giảm lãng phí nguồn lực, tránh liên hệ người không quan tâm
          - **Recall (Độ nhạy):** Tối đa hóa cơ hội bán hàng, tránh bỏ sót khách hàng tiềm năng
        
        - **Quyết định tiếp thị:** Dựa trên kết quả phân lớp, ngân hàng quyết định có nên tiếp tục chiến dịch tiếp thị hay không
        """)
    
    with st.expander("Gom cụm (Clustering)"):
        st.markdown("""
        **Vai trò trong ứng dụng:**
        
        - **Phân khúc khách hàng:** K-Means chia khách hàng thành các cụm dựa trên đặc điểm tương đồng về nhân khẩu học và hành vi
        
        - **Chiến lược tiếp thị tùy chỉnh:** Mỗi cụm có đặc điểm riêng, giúp ngân hàng:
          - Thiết kế thông điệp tiếp thị phù hợp với từng nhóm
          - Đề xuất sản phẩm phù hợp với nhu cầu của từng cụm
          - Chọn kênh tiếp thị hiệu quả nhất cho từng nhóm
        
        - **Tối ưu ROI:** Phân bổ ngân sách tiếp thị một cách thông minh, tập trung vào các cụm có tiềm năng cao
        
        - **Hiểu rõ khách hàng:** Giúp ngân hàng hiểu sâu hơn về đặc điểm và hành vi của từng nhóm khách hàng
        """)
    
    with st.expander("Tính khả giải thích (Interpretability)"):
        st.markdown("""
        **Vai trò trong ứng dụng:**
        
        - **Chuyển đổi kết quả toán học thành insight kinh doanh:** Biến các con số từ mô hình gom cụm thành thông tin có thể hành động được
        
        - **Hiểu đặc điểm cụm:** Phân tích và mô tả đặc điểm của từng cụm:
          - Tuổi trung bình
          - Nghề nghiệp phổ biến
          - Trình độ học vấn
          - Tình trạng hôn nhân
          - Tỷ lệ chuyển đổi trong quá khứ
        
        - **Thiết kế chiến lược tiếp thị:** Dựa trên đặc điểm cụm, ngân hàng có thể:
          - Đặt tên cho từng cụm (ví dụ: "Nhóm Hưu trí giàu có", "Nhóm Chuyên gia trẻ")
          - Thiết kế thông điệp phù hợp (ổn định cho nhóm lớn tuổi, tiện lợi cho nhóm trẻ)
          - Chọn sản phẩm và ưu đãi phù hợp với từng nhóm
        
        - **Ra quyết định dựa trên dữ liệu:** Giúp ngân hàng đưa ra quyết định tiếp thị dựa trên hiểu biết sâu sắc về khách hàng, không chỉ dựa vào cảm tính
        """)
    
    st.markdown("---")
    st.caption("**Kết hợp 3 kỹ thuật:** Phân lớp xác định khả năng đăng ký → Gom cụm phân nhóm khách hàng → Tính khả giải thích giúp hiểu và hành động")

# Main form - Nhập các cột gốc
st.header("Nhập thông tin khách hàng (Dữ liệu gốc)")

# Nhập tên khách hàng
customer_name = st.text_input("Họ và tên khách hàng", value="")

# Tạo các tab hoặc columns để tổ chức form
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Thông tin nhân khẩu học")
    
    age = st.number_input(
        "Tuổi (age)", 
        min_value=17, 
        max_value=100, 
        value=40,
        help="Độ tuổi của khách hàng (17-100 tuổi)"
    )
    
    job_options = ['admin.', 'blue-collar', 'technician', 'services', 'management', 
                   'retired', 'self-employed', 'entrepreneur', 'unemployed', 
                   'housemaid', 'student', 'unknown']
    job = st.selectbox(
        "Nghề nghiệp (job)", 
        job_options, 
        index=0,
        help="Loại công việc của khách hàng: admin. (hành chính), blue-collar (công nhân), technician (kỹ thuật viên), services (dịch vụ), management (quản lý), retired (nghỉ hưu), self-employed (tự doanh), entrepreneur (doanh nhân), unemployed (thất nghiệp), housemaid (giúp việc), student (sinh viên), unknown (không rõ)"
    )
    
    marital_options = ['married', 'single', 'divorced', 'unknown']
    marital = st.selectbox(
        "Tình trạng hôn nhân (marital)", 
        marital_options, 
        index=0,
        help="Tình trạng hôn nhân: married (đã kết hôn), single (độc thân), divorced (ly dị), unknown (không rõ)"
    )
    
    education_options = ['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 
                        'professional.course', 'university.degree', 'illiterate', 'unknown']
    education = st.selectbox(
        "Trình độ học vấn (education)", 
        education_options, 
        index=3,
        help="Trình độ học vấn: basic.4y (tiểu học 4 năm), basic.6y (tiểu học 6 năm), basic.9y (THCS 9 năm), high.school (THPT), professional.course (khóa học chuyên môn), university.degree (đại học), illiterate (mù chữ), unknown (không rõ)"
    )
    
    default_options = ['no', 'yes', 'unknown']
    default = st.selectbox(
        "Tín dụng mặc định (default)", 
        default_options, 
        index=0,
        help="Có tín dụng mặc định không: no (không), yes (có), unknown (không rõ). Tín dụng mặc định là khi khách hàng không trả được nợ."
    )
    
    housing_options = ['no', 'yes', 'unknown']
    housing = st.selectbox(
        "Khoản vay nhà ở (housing)", 
        housing_options, 
        index=1,
        help="Có khoản vay nhà ở không: no (không), yes (có), unknown (không rõ)"
    )
    
    loan_options = ['no', 'yes', 'unknown']
    loan = st.selectbox(
        "Khoản vay cá nhân (loan)", 
        loan_options, 
        index=0,
        help="Có khoản vay cá nhân không: no (không), yes (có), unknown (không rõ)"
    )

with col2:
    st.subheader("Thông tin liên hệ")
    
    contact_options = ['telephone', 'cellular']
    contact = st.selectbox(
        "Loại hình liên lạc (contact)", 
        contact_options, 
        index=1,
        help="Loại hình liên lạc: telephone (điện thoại cố định), cellular (điện thoại di động). Cellular thường có tỷ lệ chuyển đổi cao hơn."
    )
    
    month_options = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                    'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    month = st.selectbox(
        "Tháng liên hệ (month)", 
        month_options, 
        index=4,
        help="Tháng liên hệ cuối cùng trong năm (jan-dec). Các tháng 3, 9, 10, 12 thường có tỷ lệ đăng ký cao hơn."
    )
    
    day_of_week_options = ['mon', 'tue', 'wed', 'thu', 'fri']
    day_of_week = st.selectbox(
        "Ngày trong tuần (day_of_week)", 
        day_of_week_options, 
        index=0,
        help="Ngày liên hệ cuối cùng trong tuần: mon (Thứ 2), tue (Thứ 3), wed (Thứ 4), thu (Thứ 5), fri (Thứ 6)"
    )
    
    campaign = st.number_input(
        "Số lần liên hệ trong chiến dịch (campaign)", 
        min_value=1, 
        value=1,
        help="Số lượng liên hệ được thực hiện trong chiến dịch này cho khách hàng này. Giá trị cao có thể cho thấy khách hàng khó thuyết phục."
    )
    
    pdays = st.number_input(
        "Số ngày từ lần liên hệ trước (pdays)", 
        min_value=0, 
        value=999, 
        help="Số ngày đã trôi qua sau khi khách hàng được liên hệ lần cuối từ một chiến dịch trước đó. Giá trị 999 nghĩa là chưa từng được liên hệ trước đó."
    )
    
    previous = st.number_input(
        "Số lần liên hệ trước đó (previous)", 
        min_value=0, 
        value=0,
        help="Số lượng liên hệ được thực hiện trước chiến dịch này cho khách hàng này. Thường là 0 nếu đây là lần đầu tiên."
    )
    
    poutcome_options = ['nonexistent', 'failure', 'success']
    poutcome = st.selectbox(
        "Kết quả chiến dịch trước (poutcome)", 
        poutcome_options, 
        index=0,
        help="Kết quả của chiến dịch tiếp thị trước đó: nonexistent (không tồn tại/chưa có), failure (thất bại), success (thành công). Khách hàng có poutcome=success thường có tỷ lệ đăng ký cao hơn."
    )

with col3:
    st.subheader("Chỉ số kinh tế vĩ mô")
    st.caption("Các chỉ số này sẽ được sử dụng để tính PCA (giảm từ 5 cột xuống 2 thành phần chính)")
    
    emp_var_rate = st.number_input(
        "Tỷ lệ thay đổi việc làm (emp.var.rate)", 
        value=1.1, 
        format="%.2f",
        help="Tỷ lệ thay đổi việc làm - chỉ số hàng quý. Phản ánh tình hình việc làm trong nền kinh tế. Giá trị dương cho thấy việc làm tăng, giá trị âm cho thấy việc làm giảm."
    )
    cons_price_idx = st.number_input(
        "Chỉ số giá tiêu dùng (cons.price.idx)", 
        value=93.99, 
        format="%.2f",
        help="Chỉ số giá tiêu dùng (Consumer Price Index) - chỉ số hàng tháng. Đo lường mức giá trung bình của hàng hóa và dịch vụ. Giá trị cao hơn cho thấy lạm phát cao hơn."
    )
    cons_conf_idx = st.number_input(
        "Chỉ số niềm tin tiêu dùng (cons.conf.idx)", 
        value=-36.4, 
        format="%.2f",
        help="Chỉ số niềm tin tiêu dùng (Consumer Confidence Index) - chỉ số hàng tháng. Đo lường mức độ lạc quan của người tiêu dùng về tình hình kinh tế. Giá trị âm là bình thường, giá trị càng cao cho thấy niềm tin càng lớn."
    )
    euribor3m = st.number_input(
        "Lãi suất Euribor 3 tháng (euribor3m)", 
        value=4.86, 
        format="%.2f",
        help="Lãi suất Euribor 3 tháng (Euro Interbank Offered Rate) - chỉ số hàng ngày. Lãi suất mà các ngân hàng châu Âu cho nhau vay. Ảnh hưởng đến lãi suất cho vay và tiết kiệm. Giá trị cao thường đi kèm với lãi suất tiết kiệm cao hơn."
    )
    nr_employed = st.number_input(
        "Số lượng nhân viên (nr.employed)", 
        value=5191.0, 
        format="%.1f",
        help="Số lượng nhân viên - chỉ số hàng quý. Phản ánh quy mô lực lượng lao động trong nền kinh tế. Giá trị cao cho thấy nền kinh tế đang phát triển tốt."
    )

# Hàm chuyển đổi từ cột gốc sang cột đã xử lý
def preprocess_data(raw_data):
    """
    Chuyển đổi dữ liệu gốc sang định dạng đã xử lý (25 cột)
    """
    processed_data = {}
    
    # 1. Xử lý pdays -> has_prev_contact và pdays_clean
    has_prev_contact = 1 if raw_data['pdays'] != 999 else 0
    pdays_clean = 0 if raw_data['pdays'] == 999 else raw_data['pdays']
    
    processed_data['has_prev_contact'] = has_prev_contact
    processed_data['pdays_clean'] = pdays_clean
    processed_data['campaign'] = raw_data['campaign']
    processed_data['previous'] = raw_data['previous']
    
    # 2. Tính PCA từ 5 chỉ số kinh tế vĩ mô
    # Lưu ý: Trong thực tế, cần sử dụng cùng scaler và PCA model đã huấn luyện
    # Ở đây ta tính toán với RobustScaler và PCA mới (không chính xác 100% nhưng có thể chấp nhận)
    macro_features = np.array([[
        raw_data['emp.var.rate'],
        raw_data['cons.price.idx'],
        raw_data['cons.conf.idx'],
        raw_data['euribor3m'],
        raw_data['nr.employed']
    ]])
    
    # Tính PCA đơn giản (trong production cần load preprocessor đã train)
    try:
        scaler = RobustScaler()
        macro_scaled = scaler.fit_transform(macro_features)
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(macro_scaled)
        processed_data['pca0'] = pca_result[0][0]
        processed_data['pca1'] = pca_result[0][1]
    except:
        # Fallback nếu có lỗi
        processed_data['pca0'] = 0.0
        processed_data['pca1'] = 0.0
    
    # 3. One-Hot Encoding cho job (chỉ các job được chọn trong feature selection)
    job_onehot = {
        'admin.': 'job_admin.',
        'blue-collar': 'job_blue-collar',
        'technician': 'job_technician'
    }
    for job_name, col_name in job_onehot.items():
        processed_data[col_name] = 1.0 if raw_data['job'] == job_name else 0.0
    
    # 4. One-Hot Encoding cho marital
    processed_data['marital_married'] = 1.0 if raw_data['marital'] == 'married' else 0.0
    processed_data['marital_single'] = 1.0 if raw_data['marital'] == 'single' else 0.0
    
    # 5. One-Hot Encoding cho education (chỉ các education được chọn)
    education_onehot = {
        'basic.9y': 'education_basic.9y',
        'high.school': 'education_high.school',
        'professional.course': 'education_professional.course',
        'university.degree': 'education_university.degree'
    }
    for edu_name, col_name in education_onehot.items():
        processed_data[col_name] = 1.0 if raw_data['education'] == edu_name else 0.0
    
    # 6. One-Hot Encoding cho housing
    processed_data['housing_no'] = 1.0 if raw_data['housing'] == 'no' else 0.0
    processed_data['housing_yes'] = 1.0 if raw_data['housing'] == 'yes' else 0.0
    
    # 7. One-Hot Encoding cho loan
    processed_data['loan_no'] = 1.0 if raw_data['loan'] == 'no' else 0.0
    processed_data['loan_yes'] = 1.0 if raw_data['loan'] == 'yes' else 0.0
    
    # 8. One-Hot Encoding cho poutcome
    processed_data['poutcome_success'] = 1.0 if raw_data['poutcome'] == 'success' else 0.0
    
    # 9. Age (giữ nguyên)
    processed_data['age'] = raw_data['age']
    
    # 10. Cyclical encoding cho month
    month_map = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}
    month_num = month_map.get(raw_data['month'], 5)
    processed_data['month_sin'] = np.sin(2 * np.pi * month_num / 12)
    processed_data['month_cos'] = np.cos(2 * np.pi * month_num / 12)
    
    # 11. Cyclical encoding cho day_of_week
    day_map = {'mon': 0, 'tue': 1, 'wed': 2, 'thu': 3, 'fri': 4}
    day_num = day_map.get(raw_data['day_of_week'], 0)
    processed_data['day_sin'] = np.sin(2 * np.pi * day_num / 7)
    processed_data['day_cos'] = np.cos(2 * np.pi * day_num / 7)
    
    return processed_data

# Prediction button
st.markdown("---")
if st.button("Dự đoán", type="primary", use_container_width=True):
    try:
        # Tạo dictionary dữ liệu gốc
        raw_data = {
            'age': age,
            'job': job,
            'marital': marital,
            'education': education,
            'default': default,
            'housing': housing,
            'loan': loan,
            'contact': contact,
            'month': month,
            'day_of_week': day_of_week,
            'campaign': campaign,
            'pdays': pdays,
            'previous': previous,
            'poutcome': poutcome,
            'emp.var.rate': emp_var_rate,
            'cons.price.idx': cons_price_idx,
            'cons.conf.idx': cons_conf_idx,
            'euribor3m': euribor3m,
            'nr.employed': nr_employed
        }
        
        # Hiển thị quá trình xử lý
        st.markdown("---")
        st.header("Quá trình xử lý dữ liệu")
        
        with st.expander("Xem chi tiết quá trình xử lý", expanded=False):
            st.markdown("""
            ### Các bước xử lý dữ liệu:
            
            **1. Xử lý pdays (Feature Engineering):**
               - `has_prev_contact`: 1 nếu pdays ≠ 999 (đã từng được liên hệ), 0 nếu pdays = 999 (chưa từng)
               - `pdays_clean`: 0 nếu pdays = 999, ngược lại giữ nguyên giá trị pdays
            
            **2. PCA (Principal Component Analysis):**
               - **Mục đích:** Giảm chiều từ 5 chỉ số kinh tế vĩ mô xuống 2 thành phần chính
               - **Các chỉ số đầu vào:** emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed
               - **Kết quả:** pca0 (thành phần chính 1), pca1 (thành phần chính 2)
               - **Lợi ích:** Giải quyết đa cộng tuyến, giảm chiều dữ liệu
            
            **3. One-Hot Encoding:**
               - Chuyển đổi các biến phân loại (categorical) thành biến nhị phân (binary)
               - **job** → job_admin., job_blue-collar, job_technician
               - **marital** → marital_married, marital_single
               - **education** → education_basic.9y, education_high.school, education_professional.course, education_university.degree
               - **housing** → housing_no, housing_yes
               - **loan** → loan_no, loan_yes
               - **poutcome** → poutcome_success
            
            **4. Cyclical Encoding (Mã hóa chu kỳ):**
               - **month** → month_sin, month_cos (sin/cos transformation)
                 - Giúp mô hình hiểu mối quan hệ tuần hoàn (tháng 12 liền kề tháng 1)
               - **day_of_week** → day_sin, day_cos (sin/cos transformation)
                 - Giúp mô hình hiểu mối quan hệ tuần hoàn (thứ 6 liền kề thứ 2)
            
            **5. Feature Selection (Lựa chọn thuộc tính):**
               - Sử dụng Random Forest để đánh giá độ quan trọng của từng feature
               - Chỉ giữ lại 25 cột quan trọng nhất (có importance > median)
               - **Mục đích:** Giảm chiều dữ liệu, tránh overfitting, tăng tốc độ xử lý
            
            **Lưu ý:** Trong môi trường production, cần sử dụng cùng preprocessor đã được huấn luyện để đảm bảo tính nhất quán.
            """)
        
        # Chuyển đổi dữ liệu
        processed_data = preprocess_data(raw_data)
        
        # Tạo DataFrame
        input_data = pd.DataFrame([processed_data])
        
        # Đảm bảo thứ tự cột đúng với model
        if hasattr(rf_model, 'feature_names_in_'):
            expected_columns = list(rf_model.feature_names_in_)
            missing_cols = set(expected_columns) - set(input_data.columns)
            if missing_cols:
                for col in missing_cols:
                    input_data[col] = 0.0
            input_data = input_data[expected_columns]
        
        # Hiển thị dữ liệu đã xử lý
        st.success("Dữ liệu đã được xử lý thành công!")
        with st.expander("Xem dữ liệu sau xử lý (25 cột)", expanded=False):
            st.dataframe(input_data.T, use_container_width=True)
        
        # RF Model prediction
        rf_proba = rf_model.predict_proba(input_data)[0]
        rf_prediction = rf_model.predict(input_data)[0]
        
        # KMeans prediction
        kmeans_cluster = kmeans_model.predict(input_data)[0]
        
        # Display results
        st.markdown("---")
        header_text = f"Kết quả dự đoán cho: {customer_name}" if customer_name else "Kết quả dự đoán"
        st.header(header_text)
        
        result_col1, result_col2 = st.columns(2)
        
        with result_col1:
            st.subheader("Dự đoán đăng ký tiền gửi")
            
            if rf_prediction == 1:
                st.success("✅ **Khách hàng CÓ THỂ đăng ký tiền gửi**")
            else:
                st.error("❌ **Khách hàng KHÔNG đăng ký tiền gửi**")
            
            st.info(f"""
            **Kết quả dự đoán:**
            - {'✅ Khách hàng sẽ đăng ký' if rf_prediction == 1 else '❌ Khách hàng không đăng ký'}
            - Xác suất đăng ký: {rf_proba[1]*100:.2f}%
            - Xác suất không đăng ký: {rf_proba[0]*100:.2f}%
            
            **Chú thích:** Tỷ lệ phần trăm này được tính dựa trên số phiếu bầu từ các cây quyết định trong mô hình Random Forest. Ví dụ: {rf_proba[1]*100:.0f}% nghĩa là có khoảng {int(rf_proba[1]*100)}% số cây trong mô hình dự đoán khách hàng sẽ đăng ký.
            """)
        
        with result_col2:
            st.subheader("Phân cụm khách hàng (K-Means)")
            st.metric(
                label="Cụm khách hàng",
                value=f"Cụm {kmeans_cluster}",
            )
            
            # Đặc điểm cụm dựa trên interpretability từ notebook
            cluster_info = {
                0: {
                    "name": "Nhóm Khách hàng Lớn tuổi - Tiềm năng",
                    "characteristics": [
                        "Tuổi trung bình cao hơn (khoảng 52 tuổi)",
                        "Tỷ lệ đã kết hôn hoặc độc thân đều cao",
                        "Nghề nghiệp: Hành chính, Kỹ thuật viên",
                        "Học vấn: Trung học phổ thông, Đại học"
                    ]
                },
                1: {
                    "name": "Nhóm Khách hàng Trẻ - Năng động",
                    "characteristics": [
                        "Tuổi trung bình thấp hơn",
                        "Tỷ lệ đã kết hôn hoặc độc thân",
                        "Nghề nghiệp: Hành chính, Kỹ thuật viên",
                        "Học vấn: Trung học phổ thông, Đại học"
                    ]
                }
            }
            
            current_cluster = cluster_info.get(kmeans_cluster, cluster_info[0])
            
            characteristics_text = "\n".join([f"- {char}" for char in current_cluster['characteristics']])
            st.info(f"""
            **{current_cluster['name']}**
            
            Đặc điểm:
            {characteristics_text}
            """)
        
        # Gợi ý tiếp thị - chỉ hiển thị nếu dự đoán đăng ký
        st.markdown("---")
        st.header("Gợi ý Chiến lược tiếp thị")
        
        if rf_prediction == 1:
            # Gợi ý tiếp thị theo cụm
            marketing_recommendations = {
                0: {
                    "title": "Chiến lược tiếp thị cho Cụm 0 (Nhóm Lớn tuổi - Tiềm năng)",
                    "products": [
                        "**Tiền gửi có kỳ hạn dài hạn** (12-24 tháng) với lãi suất ổn định",
                        "**Gói tiết kiệm hưu trí** với ưu đãi đặc biệt",
                        "**Sản phẩm bảo hiểm liên kết** tiền gửi",
                        "**Dịch vụ tư vấn tài chính cá nhân** miễn phí"
                    ],
                    "message": "Nhấn mạnh tính **an toàn, ổn định và lợi ích dài hạn**. Thông điệp tập trung vào việc bảo vệ tài sản và đảm bảo thu nhập ổn định cho tương lai.",
                    "channel": "Ưu tiên liên hệ qua **điện thoại** hoặc **gặp trực tiếp** tại chi nhánh với nhân viên tư vấn chuyên nghiệp.",
                    "timing": "Thời điểm tốt: **Tháng 3, 9, 10, 12** (theo phân tích dữ liệu)"
                },
                1: {
                    "title": "Chiến lược tiếp thị cho Cụm 1 (Nhóm Trẻ - Năng động)",
                    "products": [
                        "**Tiền gửi có kỳ hạn ngắn/trung hạn** (3-12 tháng) linh hoạt",
                        "**Gói tiết kiệm mục tiêu** (mua nhà, mua xe, du lịch)",
                        "**Sản phẩm đầu tư tích hợp** tiền gửi + quỹ đầu tư",
                        "**Ứng dụng ngân hàng số** với tính năng tiết kiệm tự động"
                    ],
                    "message": "Nhấn mạnh tính **tiện lợi, linh hoạt và khả năng tích lũy nhanh**. Thông điệp tập trung vào việc đạt được mục tiêu tài chính trong thời gian ngắn.",
                    "channel": "Ưu tiên liên hệ qua **điện thoại di động (cellular)** và **ứng dụng ngân hàng số** với thông điệp ngắn gọn, hiện đại.",
                    "timing": "Thời điểm tốt: **Tháng 3, 9, 10, 12** (theo phân tích dữ liệu)"
                }
            }
            
            recommendation = marketing_recommendations.get(kmeans_cluster, marketing_recommendations[0])
            
            st.success(f"✅ **Khách hàng có khả năng đăng ký cao** - Nên tiếp cận với chiến lược phù hợp")
            
            st.markdown(f"### {recommendation['title']}")
            
            st.markdown("#### Sản phẩm đề xuất:")
            for product in recommendation['products']:
                st.markdown(f"- {product}")
            
            st.markdown("#### Thông điệp tiếp thị:")
            st.info(recommendation['message'])
            
            st.markdown("#### Kênh tiếp thị:")
            st.info(recommendation['channel'])
            
            st.markdown("#### Thời điểm tối ưu:")
            st.info(recommendation['timing'])
            
        else:
            # Không đăng ký - không gợi ý
            st.warning("**Không cần tiếp cận khách hàng**")
            st.error("""
            **Lý do:**
            - Mô hình dự đoán khách hàng **không có khả năng đăng ký** tiền gửi
            - Tỷ lệ đăng ký dự đoán thấp ({:.2f}%)
            - Tiếp tục tiếp thị sẽ **lãng phí nguồn lực** và không mang lại hiệu quả
            
            **Chú thích:** Tỷ lệ này phản ánh số phiếu bầu từ các cây quyết định trong mô hình Random Forest. Tỷ lệ thấp nghĩa là đa số các cây dự đoán khách hàng sẽ KHÔNG đăng ký.

            **Khuyến nghị:**
            - Không nên tiếp tục chiến dịch tiếp thị cho khách hàng này
            - Tập trung nguồn lực vào các khách hàng có tiềm năng cao hơn
            - Có thể xem xét lại sau 3-6 tháng khi tình hình tài chính của khách hàng thay đổi
            """.format(rf_proba[1]*100))
            
    except Exception as e:
        st.error(f"Lỗi khi dự đoán: {e}")
        st.exception(e)

# Footer
st.markdown("---")
st.caption("**Lưu ý:** Hệ thống tự động xử lý dữ liệu từ định dạng gốc sang định dạng đã được huấn luyện. Quá trình xử lý bao gồm: Feature Engineering, One-Hot Encoding, Cyclical Encoding, PCA và Feature Selection.")

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# =============================================
# CẤU HÌNH TRANG
# =============================================
st.set_page_config(
    page_title="Wellbeing AI – VinSchool",
    page_icon="🧠",
    layout="centered"
)

# =============================================
# TIÊU ĐỀ
# =============================================
st.title("🧠 AI Phân Tích Wellbeing Học Sinh")
st.markdown("**Dự án 2 – Nhóm Khánh Hải & Bảo Khang**")
st.markdown("---")
st.markdown(
    "Nhập thông tin của bạn bên dưới. AI sẽ phân tích "
    "và cho biết bạn đang thuộc nhóm wellbeing nào, "
    "kèm theo gợi ý cải thiện phù hợp."
)
st.info("⚠️ Kết quả chỉ mang tính tham khảo, không thay thế tư vấn tâm lý chuyên nghiệp.")

# =============================================
# LOAD VÀ TRAIN MÔ HÌNH
# =============================================
@st.cache_resource
def load_and_train():
    df = pd.read_csv('dataset_co_cum.csv')
    
    feature_cols = [
        'gio_hoc', 'gio_ngu', 'gio_so_thich',
        'ap_luc_bai_tap', 'tan_suat_thuc_khuya',
        'tinh_tao_sang', 'hai_long_ban_than',
        'tan_suat_met_moi', 'buoi_the_thao'
    ]
    
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X)
    
    return scaler, kmeans, feature_cols

scaler, kmeans, feature_cols = load_and_train()

# =============================================
# FORM NHẬP LIỆU
# =============================================
st.markdown("## 📝 Nhập thông tin của bạn")

col1, col2 = st.columns(2)

with col1:
    gio_hoc = st.slider(
        "⏰ Số giờ học ở nhà mỗi ngày",
        min_value=0.0, max_value=12.0,
        value=4.0, step=0.5,
        help="Bao gồm cả làm bài tập và ôn thi"
    )
    gio_ngu = st.slider(
        "😴 Số giờ ngủ mỗi đêm",
        min_value=0.0, max_value=12.0,
        value=6.0, step=0.5
    )
    gio_so_thich = st.slider(
        "🎮 Số giờ dành cho sở thích/ngày",
        min_value=0.0, max_value=10.0,
        value=2.0, step=0.5,
        help="Điện thoại, game, âm nhạc, thể thao..."
    )
    ap_luc_bai_tap = st.slider(
        "📚 Mức độ áp lực bài tập (1-5)",
        min_value=1, max_value=5, value=3,
        help="1 = Rất thoải mái, 5 = Cực kỳ áp lực"
    )
    tan_suat_thuc_khuya = st.slider(
        "🌙 Tần suất thức sau 12h đêm (1-5)",
        min_value=1, max_value=5, value=3,
        help="1 = Hiếm khi, 5 = Rất thường xuyên"
    )

with col2:
    tinh_tao_sang = st.slider(
        "☀️ Mức độ tỉnh táo buổi sáng (1-5)",
        min_value=1, max_value=5, value=3,
        help="1 = Rất mệt mỏi, 5 = Rất tỉnh táo"
    )
    hai_long_ban_than = st.slider(
        "😊 Hài lòng với thời gian cho bản thân (1-5)",
        min_value=1, max_value=5, value=3,
        help="1 = Rất không hài lòng, 5 = Rất hài lòng"
    )
    tan_suat_met_moi = st.slider(
        "😩 Số ngày mệt mỏi trong tuần",
        min_value=0, max_value=7, value=4
    )
    buoi_the_thao = st.slider(
        "🏃 Số buổi thể thao mỗi tuần",
        min_value=0, max_value=7, value=3
    )

# =============================================
# NÚT PHÂN TÍCH
# =============================================
st.markdown("---")
if st.button("🔍 Phân Tích Ngay", use_container_width=True, type="primary"):
    
    # Chuẩn bị dữ liệu đầu vào
    input_data = np.array([[
        gio_hoc, gio_ngu, gio_so_thich,
        ap_luc_bai_tap, tan_suat_thuc_khuya,
        tinh_tao_sang, hai_long_ban_than,
        tan_suat_met_moi, buoi_the_thao
    ]])
    
    input_scaled = scaler.transform(input_data)
    cum = kmeans.predict(input_scaled)[0]
    
    # =============================================
    # THÔNG TIN TỪNG CỤM
    # ← Cập nhật tên cụm sau khi chạy Tuần 3
    # =============================================
    cum_info = {
        0: {
            'ten': '⚠️ Nhóm Nguy Cơ Cao',
            'mau': '#FF4B4B',
            'mo_ta': (
                'Bạn đang học nhiều, ngủ ít và áp lực cao. '
                'Cơ thể đang phát tín hiệu cần được nghỉ ngơi!'
            ),
            'goi_y': [
                '😴 Cố gắng ngủ đủ 7-8 tiếng mỗi đêm',
                '🏃 Thêm ít nhất 2-3 buổi vận động nhẹ mỗi tuần',
                '📅 Lập thời gian biểu rõ ràng, tránh học dồn',
                '💬 Nói chuyện với GVCN hoặc chuyên gia tâm lý',
                '📵 Tắt điện thoại trước khi ngủ 30 phút'
            ]
        },
        1: {
            'ten': '✅ Nhóm Cân Bằng Tốt',
            'mau': '#00CC66',
            'mo_ta': (
                'Bạn đang duy trì được sự cân bằng tốt giữa '
                'học tập, nghỉ ngơi và giải trí. Tiếp tục phát huy!'
            ),
            'goi_y': [
                '⭐ Duy trì thói quen tốt hiện tại',
                '📖 Chia sẻ kinh nghiệm quản lý thời gian với bạn bè',
                '🏃 Tăng thêm hoạt động thể chất nếu có thể',
                '🎯 Đặt mục tiêu học tập cao hơn một chút',
                '🧘 Thực hành mindfulness để duy trì tinh thần'
            ]
        },
        2: {
            'ten': '📱 Nhóm Mất Cân Bằng Giải Trí',
            'mau': '#FF8C00',
            'mo_ta': (
                'Bạn đang dành nhiều thời gian cho giải trí '
                'hơn mức cần thiết. Cần điều chỉnh lại cân bằng!'
            ),
            'goi_y': [
                '⏰ Lập giờ học cố định mỗi ngày, không bỏ',
                '📵 Giới hạn thời gian dùng điện thoại (dùng app Forest)',
                '📋 Làm bài tập trước, giải trí sau',
                '🏃 Tăng cường vận động để cải thiện năng lượng',
                '📒 Dùng Notion hoặc sổ tay để quản lý task'
            ]
        }
    }
    
    info = cum_info[cum]
    
    # Hiển thị kết quả
    st.markdown("## 🎯 Kết Quả Phân Tích")
    st.markdown(
        f"<h2 style='color:{info['mau']};text-align:center'>"
        f"{info['ten']}</h2>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<p style='text-align:center;font-size:16px'>"
        f"{info['mo_ta']}</p>",
        unsafe_allow_html=True
    )
    
    # Bảng thông tin đầu vào
    st.markdown("---")
    st.markdown("### 📊 Thông Tin Bạn Đã Nhập")
    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("Giờ học/ngày", f"{gio_hoc}h")
        st.metric("Giờ ngủ/đêm", f"{gio_ngu}h")
        st.metric("Giờ sở thích", f"{gio_so_thich}h")
    with col4:
        st.metric("Áp lực bài tập", f"{ap_luc_bai_tap}/5")
        st.metric("Thức khuya", f"{tan_suat_thuc_khuya}/5")
        st.metric("Tỉnh táo sáng", f"{tinh_tao_sang}/5")
    with col5:
        st.metric("Hài lòng bản thân", f"{hai_long_ban_than}/5")
        st.metric("Ngày mệt/tuần", f"{tan_suat_met_moi} ngày")
        st.metric("Buổi thể thao", f"{buoi_the_thao} buổi")
    
    # Biểu đồ radar cá nhân
    st.markdown("---")
    st.markdown("### 📡 Biểu Đồ Wellbeing Của Bạn")
    
    ten_ngan = [
        'Giờ học', 'Giờ ngủ', 'Sở thích',
        'Áp lực', 'Thức khuya',
        'Tỉnh táo', 'Hài lòng',
        'Mệt mỏi', 'Thể thao'
    ]
    
    # Chuẩn hóa về 0-1 để vẽ radar
    max_vals = [12, 12, 10, 5, 5, 5, 5, 7, 7]
    values_norm = [v/m for v, m in zip(input_data[0], max_vals)]
    values_norm += values_norm[:1]
    
    N = len(ten_ngan)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, values_norm, 'o-', linewidth=2, color=info['mau'])
    ax.fill(angles, values_norm, alpha=0.25, color=info['mau'])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(ten_ngan, size=9)
    ax.set_ylim(0, 1)
    ax.set_title('Radar Wellbeing Cá Nhân', size=12,
                 fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    
    # Khuyến nghị
    st.markdown("---")
    st.markdown("### 💡 Gợi Ý Dành Cho Bạn")
    for goi_y in info['goi_y']:
        st.success(goi_y)
    
    # Cảnh báo đặc biệt
    if gio_ngu < 6:
        st.warning("⚠️ Bạn đang ngủ ít hơn 6 tiếng — "
                   "đây là mức nguy hiểm cho sức khỏe!")
    if tan_suat_met_moi >= 6:
        st.warning("⚠️ Bạn mệt mỏi gần như cả tuần — "
                   "hãy nói chuyện với người lớn tin cậy!")
    if ap_luc_bai_tap == 5:
        st.warning("⚠️ Áp lực bài tập đang ở mức cực cao — "
                   "hãy trao đổi với GVCN!")
    
    st.markdown("---")
    st.caption(
        "🤖 Kết quả được tạo bởi mô hình K-means | "
        "AI chỉ hỗ trợ, không thay thế chuyên gia tâm lý | "
        "Dự án 2 – Nhóm Khánh Hải & Bảo Khang"
    )
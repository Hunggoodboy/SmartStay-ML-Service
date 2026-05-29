import pandas as pd
import pickle
from models import roomPost, predictResult
import os
print("1. Đang nạp các bộ não AI...")

# Lấy đường dẫn chính xác của thư mục chứa file excuteModel.py (tức là thư mục ml_core)
current_dir = os.path.dirname(__file__)

# Tạo đường dẫn tuyệt đối nối từ ml_core sang saved_models
features_path = os.path.join(current_dir, '../saved_models/features_list.pkl')
price_model_path = os.path.join(current_dir, '../saved_models/xgboost_price_model.pkl')
rented_model_path = os.path.join(current_dir, '../saved_models/xgboost_rented_model.pkl')

# Rã đông 3 file bảo bối
with open(features_path, 'rb') as f:
    features_list = pickle.load(f)

with open(price_model_path, 'rb') as f:
    price_model = pickle.load(f)

with open(rented_model_path, 'rb') as f:
    rented_model = pickle.load(f)

print("✅ Đã nạp thành công!\n")

#Object


# ==========================================
# 2. Xử lý
# ==========================================

def processPredictPrice(roomPost, expectPrice):
    acreage = roomPost.acreage
    district = roomPost.district
    city = roomPost.city
    interior = roomPost.interior
    utilities = roomPost.utilities
    # Mức giá mà chủ nhà định đăng

    print(f"🏠 Đang phân tích căn phòng: {acreage}m2 tại {district}, {city}...")

    # ==========================================
    # 3. ÉP KHUÔN DỮ LIỆU (Giống hệt lúc Train)
    # ==========================================
    # Tạo một dòng dữ liệu (DataFrame) toàn số 0, có các cột giống y hệt Cuốn từ điển
    input_df = pd.DataFrame(columns=features_list)
    input_df.loc[0] = 0 # Khởi tạo tất cả bằng 0

    # Điền Diện tích
    if 'acreage' in input_df.columns:
        input_df.at[0, 'acreage'] = acreage

    # Bật đèn (số 1) cho Quận và Thành phố
    col_district = f"district_{district}"
    if col_district in input_df.columns:
        input_df.at[0, col_district] = 1

    col_city = f"city_{city}"
    if col_city in input_df.columns:
        input_df.at[0, col_city] = 1

    # Bật đèn (số 1) cho Nội thất và Tiện ích
    for item in interior:
        col_name = f"interior_{item}"
        if col_name in input_df.columns:
            input_df.at[0, col_name] = 1

    for item in utilities:
        col_name = f"utility_{item}"
        if col_name in input_df.columns:
            input_df.at[0, col_name] = 1

    # ==========================================
    # 4. CHẠY AI DỰ ĐOÁN
    # ==========================================

    # A. Dự đoán Giá (Chỉ dùng các thông tin trên)
    predicted_price = price_model.predict(input_df)[0]

    # B. Dự đoán % có người thuê
    # Phải copy input_df và nhét thêm mức giá chủ nhà muốn vào mới đoán được
    input_rent = input_df.copy()
    input_rent['price'] = expectPrice

    # predict_proba trả về [Xác_suất_Ế, Xác_suất_Thuê]
    # Ta lấy cột số 1 (Xác suất được thuê)
    rent_probability = rented_model.predict_proba(input_rent)[0][1] * 100

    # ==========================================
    # 5. IN KẾT QUẢ
    # ==========================================
    print("\n" + "="*40)
    print("🎯 KẾT QUẢ DỰ ĐOÁN TỪ AI:")
    print("="*40)
    print(f"💰 Mức giá hợp lý AI khuyên dùng: {predicted_price:,.0f} VNĐ")
    print(f"📊 Nếu chủ nhà đăng giá {expectPrice:,.0f} VNĐ:")
    print(f"   => Tỷ lệ chốt phòng thành công: {rent_probability:.1f}%")
    print("="*40)
    return predictResult(predicted_price, rent_probability)
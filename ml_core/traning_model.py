import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor, XGBClassifier

print("1. Đang đọc dữ liệu...")
df = pd.read_csv('dataset/Data_Traning_MachineLearning_Combined_Final.csv')

# --- BƯỚC 1: TIỀN XỬ LÝ (GOM NHÓM & ONE-HOT ENCODING) ---
print("2. Đang tiến hành Tiền xử lý dữ liệu...")

X_raw = df[['acreage', 'district', 'city', 'interior', 'utilities']].copy()
y_price = df['price']
y_rented = df['is_rented']

# --- NÂNG CẤP: Gom nhóm các Quận ít dữ liệu ---
# Tính số lần xuất hiện của mỗi quận
district_counts = X_raw['district'].value_counts()
# Lấy danh sách các quận xuất hiện dưới 10 lần
rare_districts = district_counts[district_counts < 10].index
# Thay tên các quận đó thành 'Quan_Khac'
X_raw['district'] = X_raw['district'].replace(rare_districts, 'Quan_Khac')

# --- NÂNG CẤP: Gom nhóm Thành phố (Đề phòng có thành phố lạ) ---
city_counts = X_raw['city'].value_counts()
rare_cities = city_counts[city_counts < 5].index
X_raw['city'] = X_raw['city'].replace(rare_cities, 'City_Khac')


# 1. Ép kiểu cho district và city
X_encoded = pd.get_dummies(X_raw, columns=['district', 'city'])

# 2. Xử lý cột interior và utilities bằng One-Hot Encoding
all_interiors = set([item.strip() for sublist in df['interior'].dropna().str.split(',') for item in sublist])
all_utilities = set([item.strip() for sublist in df['utilities'].dropna().str.split(',') for item in sublist])

for item in all_interiors:
    X_encoded[f'interior_{item}'] = df['interior'].str.contains(item, case=False, na=False).astype(int)

for item in all_utilities:
    X_encoded[f'utility_{item}'] = df['utilities'].str.contains(item, case=False, na=False).astype(int)

X_encoded = X_encoded.drop(columns=['interior', 'utilities'])

# LƯU LẠI CUỐN TỪ ĐIỂN
features_list = X_encoded.columns.tolist()
with open('../saved_models/features_list.pkl', 'wb') as f:
    pickle.dump(features_list, f)

# --- BƯỚC 2: HUẤN LUYỆN MÔ HÌNH ĐỊNH GIÁ (XGBRegressor) ---
print("3. Đang huấn luyện Mô hình Định giá...")
X_train, X_test, y_price_train, y_price_test = train_test_split(X_encoded, y_price, test_size=0.2, random_state=42)

price_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
price_model.fit(X_train, y_price_train)

with open('../saved_models/xgboost_price_model.pkl', 'wb') as f:
    pickle.dump(price_model, f)


# --- BƯỚC 3: HUẤN LUYỆN MÔ HÌNH DỰ ĐOÁN % THUÊ (XGBClassifier) ---
print("4. Đang huấn luyện Mô hình Dự đoán tỷ lệ %...")
X_rented = X_encoded.copy()
X_rented['price'] = y_price

X_train_r, X_test_r, y_rented_train, y_rented_test = train_test_split(X_rented, y_rented, test_size=0.2, random_state=42)

rented_model = XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss')
rented_model.fit(X_train_r, y_rented_train)

with open('../saved_models/xgboost_rented_model.pkl', 'wb') as f:
    pickle.dump(rented_model, f)

print("🎉 Hoàn tất! Đã xuất xưởng 3 file .pkl an toàn và thông minh hơn!")
# 🏡 SmartStay AI - Nền tảng Trí tuệ Nhân tạo Bất động sản

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)]()
[![Framework](https://img.shields.io/badge/framework-Flask-lightgrey.svg)]()
[![Machine Learning](https://img.shields.io/badge/ML-XGBoost-orange.svg)]()
[![Computer Vision](https://img.shields.io/badge/CV-YOLOv8-yellow.svg)]()

> **SmartStay AI Service** là một Microservice độc lập, đóng vai trò là "bộ não" phân tích dữ liệu cho hệ sinh thái quản lý phòng trọ **SmartStay**. Service này cung cấp sức mạnh thị giác máy tính và học máy để tự động hóa quy trình đăng bài và tối ưu hóa doanh thu cho chủ nhà.

---

## ✨ Tính năng Cốt lõi (Key Features)

* 👁️ **Thị giác Máy tính (AI Auto-Tagging):** Sử dụng mô hình nhận diện ảnh **YOLOv8** để quét không gian phòng. Tự động trích xuất các tiện ích và nội thất (Điều hòa, Tủ lạnh, Tivi, Giường...) ngay từ bức ảnh do người dùng tải lên, giúp tiết kiệm 80% thời gian nhập liệu.
* 💰 **Định giá Thông minh (Price Regressor):** Sử dụng thuật toán Hồi quy cực hạn (**XGBRegressor**) phân tích hàng nghìn dữ liệu lịch sử. AI sẽ tự động phân tích *Vị trí (Quận/Thành phố) + Diện tích + Tiện ích* để đưa ra mức giá cho thuê cạnh tranh nhất.
* 📊 **Dự báo Chốt phòng (Rent Probability):** Sử dụng thuật toán Phân loại (**XGBClassifier**) để "bắt mạch" thị trường. Khi chủ nhà nhập mức giá mong muốn, AI sẽ tính toán ngay **Tỷ lệ % khả năng có người thuê**, giúp chủ nhà điều chỉnh kỳ vọng hợp lý.

---

## 🛠 Công nghệ Sử dụng (Tech Stack)

* **Core:** Python 3.10+
* **Web Server:** Flask, Flask-CORS
* **Machine Learning:** XGBoost, Scikit-learn, Pandas, NumPy
* **Computer Vision:** Ultralytics (YOLOv8), OpenCV

---

## 🚀 Hướng dẫn Cài đặt & Khởi chạy (Local Development)

### 1. Yêu cầu hệ thống
* Python 3.10 trở lên.
* **Đặc biệt với macOS (Chip M-series):** Bạn cần cài đặt thư viện `libomp` để kích hoạt tính năng chạy đa luồng cho XGBoost:
  ```bash
  brew install libomp
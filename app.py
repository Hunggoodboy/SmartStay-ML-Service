from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
from flask_cors import CORS
from models import roomPost, predictResult
from ml_core.excuteModel import processPredictPrice
app = Flask(__name__)
model = YOLO('saved_models/best.pt')
CORS(app)

VIETNAMESE_MAP = {
    "tv": "Tivi",
    "bed": "Giường",
    "chair": "Ghế",
    "clock": "Đồng hồ",
    "console": "Tủ/Kệ",
    "door": "Cửa ra vào",
    "fan": "Quạt",
    "light": "Bóng đèn",
    "sofa": "Ghế Sofa",
    "table": "Bàn"
}
@app.route('/', methods = ['GET'])
def home():  # put application's code here
    return render_template('index.html')

@app.route('/predict/image', methods = ['POST'])
def predictImage():
    if 'file' not in request.files :
        return jsonify({"error" :  "Không tìm thấy file"}), 400
    files = request.files.getlist('file')
    detected_items = set()
    for file in files :
        if file.filename == '':
            return jsonify({"success": False, "error": "Chưa chọn file"}), 400
        try:
            #Chuyển đổi từ file ảnh sang mảng 1 chiều
            file_bytes = np.frombuffer(file.read(), np.uint8)
            #Chuyển đổi từ vector 1 chiều vừa lấy sang vector không gian 3 chiều, có RGB ảnh
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            #Quét ảnh cần gửi
            results = model(image)
            for result in results:
                for box in result.boxes:
                    classId = int(box.cls[0])
                    className = model.names[classId]
                    classNameVietnamese = VIETNAMESE_MAP.get(className.lower(), className)
                    detected_items.add(classNameVietnamese)
        except Exception as e:
            return jsonify({"success" : False , "error" : str(e)}), 500
    return jsonify({
        "success": True,
        "detected_amenities": list(detected_items)
    }), 200

@app.route('/predict/price', methods = ['POST'])
def predictPrice():
    data = request.get_json()
    room = roomPost(data.get('acreage'), data.get('district'), data.get('city'), data.get('interior'), data.get('utilities'))
    exPrice = data.get('expectPrice')
    predictResult = processPredictPrice(room, exPrice)
    return jsonify({
        "success": True,
        "data": {
            "predicted_price" : float(predictResult.predicted_price),
            "rent_probability" : float(predictResult.rent_probability)
        }
    }), 200
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

from flask import Flask, request, jsonify
import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
with open("LRredwine.pkl","rb") as a:
    linear_red = pickle.load(a)

with open("LRwhitewine.pkl","rb") as b:
    linear_white = pickle.load(b)

with open("LGredwine.pkl","rb") as c:
    logistic_red = pickle.load(c)

with open("LGwhitewine.pkl","rb") as d:
    logistic_white = pickle.load(d)

app = FastAPI()


@app.get("/")  # Thêm route cho trang chủ
def home():
    return "Welcome to the Wine Quality Prediction API!"

class WineInput(BaseModel):
    wine_type: str  # "red" hoặc "white"
    features: list[float]  # Danh sách giá trị input

@app.post('/predict')
def predict(input_data: WineInput):
    try:
        wine_type = input_data.wine_type
        features = input_data.features

        # Kiểm tra loại rượu
        if wine_type not in ["red", "white"]:
            return {"error": "wine_type phải là 'red' hoặc 'white'"}

        # Chuyển dữ liệu thành DataFrame
        X_input = pd.DataFrame([features])

        # Chọn mô hình phù hợp
        if wine_type == "red":
            pred_linear = linear_red.predict(X_input)[0]
            pred_logistic = logistic_red.predict(X_input)[0]
        else:
            pred_linear = linear_white.predict(X_input)[0]
            pred_logistic = logistic_white.predict(X_input)[0]

        return {
            "wine_type": wine_type,
            "predicted_quality": round(pred_linear, 2),
            "is_high_quality": bool(pred_logistic)
        }

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=5000)
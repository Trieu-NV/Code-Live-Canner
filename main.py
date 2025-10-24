from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from typing import List

# THAY ĐỔI 1: Import toàn bộ mô-đun
import preprocessing 

# Thêm CORS
from fastapi.middleware.cors import CORSMiddleware

# --- Định nghĩa Pydantic Model (Giữ nguyên) ---
class ClinicalDataInput(BaseModel):
    age: int
    gender: str = Field(..., pattern="^(Male|Female)$") 
    bmi: float
    alcohol_consumption: str = Field(..., pattern="^(Never|Occasional|Regular)$") 
    smoking_status: str = Field(..., pattern="^(Never|Former|Current)$")        
    hepatitis_b: int = Field(..., ge=0, le=1) 
    hepatitis_c: int = Field(..., ge=0, le=1)
    liver_function_score: float
    alpha_fetoprotein_level: float
    cirrhosis_history: int = Field(..., ge=0, le=1)
    family_history_cancer: int = Field(..., ge=0, le=1)
    physical_activity_level: str = Field(..., pattern="^(Low|Moderate|High)$") 
    diabetes: int = Field(..., ge=0, le=1)

    class Config:
        json_schema_extra = {
            "example": {
                "age": 68,
                "gender": "Female",
                "bmi": 18.1,
                "alcohol_consumption": "Regular",
                "smoking_status": "Former",
                "hepatitis_b": 0,
                "hepatitis_c": 0,
                "liver_function_score": 51.9,
                "alpha_fetoprotein_level": 16.5,
                "cirrhosis_history": 0,
                "family_history_cancer": 0,
                "physical_activity_level": "Low",
                "diabetes": 1
            }
        }

class PredictionOutput(BaseModel):
    prediction: int
    probability_0: float
    probability_1: float

# --- Khởi tạo ứng dụng FastAPI ---
app = FastAPI(
    title="API Dự đoán Ung thư Gan",
    description="API này nhận dữ liệu lâm sàng và dự đoán khả năng bị ung thư gan.",
    version="1.0.0"
)

# Thêm CORS (Giữ nguyên)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Tải Model và Bộ tiền xử lý ---
model = None

@app.on_event("startup")
def load_model_and_processor():
    global model
    
    # THAY ĐỔI 2: Tôi thấy log của bạn là 'canner.pkl', tôi sẽ dùng tên này
    model_path = "canner.pkl" 
    data_csv_path = "data.csv"

    print(f"Đang tải model từ {model_path}...")
    try:
        model = joblib.load(model_path)
        print("-> Model đã tải thành công.")
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file model '{model_path}'.")
        raise
    except Exception as e:
        print(f"LỖI: Không thể tải model. Lỗi: {e}")
        raise

    # THAY ĐỔI 3: Gọi hàm thông qua mô-đun
    try:
        preprocessing.load_and_prepare_processor(data_csv_path)
        print("-> Bộ tiền xử lý đã sẵn sàng.")
    except Exception as e:
        print(f"LỖI: Không thể khởi tạo bộ tiền xử lý. Lỗi: {e}")
        raise

# --- Định nghĩa API Endpoint ---
@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict_liver_cancer(input_data: ClinicalDataInput):
    """
    Nhận dữ liệu lâm sàng và trả về dự đoán ung thư gan cùng xác suất.
    """
    
    # THAY ĐỔI 4: Kiểm tra biến gốc trong mô-đun 'preprocessing'
    if model is None or preprocessing.expected_columns_after_encoding is None:
         raise HTTPException(status_code=503, detail="Model hoặc bộ tiền xử lý chưa sẵn sàng.")

    try:
        # 1. Chuyển Pydantic model thành dictionary
        input_dict = input_data.model_dump()

        # 2. THAY ĐỔI 5: Gọi hàm thông qua mô-đun
        df_processed = preprocessing.transform_input(input_dict)
        
        # 3. Thực hiện dự đoán
        prediction = model.predict(df_processed)[0]
        probabilities = model.predict_proba(df_processed)[0] 

        # 4. Trả về kết quả
        return PredictionOutput(
            prediction=int(prediction),
            probability_0=float(probabilities[0]),
            probability_1=float(probabilities[1])
        )

    except ValueError as ve: 
        raise HTTPException(status_code=400, detail=f"Dữ liệu đầu vào không hợp lệ: {ve}")
    except Exception as e:
        print(f"Lỗi không xác định trong quá trình dự đoán: {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi máy chủ nội bộ: {e}")

# --- Endpoint gốc (Tùy chọn) ---
@app.get("/", tags=["General"])
async def read_root():
    return {"message": "Chào mừng bạn đến với API Dự đoán Ung thư Gan. Truy cập /docs để xem tài liệu."}
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib # Dùng để load scaler nếu bạn đã lưu, nếu không thì fit lại
import os

# --- Các biến toàn cục để lưu trữ đối tượng tiền xử lý ---
scaler = None
numeric_cols = ['age', 'bmi', 'liver_function_score', 'alpha_fetoprotein_level']
categorical_cols = ['alcohol_consumption', 'smoking_status', 'physical_activity_level']
# Danh sách các cột mong đợi sau khi one-hot encoding (lấy từ datadone.csv hoặc file huấn luyện)
# Quan trọng: Thứ tự phải chính xác như khi huấn luyện model
# Dựa trên pd.get_dummies(..., drop_first=True) và thứ tự cột trong data.csv
expected_columns_after_encoding = None

def load_and_prepare_processor(data_csv_path="data.csv"):
    """
    Tải dữ liệu gốc data.csv để 'fit' scaler và xác định các cột
    cho one-hot encoding. Chạy một lần khi ứng dụng FastAPI khởi động.
    """
    global scaler, expected_columns_after_encoding

    print(f"Đang tải {data_csv_path} để chuẩn bị bộ tiền xử lý...")
    try:
        df_original = pd.read_csv(data_csv_path)
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file {data_csv_path}. Cần file này để fit scaler và xác định cột.")
        raise

    # 1. Fit StandardScaler
    scaler = StandardScaler()
    scaler.fit(df_original[numeric_cols])
    print("-> StandardScaler đã được fit.")
    # (Tùy chọn) Lưu scaler nếu muốn dùng lại mà không cần data.csv
    # joblib.dump(scaler, 'scaler.pkl')

    # 2. Xác định các cột sau One-Hot Encoding
    # Tái tạo lại quá trình get_dummies như lúc huấn luyện
    df_temp = df_original.copy()
    df_temp['gender'] = df_temp['gender'].map({'Male': 1, 'Female': 0}) # Map gender trước
    df_temp = pd.get_dummies(df_temp, columns=categorical_cols, drop_first=True, dtype=int)

    # Lấy danh sách cột chuẩn (bao gồm cả cột số đã scale và cột one-hot)
    # Loại bỏ cột 'liver_cancer' nếu có trong data.csv
    cols_to_drop_for_features = ['liver_cancer']
    all_feature_cols = [col for col in df_temp.columns if col not in cols_to_drop_for_features]

    # Lưu lại đúng thứ tự cột mà model đã thấy khi huấn luyện
    expected_columns_after_encoding = all_feature_cols
    print(f"-> Đã xác định {len(expected_columns_after_encoding)} cột features mong đợi.")
    # print("Các cột mong đợi:", expected_columns_after_encoding) # Bỏ comment nếu muốn xem

def transform_input(input_data: dict) -> pd.DataFrame:
    """
    Nhận dữ liệu thô dạng dictionary, chuẩn hóa và trả về DataFrame
    sẵn sàng cho model dự đoán.
    """
    global scaler, expected_columns_after_encoding

    if scaler is None or expected_columns_after_encoding is None:
        raise Exception("Bộ tiền xử lý chưa được khởi tạo. Hãy chạy load_and_prepare_processor() trước.")

    # Chuyển dictionary thành DataFrame một hàng
    df_input = pd.DataFrame([input_data])

    # --- Áp dụng các bước tiền xử lý ---

    # 1. Map 'gender'
    try:
        df_input['gender'] = df_input['gender'].map({'Male': 1, 'Female': 0})
    except KeyError as e:
        raise ValueError(f"Giá trị cột 'gender' không hợp lệ: {e}. Chỉ chấp nhận 'Male' hoặc 'Female'.")

    # 2. Chuẩn hóa các cột số bằng Scaler đã fit
    if not all(col in df_input.columns for col in numeric_cols):
         raise ValueError(f"Thiếu một hoặc nhiều cột số cần thiết: {numeric_cols}")
    try:
        df_input[numeric_cols] = scaler.transform(df_input[numeric_cols])
    except Exception as e:
        print(f"Lỗi khi áp dụng scaler: {e}")
        raise ValueError("Dữ liệu số đầu vào có vấn đề.")


    # 3. Áp dụng One-Hot Encoding
    if not all(col in df_input.columns for col in categorical_cols):
         raise ValueError(f"Thiếu một hoặc nhiều cột phân loại cần thiết: {categorical_cols}")
    try:
        df_input_encoded = pd.get_dummies(df_input, columns=categorical_cols, drop_first=True, dtype=int)
    except Exception as e:
        print(f"Lỗi khi áp dụng one-hot encoding: {e}")
        raise ValueError("Dữ liệu phân loại đầu vào có vấn đề.")


    # 4. Đảm bảo các cột khớp với dữ liệu huấn luyện
    # Thêm các cột bị thiếu (do giá trị không xuất hiện trong input) với giá trị 0
    missing_cols = set(expected_columns_after_encoding) - set(df_input_encoded.columns)
    for c in missing_cols:
        df_input_encoded[c] = 0

    # Đảm bảo không có cột thừa và đúng thứ tự
    df_final = df_input_encoded[expected_columns_after_encoding]

    return df_final
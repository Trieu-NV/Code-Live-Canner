import pandas as pd
from sklearn.preprocessing import StandardScaler

# --- Tải dữ liệu ---
file_path = 'D:/Kỹ Sư Kì1/Thực tập Kỹ sư/DATASETS/5k/data.csv'
df = pd.read_csv(file_path)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print("Dữ liệu gốc (5 dòng đầu):")
print(df.head())
print("\n" + "="*50 + "\n")

# --- BƯỚC 1: MÃ HÓA CÁC ĐẶC TRƯNG PHÂN LOẠI ---

# **1.1. Xử lý cột 'gender' theo cách của bạn (Mapping 0/1)**
df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})
print("Cột 'gender' sau khi được map về 0 và 1:")
print(df.head())
print("\n" + "="*50 + "\n")


# **1.2. Áp dụng One-Hot Encoding cho các cột phân loại CÒN LẠI**
categorical_cols_remaining = ['alcohol_consumption', 'smoking_status', 'physical_activity_level']
df_encoded = pd.get_dummies(df, columns=categorical_cols_remaining, drop_first=True)

print("Dữ liệu sau khi mã hóa (5 dòng đầu):")
print(df_encoded.head())
print("\n" + "="*50 + "\n")


# --- BƯỚC 2: CHUẨN HÓA CÁC ĐẶC TRƯNG SỐ ---

scaler = StandardScaler()
numerical_cols = ['age', 'bmi', 'liver_function_score', 'alpha_fetoprotein_level']
df_encoded[numerical_cols] = scaler.fit_transform(df_encoded[numerical_cols])


print("Dữ liệu cuối cùng đã được chuẩn hóa (5 dòng đầu):")
print(df_encoded.head())
print("\n" + "="*50 + "\n")

print("Thông tin dataset đã chuẩn hóa:")
df_encoded.info()

# if __name__ == "__main__":
#     main()
import pandas as pd
import os
import numpy as np

# Đường dẫn file tổng
MASTER_FILE = 'data/heart_combined.csv'

# Các cột chuẩn (14 cột)
COLUMNS_STD = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
               'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

def init_master_file():
    """Khởi tạo file dữ liệu gốc"""
    raw_files = [
        'data/processed.cleveland.data', 'data/processed.hungarian.data',
        'data/processed.switzerland.data', 'data/processed.va.data'
    ]
    if not os.path.exists(MASTER_FILE):
        df_list = []
        for f in raw_files:
            if os.path.exists(f):
                try:
                    df = pd.read_csv(f, names=COLUMNS_STD, na_values='?', low_memory=False)
                    df_list.append(df)
                except: pass
        if df_list:
            full_df = pd.concat(df_list, ignore_index=True)
            full_df.to_csv(MASTER_FILE, index=False)

def get_dataset_info():
    if os.path.exists(MASTER_FILE):
        try: return len(pd.read_csv(MASTER_FILE, low_memory=False))
        except: return 0
    return 0

def clean_data(df):
    """Hàm làm sạch và chuẩn hóa dữ liệu thông minh"""
    
    # 1. Chuẩn hóa tên cột
    df.columns = [c.lower().strip() for c in df.columns]
    
    # Mapping đặc biệt cho file cardio_train (dấu chấm phẩy)
    if 'ap_hi' in df.columns:
        df.rename(columns={
            'ap_hi': 'trestbps', 
            'cardio': 'target',
            'gluc': 'fbs'
        }, inplace=True)
        
        # Xử lý Tuổi (đang là ngày -> chia 365 thành năm)
        if 'age' in df.columns and df['age'].mean() > 150: 
            df['age'] = (df['age'] / 365).astype(int)
            
        # Xử lý Giới tính (1: Nữ, 2: Nam -> đổi về 0: Nữ, 1: Nam)
        if 'gender' in df.columns:
            df.rename(columns={'gender': 'sex'}, inplace=True)
            df['sex'] = df['sex'].replace({1: 0, 2: 1})
            
        # Xử lý FBS (1: Normal -> 0, 2/3: High -> 1)
        if 'fbs' in df.columns:
             df['fbs'] = df['fbs'].apply(lambda x: 0 if x == 1 else 1)

    # Mapping chung cho các file Kaggle khác (heart.csv)
    mapping = {
        'age': 'age',
        'sex': 'sex', 'gender': 'sex',
        'chestpaintype': 'cp', 'chest_pain_type': 'cp', 'cp': 'cp',
        'restingbp': 'trestbps', 'trtbps': 'trestbps', 'trestbps': 'trestbps',
        'cholesterol': 'chol', 'chol': 'chol',
        'fastingbs': 'fbs', 'fbs': 'fbs',
        'restingecg': 'restecg', 'restecg': 'restecg',
        'maxhr': 'thalach', 'thalach': 'thalach',
        'exerciseangina': 'exang', 'exang': 'exang',
        'oldpeak': 'oldpeak', 'st_depression': 'oldpeak',
        'st_slope': 'slope', 'slope': 'slope',
        'heartdisease': 'target', 'output': 'target', 'target': 'target'
    }
    
    # Đổi tên cột theo mapping
    new_cols = {c: mapping[c] for c in df.columns if c in mapping}
    df.rename(columns=new_cols, inplace=True)
    
    # 2. Xử lý giá trị bên trong (Chữ -> Số)
    # Sex: M->1, F->0
    if 'sex' in df.columns and df['sex'].dtype == 'object':
        df['sex'] = df['sex'].map({'M': 1, 'F': 0, 'Male': 1, 'Female': 0}).fillna(0)

    # Chest Pain: ATA->2, NAP->3, ASY->4, TA->1
    if 'cp' in df.columns and df['cp'].dtype == 'object':
        df['cp'] = df['cp'].map({'TA': 1, 'ATA': 2, 'NAP': 3, 'ASY': 4}).fillna(4)

    # Resting ECG: Normal->0, ST->1, LVH->2
    if 'restecg' in df.columns and df['restecg'].dtype == 'object':
        df['restecg'] = df['restecg'].map({'Normal': 0, 'ST': 1, 'LVH': 2}).fillna(0)

    # Ex Angina: Y->1, N->0
    if 'exang' in df.columns and df['exang'].dtype == 'object':
        df['exang'] = df['exang'].map({'Y': 1, 'N': 0, 'Yes': 1, 'No': 0}).fillna(0)

    # Slope: Up->1, Flat->2, Down->3
    if 'slope' in df.columns and df['slope'].dtype == 'object':
        df['slope'] = df['slope'].map({'Up': 1, 'Flat': 2, 'Down': 3}).fillna(2)

    return df

def append_new_data(new_file_path):
    try:
        if os.path.exists(MASTER_FILE):
            old_df = pd.read_csv(MASTER_FILE, low_memory=False)
        else:
            old_df = pd.DataFrame(columns=COLUMNS_STD)

        try:
            # THỬ ĐỌC THÔNG MINH (Tự dò dấu phẩy hoặc chấm phẩy)
            # engine='python' tự động dò separator tốt hơn
            new_df = pd.read_csv(new_file_path, na_values=['?', ''], sep=None, engine='python')
            
            # Làm sạch dữ liệu
            new_df = clean_data(new_df)
            
            # Xử lý file không header (.data cũ)
            if 'age' not in new_df.columns and len(new_df.columns) == 14:
                new_df = pd.read_csv(new_file_path, names=COLUMNS_STD, na_values='?', sep=None, engine='python')

        except Exception as e:
            return False, f"Lỗi đọc file CSV: {str(e)}", 0

        # TỰ ĐỘNG ĐIỀN 0 VÀO CÁC CỘT THIẾU
        missing_cols = [c for c in COLUMNS_STD if c not in new_df.columns]
        if missing_cols:
            for c in missing_cols:
                new_df[c] = 0 # Điền 0 để không bị lỗi
        
        # Chỉ lấy đúng 14 cột chuẩn
        new_df = new_df[COLUMNS_STD]
        
        # Gộp và Lưu
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        # Loại bỏ dòng trùng lặp hoàn toàn
        combined_df.drop_duplicates(inplace=True)
        combined_df.to_csv(MASTER_FILE, index=False)
        
        return True, len(combined_df), len(new_df)

    except Exception as e:
        return False, str(e), 0
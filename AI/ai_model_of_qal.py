# AI/ai_model_of_gal.py
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from prophet import Prophet
from data_preprocessor import DataPreprocessor
import psycopg2
from datetime import datetime
import os
import sys
import io
import json
import numpy as np

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


# THÊM hàm helper để xử lý numpy types trong JSON
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                          np.int16, np.int32, np.int64, np.uint8,
                          np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

class ITJobsPredictor:
    def __init__(self, db_config):
        self.db_config = db_config
        self.model = None
        self.conn = None
        
    def connect_db(self):
        """Kết nối database"""
        self.conn = psycopg2.connect(**self.db_config)
        return self.conn
    def prepare_training_data_directly(self):
        """Tạo training data trực tiếp từ database - ĐÃ CHUẨN HÓA DỮ LIỆU"""
        try:
            print("Đang tạo training data trực tiếp từ database...")
            conn = psycopg2.connect(**self.db_config)
            
            # Query ĐƠN GIẢN để lấy số job theo ngày
            query = """
            SELECT 
                DATE(crawled_at) as ds,
                COUNT(*) as y
            FROM jobs 
            GROUP BY DATE(crawled_at)
            ORDER BY ds
            """
            
            data = pd.read_sql(query, conn)
            conn.close()
            
            print(f"✅ Đã lấy được {len(data)} ngày dữ liệu từ database")
            
            # Đảm bảo ds là datetime
            data['ds'] = pd.to_datetime(data['ds'])
            
            # 🔧 CHUẨN HÓA DỮ LIỆU - PHÁT HIỆN OUTLIERS
            print("🔍 Đang phân tích và chuẩn hóa dữ liệu...")
            original_count = len(data)
            
            # Tính toán outliers bằng IQR method
            Q1 = data['y'].quantile(0.25)
            Q3 = data['y'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            print(f"📊 Thống kê dữ liệu gốc:")
            print(f"   • Min: {data['y'].min()} jobs")
            print(f"   • Q1: {Q1:.1f} jobs") 
            print(f"   • Median: {data['y'].median():.1f} jobs")
            print(f"   • Q3: {Q3:.1f} jobs")
            print(f"   • Max: {data['y'].max()} jobs")
            print(f"   • Ngưỡng outlier: [{lower_bound:.1f}, {upper_bound:.1f}]")
            
            # Xác định outliers
            outliers = data[(data['y'] < lower_bound) | (data['y'] > upper_bound)]
            if len(outliers) > 0:
                print(f"⚠️  Phát hiện {len(outliers)} ngày có dữ liệu bất thường:")
                for _, row in outliers.iterrows():
                    print(f"   • {row['ds'].date()}: {row['y']} jobs")
                
                # THAY VÌ XÓA, CHÚNG TA SẼ THAY THẾ BẰNG GIÁ TRỊ TRUNG BÌNH
                data_clean = data.copy()
                median_value = data['y'].median()
                
                for idx in outliers.index:
                    old_value = data_clean.loc[idx, 'y']
                    data_clean.loc[idx, 'y'] = median_value
                    print(f"   • Đã thay thế {outliers.loc[idx, 'ds'].date()}: {old_value} → {median_value} jobs")
                
                data = data_clean
                print(f"✅ Đã chuẩn hóa {len(outliers)} outliers")
            else:
                print("✅ Không phát hiện outliers trong dữ liệu")
            
            # Thêm features thời gian CƠ BẢN
            data['day_of_week'] = data['ds'].dt.dayofweek
            data['month'] = data['ds'].dt.month
            data['is_weekend'] = data['day_of_week'].isin([5, 6]).astype(int)
            
            print(f"✅ Đã chuẩn bị {len(data)} dòng training data (sau chuẩn hóa)")
            print(f"📅 Phạm vi dữ liệu: {data['ds'].min().date()} đến {data['ds'].max().date()}")
            print(f"📈 Phạm vi giá trị: {data['y'].min()} - {data['y'].max()} jobs/ngày")
            
            return data
            
        except Exception as e:
            print(f"❌ Lỗi prepare_training_data_directly: {e}")
            return None
    def train_model(self, data=None):
        """
        Huấn luyện mô hình Prophet để dự báo nhu cầu tuyển dụng
        """
        print("Bắt đầu huấn luyện mô hình AI...")
        
        # LUÔN sử dụng cách trực tiếp - ĐẢM BẢO THÀNH CÔNG
        if data is None:
            self.connect_db()
            data = self.prepare_training_data_directly()
        
        # KIỂM TRA DỮ LIỆU
        if data is None:
            raise ValueError("Không thể tạo dữ liệu training")
        
        if len(data) < 7:
            raise ValueError(f"Cần ít nhất 7 ngày dữ liệu để huấn luyện (hiện có {len(data)} ngày)")
        
        print(f"✅ Dữ liệu training đã sẵn sàng: {len(data)} ngày")
        
        # Tạo và huấn luyện mô hình Prophet
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True, 
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            interval_width=0.95
        )
        
        # Thêm các regressors
        if 'day_of_week' in data.columns:
            self.model.add_regressor('day_of_week')
        if 'month' in data.columns:
            self.model.add_regressor('month')
        if 'is_weekend' in data.columns:
            self.model.add_regressor('is_weekend')
        
        print("Đang huấn luyện mô hình... (có thể mất vài phút)")
        self.model.fit(data)
        
        print("Huấn luyện hoàn tất!")
        return self.model
    
    def make_predictions(self, periods=30):
        """
        Tạo dự báo cho tương lai
        periods: số ngày muốn dự báo
        """
        if self.model is None:
            raise ValueError("Cần huấn luyện mô hình trước khi dự báo")
        
        # Tạo dataframe tương lai
        future = self.model.make_future_dataframe(
            periods=periods, 
            include_history=True
        )
        
        # Thêm features cho tương lai
        future['day_of_week'] = future['ds'].dt.dayofweek
        future['month'] = future['ds'].dt.month  
        future['is_weekend'] = future['day_of_week'].isin([5, 6]).astype(int)
        
        # Dự báo
        forecast = self.model.predict(future)
        
        return forecast
    
    def save_model(self, filename=None):
        """Lưu mô hình đã huấn luyện"""
        if self.model is None:
            raise ValueError("Không có mô hình để lưu")
            
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"it_jobs_model_{timestamp}.pkl"
        
        # Đảm bảo thư mục models tồn tại
        os.makedirs('models', exist_ok=True)
        
        model_path = f"models/{filename}"
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f" Đã lưu mô hình: {model_path}")
        return model_path
    
    def load_model(self, filename):
        """Load mô hình đã lưu"""
        with open(f"models/{filename}", 'rb') as f:
            self.model = pickle.load(f)
        print(f" Đã load mô hình: {filename}")
        return self.model
    
    def plot_predictions(self, forecast):
        """Vẽ biểu đồ dự báo"""
        if self.model is None:
            raise ValueError("Không có mô hình để vẽ biểu đồ")
        
        fig = self.model.plot(forecast)
        plt.title('Dự báo nhu cầu tuyển dụng IT')
        plt.xlabel('Thời gian')
        plt.ylabel('Số lượng công việc')
        plt.show()
        
        # Vẽ components (xu hướng, thời vụ)
        fig2 = self.model.plot_components(forecast)
        plt.show()

# HÀM CHÍNH - CHẠY Ở ĐÂY
def main():
    # Cấu hình database - THAY ĐỔI THEO CỦA BẠN
    db_config = {
        'host': 'localhost',
        'database': 'nckh_2025',
        'user': 'postgres',
        'password': 'qal03092004'
    }
    
    # Tạo predictor
    predictor = ITJobsPredictor(db_config)
    
    try:
        print("=== DEBUG: Bắt đầu training ===")
        # Huấn luyện mô hình
        model = predictor.train_model()
        print("=== DEBUG: Training hoàn thành ===")
        # Tạo dự báo 60 ngày tới
        forecast = predictor.make_predictions(periods=60)
        
        # Lưu mô hình
        model_path = predictor.save_model()
        
        # Hiển thị kết quả
        print("\n KẾT QUẢ DỰ BÁO:")
        future_predictions = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(60)
        print(future_predictions.head(10))  # Hiển thị 10 ngày đầu
        
        # Vẽ biểu đồ
        predictor.plot_predictions(forecast)
        
        print(f"\n HOÀN TẤT! Model đã được lưu tại: {model_path}")
        
    except Exception as e:
        print(f" Lỗi: {e}")
    finally:
        if predictor.conn:
            predictor.conn.close()

# Chỉ chạy khi gọi trực tiếp file này
if __name__ == "__main__":
    main()
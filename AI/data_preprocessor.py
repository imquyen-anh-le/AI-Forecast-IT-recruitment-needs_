# AI/data_preprocessor.py
import pandas as pd
import psycopg2
from datetime import datetime, timedelta
import numpy as np

class DataPreprocessor:
    def __init__(self, db_connection):
        self.conn = db_connection
    
    def load_raw_data(self):
        """Lấy dữ liệu thô từ bảng jobs"""
        query = """
        SELECT 
            job_id,
            title,
            company, 
            location,
            salary_min,
            salary_max,
            exp,
            source_url,
            crawled_at,
            unique_hash,
            id_itis
        FROM jobs 
        WHERE crawled_at IS NOT NULL
        ORDER BY crawled_at
        """
        return pd.read_sql(query, self.conn)
    
    def create_time_series(self, df):
        """Biến đổi thành chuỗi thời gian cho AI"""
        print(" Đang tạo chuỗi thời gian từ crawled_at...")
        
        # Chuyển đổi crawled_at thành datetime và extract date - FIX LỖI Ở ĐÂY
        df['crawled_date'] = pd.to_datetime(df['crawled_at']).dt.date
        df['crawled_date'] = pd.to_datetime(df['crawled_date'])  # Đảm bảo cùng kiểu datetime
        
        # Nhóm job theo ngày
        daily_count = df.groupby('crawled_date').size().reset_index()
        daily_count.columns = ['ds', 'y']  # Prophet cần tên cột là 'ds' và 'y'
        
        # Đảm bảo không có ngày nào thiếu trong khoảng thời gian
        if len(daily_count) > 0:
            start_date = daily_count['ds'].min()
            end_date = daily_count['ds'].max()
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            full_series = pd.DataFrame({'ds': date_range})
            
            # FIX LỖI MERGE: Đảm bảo cả 2 đều là datetime64[ns]
            daily_count['ds'] = pd.to_datetime(daily_count['ds'])
            full_series['ds'] = pd.to_datetime(full_series['ds'])
            
            full_series = full_series.merge(daily_count, on='ds', how='left')
            full_series['y'] = full_series['y'].fillna(0)  # Ngày không có job = 0
        else:
            full_series = pd.DataFrame(columns=['ds', 'y'])
        
        print(f"   • Tạo được {len(full_series)} ngày dữ liệu")
        print(f"   • Từ {full_series['ds'].min().date()} đến {full_series['ds'].max().date()}")
        return full_series
    
    def add_time_features(self, df):
        """Thêm các đặc trưng thời gian cho AI"""
        print(" Đang thêm đặc trưng thời gian...")
        
        # Đảm bảo ds là datetime
        df['ds'] = pd.to_datetime(df['ds'])
        
        # Thông tin về ngày
        df['day_of_week'] = df['ds'].dt.dayofweek  # 0=Thứ 2, 6=Chủ nhật
        df['day_of_month'] = df['ds'].dt.day
        df['month'] = df['ds'].dt.month
        df['year'] = df['ds'].dt.year
        df['quarter'] = df['ds'].dt.quarter
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_month_start'] = df['ds'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['ds'].dt.is_month_end.astype(int)
        
        # Thông tin về tuần
        df['week_of_year'] = df['ds'].dt.isocalendar().week
        
        return df
    
    def add_business_features(self, df, raw_df):
        """Thêm các đặc trưng từ dữ liệu job"""
        print("Đang thêm đặc trưng từ job data...")
        
        # Tạo các regressors từ raw data - FIX LỖI Ở ĐÂY
        raw_df['crawled_date'] = pd.to_datetime(raw_df['crawled_at']).dt.date
        raw_df['crawled_date'] = pd.to_datetime(raw_df['crawled_date'])  # Đảm bảo cùng kiểu
        
        # 1. Số công ty tuyển dụng mỗi ngày
        daily_companies = raw_df.groupby('crawled_date')['company'].nunique().reset_index()
        daily_companies.columns = ['ds', 'daily_companies']
        daily_companies['ds'] = pd.to_datetime(daily_companies['ds'])  # Đảm bảo cùng kiểu
        
        # 2. Top job categories mỗi ngày
        # Phân loại job title thành categories
        def categorize_job(title):
            if pd.isna(title):
                return 'Other'
            title_lower = str(title).lower()
            if 'backend' in title_lower:
                return 'Backend'
            elif 'frontend' in title_lower:
                return 'Frontend'
            elif 'fullstack' in title_lower or 'full stack' in title_lower:
                return 'Fullstack'
            elif 'data' in title_lower or 'data science' in title_lower:
                return 'Data'
            elif 'ai' in title_lower or 'machine learning' in title_lower or 'ml' in title_lower:
                return 'AI/ML'
            elif 'devops' in title_lower:
                return 'DevOps'
            elif 'mobile' in title_lower or 'android' in title_lower or 'ios' in title_lower:
                return 'Mobile'
            elif 'qa' in title_lower or 'tester' in title_lower or 'kiểm thử' in title_lower:
                return 'QA/Tester'
            elif 'system' in title_lower or 'sysadmin' in title_lower:
                return 'System'
            elif 'network' in title_lower or 'mạng' in title_lower:
                return 'Network'
            elif 'security' in title_lower or 'bảo mật' in title_lower:
                return 'Security'
            elif 'game' in title_lower:
                return 'Game'
            else:
                return 'Other'
        
        raw_df['job_category'] = raw_df['title'].apply(categorize_job)
        
        # Thêm số lượng job theo category mỗi ngày
        job_categories_daily = pd.get_dummies(raw_df[['crawled_date', 'job_category']], 
                                            columns=['job_category'])
        job_categories_daily = job_categories_daily.groupby('crawled_date').sum().reset_index()
        job_categories_daily.columns = [col.replace('job_category_', '') for col in job_categories_daily.columns]
        job_categories_daily['ds'] = pd.to_datetime(job_categories_daily['crawled_date'])  # Đảm bảo cùng kiểu
        job_categories_daily = job_categories_daily.drop('crawled_date', axis=1)
        
        # Merge tất cả features vào time series - FIX LỖI MERGE
        df['ds'] = pd.to_datetime(df['ds'])
        
        df = df.merge(daily_companies, on='ds', how='left')
        df = df.merge(job_categories_daily, on='ds', how='left')
        
        # Fill NaN với 0 cho các features mới
        feature_columns = ['daily_companies'] + [col for col in job_categories_daily.columns if col != 'ds']
        df[feature_columns] = df[feature_columns].fillna(0)
        
        print(f"   • Đã thêm {len(feature_columns)} đặc trưng mới")
        print(f"   • Categories: {[col for col in job_categories_daily.columns if col != 'ds']}")
        return df, feature_columns
    
    def prepare_training_data(self):
        """Chuẩn bị dữ liệu hoàn chỉnh cho training AI"""
        print(" Đang tải dữ liệu từ database...")
        raw_df = self.load_raw_data()
        
        print(f"   • Tải được {len(raw_df)} jobs từ database")
        
        # KIỂM TRA DỮ LIỆU TRƯỚC KHI XỬ LÝ
        if len(raw_df) == 0:
            raise ValueError(" Không có dữ liệu trong database!")
        
        if 'crawled_at' not in raw_df.columns:
            raise ValueError(" Thiếu cột 'crawled_at' - cần để tạo chuỗi thời gian")
        
        # Kiểm tra số ngày dữ liệu
        raw_df['crawled_date'] = pd.to_datetime(raw_df['crawled_at']).dt.date
        unique_dates = raw_df['crawled_date'].nunique()
        print(f"   • Số ngày có dữ liệu: {unique_dates} ngày")
        
        if unique_dates <= 1:
            print("     CẢNH BÁO: Chỉ có 1 ngày dữ liệu - AI sẽ không học được patterns!")
        
        print(" Đang tạo chuỗi thời gian...")
        time_series = self.create_time_series(raw_df)
        
        if len(time_series) == 0:
            raise ValueError(" Không thể tạo chuỗi thời gian từ dữ liệu")
        
        print(" Đang thêm đặc trưng thời gian...")
        time_series = self.add_time_features(time_series)
        
        print(" Đang thêm đặc trưng từ job data...")
        time_series, feature_columns = self.add_business_features(time_series, raw_df)
        
        print(f" Đã chuẩn bị xong dữ liệu training:")
        print(f"   • {len(time_series)} ngày dữ liệu")
        print(f"   • {len(feature_columns)} đặc trưng bổ sung")
        print(f"   • Tổng số cột: {len(time_series.columns)}")
        print(f"   • Phạm vi thời gian: {time_series['ds'].min().date()} → {time_series['ds'].max().date()}")
        
        # Hiển thị thống kê cơ bản
        print(f"\n THỐNG KÊ DỮ LIỆU TRAINING:")
        print(f"   • Tổng số job: {time_series['y'].sum():.0f}")
        print(f"   • Trung bình job/ngày: {time_series['y'].mean():.1f}")
        print(f"   • Số ngày có job: {(time_series['y'] > 0).sum()}")
        print(f"   • Số ngày không có job: {(time_series['y'] == 0).sum()}")
        
        return time_series, feature_columns

# Test class với xử lý lỗi tốt hơn
if __name__ == "__main__":
    # THAY ĐỔI THEO CẤU HÌNH CỦA BẠN
    try:
        conn = psycopg2.connect(
            host="localhost",
            database="nckh_2025",
            user="postgres", 
            password="qal03092004",
            port="5432"
        )
        
        print(" Bắt đầu xử lý dữ liệu...")
        preprocessor = DataPreprocessor(conn)
        data, features = preprocessor.prepare_training_data()
        
        print("\n 5 dòng dữ liệu đầu tiên:")
        print(data.head())
        print(f"\n Các features được tạo: {features}")
        print(f"\n Kích thước dữ liệu: {data.shape}")
        
        # Lưu dữ liệu đã xử lý ra file CSV để kiểm tra
        
    except Exception as e:
        print(f" Lỗi: {e}")
        print("\n Gợi ý khắc phục:")
        print("   • Kiểm tra kết nối database")
        print("   • Kiểm tra tên bảng và cột trong database")
        print("   • Đảm bảo có ít nhất 1 job trong bảng 'jobs'")
        print("   • Đảm bảo cột 'crawled_at' có dữ liệu")
        
    finally:
        if 'conn' in locals():
            conn.close()
            print(" Đã đóng kết nối database")
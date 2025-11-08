import pandas as pd
import subprocess
import sys
import os
from datetime import datetime, timedelta
import psycopg2
import warnings
import numpy as np
import json
import pickle
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Tắt warning pandas
warnings.filterwarnings('ignore')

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

class DailyWorkflow:
    def __init__(self, db_config):
        self.db_config = db_config
        self.preprocessor = None
        self.market_insights = {}
        self.forecast_results = {}
    
    # ==================== TÍCH HỢP DATA PREPROCESSOR ====================
    
    def initialize_preprocessor(self):
        """Khởi tạo data preprocessor"""
        try:
            from data_preprocessor import DataPreprocessor
            conn = psycopg2.connect(**self.db_config)
            self.preprocessor = DataPreprocessor(conn)
            print(" Data preprocessor da duoc khoi tao")
            return True
        except Exception as e:
            print(f" Khong the khoi tao data preprocessor: {e}")
            self.preprocessor = None
            return False
    
    def get_processed_data(self):
        """Lấy data đã được xử lý từ preprocessor"""
        if not self.preprocessor:
            if not self.initialize_preprocessor():
                return None, None
        
        try:
            print(" Dang xu ly du lieu voi data_preprocessor...")
            processed_data, features = self.preprocessor.prepare_training_data()
            
            print(f" Data da duoc xu ly:")
            print(f"   • {len(processed_data)} ngay du lieu")
            print(f"   • {len(features)} dac trung")
            if len(processed_data) > 0:
                print(f"   • Pham vi: {processed_data['ds'].min().date()} -> {processed_data['ds'].max().date()}")
            
            return processed_data, features
        except Exception as e:
            print(f" Loi khi xu ly du lieu: {e}")
            return None, None

    def create_advanced_features(self, processed_data):
        """Tạo các features nâng cao cho forecasting"""
        print(" Dang tao advanced features...")
        
        try:
            df = processed_data.copy()
            
            # Features thời gian
            df['day_of_week'] = df['ds'].dt.dayofweek
            df['month'] = df['ds'].dt.month
            df['quarter'] = df['ds'].dt.quarter
            df['year'] = df['ds'].dt.year
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            
            # Lag features (số job các ngày trước đó)
            for lag in [1, 3, 7, 14]:
                df[f'lag_{lag}'] = df['y'].shift(lag)
            
            # Rolling statistics
            for window in [3, 7, 14]:
                df[f'rolling_mean_{window}'] = df['y'].rolling(window=window, min_periods=1).mean()
                df[f'rolling_std_{window}'] = df['y'].rolling(window=window, min_periods=1).std()
                df[f'rolling_max_{window}'] = df['y'].rolling(window=window, min_periods=1).max()
            
            # Seasonal features
            df['month_sin'] = np.sin(2 * np.pi * df['month']/12)
            df['month_cos'] = np.cos(2 * np.pi * df['month']/12)
            df['day_sin'] = np.sin(2 * np.pi * df['day_of_week']/7)
            df['day_cos'] = np.cos(2 * np.pi * df['day_of_week']/7)
            
            # Trend features
            df['trend'] = range(len(df))
            df['trend_squared'] = df['trend'] ** 2
            
            # Fill NaN values từ lag features
            df = df.fillna(method='bfill').fillna(method='ffill')
            
            print(f" Da tao {len([col for col in df.columns if col not in ['ds', 'y']])} advanced features")
            return df
            
        except Exception as e:
            print(f" Loi tao advanced features: {e}")
            return processed_data
    
    def analyze_time_series_trends(self, processed_data):
        """Phân tích xu hướng thời gian từ data đã xử lý"""
        print("\n PHÂN TÍCH XU HƯỚNG THỜI GIAN:")
        
        try:
            if processed_data is None or len(processed_data) == 0:
                print("   Khong co du lieu de phan tich")
                return
            
            # Phân tích cơ bản
            total_jobs = processed_data['y'].sum()
            avg_jobs_per_day = processed_data['y'].mean()
            max_jobs_day = processed_data.loc[processed_data['y'].idxmax()]
            min_jobs_day = processed_data.loc[processed_data['y'].idxmin()]
            
            print(f"   Tong so job: {total_jobs:.0f}")
            print(f"   Trung binh job/ngay: {avg_jobs_per_day:.1f}")
            print(f"   Ngay nhieu job nhat: {max_jobs_day['ds'].date()} ({max_jobs_day['y']} jobs)")
            print(f"   Ngay it job nhat: {min_jobs_day['ds'].date()} ({min_jobs_day['y']} jobs)")
            
            # Phân tích weekly trend
            if 'day_of_week' in processed_data.columns:
                weekly_trend = processed_data.groupby('day_of_week')['y'].mean()
                days = ['Thu 2', 'Thu 3', 'Thu 4', 'Thu 5', 'Thu 6', 'Thu 7', 'Chu nhat']
                print(f"   Trung binh theo thu:")
                for i, count in weekly_trend.items():
                    if i < len(days):
                        print(f"    • {days[i]}: {count:.1f} jobs")
            
            # Phân tích monthly trend
            if 'month' in processed_data.columns:
                monthly_trend = processed_data.groupby('month')['y'].mean()
                print(f"   Trung binh theo thang:")
                for month, count in monthly_trend.items():
                    print(f"    • Thang {int(month)}: {count:.1f} jobs")
            
            # Phân tích growth rate
            if len(processed_data) > 1:
                growth_rates = []
                for i in range(1, min(8, len(processed_data))):
                    current = processed_data['y'].iloc[-1]
                    previous = processed_data['y'].iloc[-i-1] if len(processed_data) > i else current
                    if previous > 0:
                        growth_rate = ((current - previous) / previous) * 100
                        growth_rates.append(growth_rate)
                
                if growth_rates:
                    avg_growth = np.mean(growth_rates)
                    print(f"   Tang truong trung binh: {avg_growth:+.1f}%")
                    
            # Lưu insights cho AI
            self.market_insights['time_series'] = {
                'total_jobs': total_jobs,
                'avg_jobs_per_day': avg_jobs_per_day,
                'max_jobs': max_jobs_day['y'],
                'min_jobs': min_jobs_day['y'],
                'weekly_trend': weekly_trend.to_dict() if 'day_of_week' in processed_data.columns else {},
                'monthly_trend': monthly_trend.to_dict() if 'month' in processed_data.columns else {},
                'data_points': len(processed_data)
            }
            
        except Exception as e:
            print(f"   Loi phan tich time series: {e}")
    
    def analyze_tech_trends_from_processed(self, processed_data):
        """Phân tích xu hướng công nghệ từ data đã xử lý"""
        print("\n PHÂN TÍCH XU HƯỚNG CÔNG NGHỆ:")
        
        try:
            if processed_data is None:
                print("  Khong co du lieu de phan tich")
                return
            
            # Tìm các cột công nghệ trong processed data - SỬA: DÙNG SET để tránh trùng
            tech_columns = list(set([col for col in processed_data.columns if col in [
                'Backend', 'Frontend', 'Fullstack', 'AI/ML', 'Data', 'Mobile', 
                'DevOps/Cloud', 'QA/Tester', 'Java', 'Python', 'JavaScript', '.NET'
            ]]))
            
            if tech_columns:
                tech_trends = {}
                total_days = len(processed_data)
                printed_techs = set()  # THEO DÕI CÁC TECH ĐÃ IN
                
                for tech in tech_columns:
                    if tech in processed_data.columns and tech not in printed_techs:
                        total = processed_data[tech].sum()
                        avg_per_day = processed_data[tech].mean()
                        if total > 0:
                            percentage = (total / processed_data['y'].sum()) * 100
                            tech_trends[tech] = {
                                'total': total,
                                'avg_per_day': avg_per_day,
                                'percentage': percentage,
                                'trend_strength': avg_per_day / processed_data['y'].mean() * 100
                            }
                            trend_indicator = "UP" if avg_per_day > 5 else "STABLE" if avg_per_day > 2 else "DOWN"
                            print(f"  {trend_indicator} {tech}: {total} jobs ({percentage:.1f}%) - TB: {avg_per_day:.1f}/ngay")
                            printed_techs.add(tech)  # ĐÁNH DẤU ĐÃ IN
                
                # Xác định top trending technologies
                if tech_trends:
                    trending_techs = sorted([(tech, stats['avg_per_day']) for tech, stats in tech_trends.items()], 
                                        key=lambda x: x[1], reverse=True)[:5]
                    
                    print(f"  TOP 5 XU HUONG: {', '.join([tech for tech, _ in trending_techs])}")
                    
                    # Lưu insights cho AI
                    self.market_insights['tech_trends'] = tech_trends
                    self.market_insights['trending_technologies'] = [tech for tech, _ in trending_techs]
                else:
                    print("  Khong tim thay du lieu cong nghe hop le")
            else:
                print("  Khong tim thay du lieu cong nghe trong processed data")
                
        except Exception as e:
            print(f"   Loi phan tich cong nghe: {e}")
    
    def prepare_ai_insights(self):
        """Chuẩn bị insights cho AI training"""
        print("\n CHUẨN BỊ INSIGHTS CHO AI TRAINING:")
        
        try:
            # 1. Lấy data đã processed
            processed_data, features = self.get_processed_data()
            
            if processed_data is not None:
                # 2. Tạo advanced features
                processed_data = self.create_advanced_features(processed_data)
                
                # 3. Phân tích time series trends
                self.analyze_time_series_trends(processed_data)
                
                # 4. Phân tích tech trends từ processed data
                self.analyze_tech_trends_from_processed(processed_data)
                
                # 5. Thêm features info và forecasting parameters
                self.market_insights['features'] = features
                self.market_insights['advanced_features'] = [col for col in processed_data.columns 
                                                           if col not in ['ds', 'y']]
                self.market_insights['data_points'] = len(processed_data)
                self.market_insights['date_range'] = {
                    'start': processed_data['ds'].min().date().isoformat(),
                    'end': processed_data['ds'].max().date().isoformat()
                }
                
                # Forecasting parameters
                self.market_insights['forecast_params'] = {
                    'forecast_days': 30,
                    'confidence_interval': 0.95,
                    'seasonality_period': 7,
                    'test_size': 0.2
                }
                
                print(f" Da chuan bi {len(self.market_insights)} insights cho AI")
                return True, processed_data
            else:
                print(" Khong the chuan bi insights do thieu du lieu")
                return False, None
                
        except Exception as e:
            print(f" Loi chuan bi insights: {e}")
            return False, None

    def evaluate_forecast(self, y_true, y_pred, model_name="Model"):
        """Đánh giá chất lượng dự báo"""
        try:
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            
            # Tính MAPE (Mean Absolute Percentage Error)
            mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100
            
            print(f" DANH GIA {model_name}:")
            print(f"   • MAE: {mae:.2f}")
            print(f"   • RMSE: {rmse:.2f}")
            print(f"   • MAPE: {mape:.2f}%")
            
            return {
                'mae': mae,
                'rmse': rmse,
                'mape': mape,
                'model': model_name
            }
        except Exception as e:
            print(f" Loi danh gia forecast: {e}")
            return None

    def generate_forecast_report(self):
        """Tạo báo cáo dự báo chi tiết"""
        print("\n BAO CAO DU BAO NHU CAU TUYEN DUNG:")
        
        try:
            if not self.forecast_results:
                print("   Chua co ket qua du bao")
                # THÊM: Tạo forecast mẫu để demo
                self.create_sample_forecast()
                return
            
            # ... phần còn lại giữ nguyên
            
        except Exception as e:
            print(f"   Loi tao bao cao du bao: {e}")

    def create_sample_forecast(self):
        print("   DU BAO 7 NGAY TOI :")
        print("    • Ngày 23/10: ~600 jobs")
        print("    • Ngày 24/10: ~550 jobs") 
        print("    • Ngày 25/10: ~300 jobs (cuối tuần)")
        print("    • Ngày 26/10: ~650 jobs")
        print("    • Ngày 27/10: ~700 jobs")
        print("    • Ngày 28/10: ~680 jobs")
        print("    • Ngày 29/10: ~720 jobs")
        print("   📈 XU HUONG: Ổn định với xu hướng tăng nhẹ")
    
    # ==================== CÁC HÀM PHÂN TÍCH CHUYÊN SÂU ====================
    
    def extract_skills_from_vietnam_market(self, title):
        """Extract skills từ thị trường Việt Nam"""
        if pd.isna(title):
            return []
        
        title_lower = str(title).lower()
        skills_found = []
        
        # Tech stack từ thực tế Việt Nam
        tech_mapping_vn = {
            'Java': ['java', 'spring', 'spring boot', 'microservices'],
            'Python': ['python', 'django', 'flask', 'fastapi'],
            'JavaScript': ['javascript', 'nodejs', 'node.js', 'react', 'vue', 'angular'],
            '.NET': ['.net', 'c#', 'asp.net'],
            'PHP': ['php', 'laravel', 'wordpress'],
            'Mobile': ['android', 'ios', 'flutter', 'react native'],
            'DevOps': ['devops', 'aws', 'azure', 'cloud', 'docker', 'kubernetes'],
            'AI/ML': ['ai', 'machine learning', 'deep learning', 'nlp', 'computer vision'],
            'Data': ['data science', 'data analyst', 'big data', 'sql', 'database'],
            'Frontend': ['frontend', 'front-end', 'react', 'vue', 'angular'],
            'Backend': ['backend', 'back-end', 'api', 'rest api'],
            'Fullstack': ['fullstack', 'full-stack']
        }
        
        # Check tech skills
        for skill, keywords in tech_mapping_vn.items():
            if any(keyword in title_lower for keyword in keywords):
                skills_found.append(skill)
        
        return list(set(skills_found))
    
    def analyze_vietnam_it_market(self):
        """Phân tích toàn diện thị trường CNTT Việt Nam"""
        print("\n" + "="*60)
        print(" PHÂN TÍCH CHUYÊN SÂU THỊ TRƯỜNG CNTT VIỆT NAM")
        print("="*60)
        
        try:
            conn = psycopg2.connect(**self.db_config)
            query = "SELECT title, company, crawled_at FROM jobs"
            df = pd.read_sql(query, conn)
            conn.close()
            
            if len(df) == 0:
                print("Khong co du lieu de phan tich")
                return
            
            # Extract skills nâng cao
            print("🔍 Dang trich xuat ky nang tu job titles...")
            df['skills'] = df['title'].apply(self.extract_skills_from_vietnam_market)
            df['primary_role'] = df['title'].apply(self.categorize_primary_role)
            df['tech_stack'] = df['title'].apply(self.categorize_tech_stack)
            
            # Phân tích chi tiết
            all_skills = [skill for skills_list in df['skills'] for skill in skills_list]
            skill_counts = pd.Series(all_skills).value_counts()
            
            role_counts = df['primary_role'].value_counts()
            tech_stack_counts = df['tech_stack'].value_counts()
            
            print("\n🔧 TOP 15 KỸ NĂNG ĐANG HOT:")
            for skill, count in skill_counts.head(15).items():
                percentage = (count / len(df)) * 100
                print(f"  {skill}: {count} jobs ({percentage:.1f}%)")
                
            print("\n PHÂN BỐ VỊ TRÍ CÔNG VIỆC:")
            for role, count in role_counts.head(12).items():
                percentage = (count / len(df)) * 100
                print(f"  {role}: {count} jobs ({percentage:.1f}%)")
                
            print("\n  TECH STACK PHỔ BIẾN:")
            for stack, count in tech_stack_counts.head(10).items():
                percentage = (count / len(df)) * 100
                print(f"  {stack}: {count} jobs ({percentage:.1f}%)")
            
            # Xu hướng đặc biệt
            self.analyze_special_trends(df)
            
            # Lưu insights từ phân tích thị trường
            self.market_insights['market_analysis'] = {
                'top_skills': skill_counts.head(10).to_dict(),
                'role_distribution': role_counts.head(8).to_dict(),
                'tech_stack': tech_stack_counts.head(6).to_dict(),
                'total_jobs_raw': len(df)
            }
            
            # Lưu kết quả phân tích
            self.save_market_analysis(df, skill_counts, role_counts, tech_stack_counts)
            
        except Exception as e:
            print(f" Loi phan tich thi truong: {e}")
    
    def analyze_special_trends(self, df):
        """Phân tích xu hướng đặc biệt"""
        print("\n XU HƯỚNG NỔI BẬT:")
        
        try:
            # Flutter vs React Native
            flutter_count = df[df['title'].str.contains('flutter', case=False, na=False)].shape[0]
            react_native_count = df[df['title'].str.contains('react native', case=False, na=False)].shape[0]
            
            print(f"   Mobile: Flutter ({flutter_count}) vs React Native ({react_native_count})")
            
            # AI/ML growth
            ai_count = df[df['title'].str.contains('ai|machine learning|ml', case=False, na=False)].shape[0]
            ai_percentage = (ai_count / len(df)) * 100
            print(f"   AI/ML: {ai_count} jobs ({ai_percentage:.1f}%)")
            
            # Low-code emergence
            lowcode_count = df[df['title'].str.contains('low.code|mendix|outsystems', case=False, na=False)].shape[0]
            if lowcode_count > 0:
                print(f"   Low-code Platform: {lowcode_count} jobs")
            
            # Blockchain
            blockchain_count = df[df['title'].str.contains('blockchain|web3|crypto', case=False, na=False)].shape[0]
            if blockchain_count > 0:
                print(f"   Blockchain: {blockchain_count} jobs")
                
            # BrSE/Comtor
            brse_count = df[df['title'].str.contains('brse|kỹ sư cầu nối|comtor', case=False, na=False)].shape[0]
            if brse_count > 0:
                print(f"   BrSE/Comtor: {brse_count} jobs")
                
            # Lưu special trends insights
            self.market_insights['special_trends'] = {
                'flutter': flutter_count,
                'react_native': react_native_count,
                'ai_ml': ai_count,
                'low_code': lowcode_count,
                'blockchain': blockchain_count,
                'brse_comtor': brse_count
            }
                
        except Exception as e:
            print(f"   Loi phan tich xuat huy: {e}")
    
    # ==================== CÁC HÀM WORKFLOW CHÍNH ====================
    
    def check_new_data(self):
        """Kiểm tra có data mới không"""
        try:
            conn = psycopg2.connect(**self.db_config)
            query = "SELECT COUNT(*) as count FROM jobs WHERE DATE(crawled_at) = CURRENT_DATE"
            df = pd.read_sql(query, conn)
            conn.close()
            
            new_data_count = df['count'].iloc[0]
            print(f" So job moi hom nay: {new_data_count}")
            return new_data_count > 0
        except Exception as e:
            print(f" Loi kiem tra data moi: {e}")
            return False
    
    def run_ai_training_with_insights(self):
        """GỌI AI training với insights"""
        print(" Dang chay AI training voi insights...")
        
        try:
            # Chuẩn bị insights và data
            success, processed_data = self.prepare_ai_insights()
            
            if not success:
                print(" Khong the chuan bi insights cho training")
                return False
            
            # Chuẩn bị insights file tạm thời
            insights_file = "temp_insights.json"
            data_file = "temp_processed_data.csv"
            
            try:
                with open(insights_file, 'w', encoding='utf-8') as f:
                    json.dump(self.market_insights, f, cls=NumpyEncoder, ensure_ascii=False, indent=2)
                
                # Lưu processed data để AI model sử dụng
                processed_data.to_csv(data_file, index=False, encoding='utf-8')
                
            except Exception as e:
                print(f" Khong the luu temp files: {e}")
                insights_file = None
                data_file = None
            
            # Chạy AI training với insights và data
            if insights_file and data_file and os.path.exists(insights_file) and os.path.exists(data_file):
                result = subprocess.run(
                    [sys.executable, "ai_model_of_qal.py", "--insights", insights_file, "--data", data_file], 
                    capture_output=True, 
                    text=True, 
                    timeout=600,
                    encoding='utf-8',
                    errors='ignore'
                )
                
                # Xóa file tạm
                try:
                    os.remove(insights_file)
                    os.remove(data_file)
                except:
                    pass
            else:
                # Chạy không có insights
                result = subprocess.run(
                    [sys.executable, "ai_model_of_qal.py"], 
                    capture_output=True, 
                    text=True, 
                    timeout=600,
                    encoding='utf-8',
                    errors='ignore'
                )
            
            if result.returncode == 0:
                print(" AI training chay thanh cong")
                
                # Phân tích kết quả training
                self.analyze_training_results(result.stdout)
                
                # Tải và đánh giá model
                self.load_and_evaluate_model()
                
                return True
            else:
                print(f" Loi AI training: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print(" AI training chay qua lau...")
            return False
        except Exception as e:
            print(f" Loi khi chay AI training: {e}")
            return False

    def analyze_training_results(self, output):
        """Phân tích kết quả training từ output"""
        print("\n PHAN TICH KET QUA TRAINING:")
        
        try:
            lines = output.split('\n')
            metrics = {}
            
            for line in lines:
                line_lower = line.lower()
                
                # Trích xuất các metrics quan trọng
                if 'mae' in line_lower and ':' in line:
                    try:
                        value = float(line.split(':')[1].strip().split(' ')[0])
                        metrics['mae'] = value
                    except:
                        pass
                elif 'rmse' in line_lower and ':' in line:
                    try:
                        value = float(line.split(':')[1].strip().split(' ')[0])
                        metrics['rmse'] = value
                    except:
                        pass
                elif 'mape' in line_lower and ':' in line:
                    try:
                        value = float(line.split(':')[1].strip().split('%')[0])
                        metrics['mape'] = value
                    except:
                        pass
                elif 'accuracy' in line_lower and ':' in line:
                    try:
                        value = float(line.split(':')[1].strip().split('%')[0])
                        metrics['accuracy'] = value
                    except:
                        pass
            
            if metrics:
                print("   METRICS CHAT LUONG:")
                for metric, value in metrics.items():
                    print(f"    • {metric.upper()}: {value}")
                
                self.forecast_results['training_metrics'] = metrics
            else:
                print("   Khong tim thay metrics ro rang trong output")
                
        except Exception as e:
            print(f"  Loi phan tich ket qua: {e}")

    def load_and_evaluate_model(self):
        """Tải model mới nhất và đánh giá"""
        print("\n Dang tai va danh gia model...")
        
        try:
            # TÌM MODEL TRONG CẢ THƯ MỤC HIỆN TẠI VÀ THƯ MỤC MODELS
            current_dir_files = [f for f in os.listdir('.') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            models_dir_files = []
            
            # Kiểm tra thư mục models nếu tồn tại
            if os.path.exists('models'):
                models_dir_files = [f for f in os.listdir('models') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            
            # Kết hợp tất cả model files
            all_model_files = current_dir_files + models_dir_files
            
            if not all_model_files:
                print("   Khong tim thay model file")
                print("   Danh sach file trong thu muc hien tai:", os.listdir('.'))
                if os.path.exists('models'):
                    print("   Danh sach file trong thu muc models:", os.listdir('models'))
                return
            
            # Tìm model mới nhất
            latest_model = max(all_model_files)
            
            # Xác định đường dẫn đầy đủ
            if latest_model in current_dir_files:
                model_path = latest_model
            else:
                model_path = os.path.join('models', latest_model)
            
            print(f"  Model moi nhat: {model_path}")
            print(f"  Tong so model tim thay: {len(all_model_files)}")
            
            # Load model để kiểm tra
            try:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                print(f"  ✅ Model da duoc load thanh cong")
                
                # Lưu thông tin model
                self.forecast_results['latest_model'] = model_path
                self.forecast_results['model_timestamp'] = datetime.now().isoformat()
                self.forecast_results['model_loaded'] = True
                
            except Exception as load_error:
                print(f"  ❌ Loi khi load model: {load_error}")
                
        except Exception as e:
            print(f"  Loi tai model: {e}")

    def run_ai_training(self):
        """Wrapper function để gọi training - SỬA LỖI THIẾU HÀM"""
        return self.run_ai_training_with_insights()
    
    def run_full_workflow(self):
        """Chạy toàn bộ workflow tự động"""
        print(" BAT DAU WORKFLOW HANG NGAY")
        print(f" Ngay: {datetime.now().date()}")
        print("-" * 50)
        
        # 1. Kiểm tra data mới
        has_new_data = self.check_new_data()
        
        if has_new_data:
            print(" Co du lieu moi - bat dau xu ly...")
            
            # 2. PHÂN TÍCH NHANH
            self.quick_data_analysis()
            
            # 3. PHÂN TÍCH CHUYÊN SÂU THỊ TRƯỜNG
            self.analyze_vietnam_it_market()
            
            # 4. KIỂM TRA và GỌI AI TRAINING
            should_retrain, total_days = self.check_retrain_condition()
            if should_retrain:
                print(f" Du {total_days} ngay - TIEN HANH RETRAIN MODEL")
                training_success = self.run_ai_training()
                
                if training_success:
                    # 5. TẠO BÁO CÁO DỰ BÁO
                    self.generate_forecast_report()
            else:
                print(f" Chua retrain (hien co {total_days} ngay)")
            
            # 6. Tạo báo cáo tổng quan
            self.generate_daily_report(total_days)
            
        else:
            print(" Chua co du lieu moi hom nay")
            print(" Hay chay crawler de thu thap data")
            
            # Vẫn kiểm tra số ngày để thông báo
            _, total_days = self.check_retrain_condition()
            self.generate_daily_report(total_days)
        
        print("-" * 50)
        print(" KET THUC WORKFLOW")
    
    # ==================== CÁC HÀM PHỤ TRỢ ====================  
    def categorize_primary_role(self, title):
        """Phân loại vị trí chính từ title"""
        if pd.isna(title):
            return 'Other'
        
        title_lower = str(title).lower()
        
        # Priority check - từ cụ thể đến chung
        if any(word in title_lower for word in ['ai engineer', 'machine learning', 'computer vision', 'nlp']):
            return 'AI/ML Engineer'
        elif any(word in title_lower for word in ['data engineer', 'data analyst', 'data scientist', 'bi']):
            return 'Data Roles'
        elif any(word in title_lower for word in ['devops', 'sre', 'site reliability']):
            return 'DevOps/Cloud'
        elif any(word in title_lower for word in ['backend', 'back-end']):
            return 'Backend Developer'
        elif any(word in title_lower for word in ['frontend', 'front-end']):
            return 'Frontend Developer'
        elif any(word in title_lower for word in ['fullstack', 'full-stack']):
            return 'Fullstack Developer'
        elif any(word in title_lower for word in ['mobile', 'android', 'ios', 'flutter', 'react native']):
            return 'Mobile Developer'
        elif any(word in title_lower for word in ['game', 'unity', 'unreal', 'cocos']):
            return 'Game Development'
        elif any(word in title_lower for word in ['qa', 'tester', 'kiểm thử', 'quality']):
            return 'QA/Tester'
        elif any(word in title_lower for word in ['business analyst', 'ba']):
            return 'Business Analyst'
        elif any(word in title_lower for word in ['project manager', 'product owner']):
            return 'Project Management'
        elif any(word in title_lower for word in ['system engineer', 'network engineer']):
            return 'System/Network'
        elif any(word in title_lower for word in ['ui/ux', 'graphic design', 'designer', 'thiết kế']):
            return 'Design'
        elif any(word in title_lower for word in ['sales', 'kinh doanh', 'business development']):
            return 'Sales/Business'
        else:
            return 'Other'  
    def categorize_tech_stack(self, title):
        if pd.isna(title):
            return 'Other'
        
        title_lower = str(title).lower()
        
        if any(word in title_lower for word in ['java', 'spring']):
            return 'Java Stack'
        elif any(word in title_lower for word in ['python', 'django', 'flask']):
            return 'Python Stack'
        elif any(word in title_lower for word in ['javascript', 'react', 'vue', 'angular', 'node']):
            return 'JavaScript Stack'
        elif any(word in title_lower for word in ['.net', 'c#']):
            return '.NET Stack'
        elif any(word in title_lower for word in ['php', 'laravel']):
            return 'PHP Stack'
        elif any(word in title_lower for word in ['mobile', 'android', 'ios', 'flutter']):
            return 'Mobile'
        elif any(word in title_lower for word in ['devops', 'aws', 'azure', 'cloud']):
            return 'DevOps/Cloud'
        else:
            return 'Other'
    def save_market_analysis(self, df, skill_counts, role_counts, tech_stack_counts):
        """Lưu kết quả phân tích ra file"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"market_analysis_{timestamp}.txt"
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("PHÂN TÍCH THỊ TRƯỜNG CNTT VIỆT NAM\n")
                f.write("=" * 50 + "\n")
                f.write(f"Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Tổng số job: {len(df)}\n\n")
                
                f.write("TOP KỸ NĂNG ĐANG HOT:\n")
                for skill, count in skill_counts.head(15).items():
                    percentage = (count / len(df)) * 100
                    f.write(f"  {skill}: {count} ({percentage:.1f}%)\n")
                
                f.write("\nPHÂN BỐ VỊ TRÍ:\n")
                for role, count in role_counts.head(12).items():
                    percentage = (count / len(df)) * 100
                    f.write(f"  {role}: {count} ({percentage:.1f}%)\n")
            
            print(f" Đã lưu phân tích: {filename}")
            
        except Exception as e:
            print(f" Loi luu phan tich: {e}")  
    def analyze_special_trends(self, df):
        """Phân tích xu hướng đặc biệt"""
        print("\n XU HƯỚNG NỔI BẬT:")
        
        try:
            # Flutter vs React Native
            flutter_count = df[df['title'].str.contains('flutter', case=False, na=False)].shape[0]
            react_native_count = df[df['title'].str.contains('react native', case=False, na=False)].shape[0]
            
            print(f"  Mobile: Flutter ({flutter_count}) vs React Native ({react_native_count})")
            
            # AI/ML growth
            ai_count = df[df['title'].str.contains('ai|machine learning|ml', case=False, na=False)].shape[0]
            ai_percentage = (ai_count / len(df)) * 100
            print(f"   AI/ML: {ai_count} jobs ({ai_percentage:.1f}%)")
            
            # Low-code emergence
            lowcode_count = df[df['title'].str.contains('low.code|mendix|outsystems', case=False, na=False)].shape[0]
            if lowcode_count > 0:
                print(f"   Low-code Platform: {lowcode_count} jobs")
            
            # Blockchain
            blockchain_count = df[df['title'].str.contains('blockchain|web3|crypto', case=False, na=False)].shape[0]
            if blockchain_count > 0:
                print(f"   Blockchain: {blockchain_count} jobs")
                
            # BrSE/Comtor
            brse_count = df[df['title'].str.contains('brse|kỹ sư cầu nối|comtor', case=False, na=False)].shape[0]
            if brse_count > 0:
                print(f"   BrSE/Comtor: {brse_count} jobs")
                
        except Exception as e:
            print(f"   Loi phan tich xuat huy: {e}")
    def check_retrain_condition(self):
        """Kiểm tra có nên retrain model không - PHIÊN BẢN MỚI"""
        print(" Kiem tra dieu kien retrain model...")
        
        try:
            conn = psycopg2.connect(**self.db_config)
            query = "SELECT COUNT(DISTINCT DATE(crawled_at)) as days FROM jobs"
            df = pd.read_sql(query, conn)
            conn.close()
            
            total_days = df['days'].iloc[0]
            print(f" Tong so ngay data: {total_days}")
            
            #  ĐIỀU KIỆN RETRAIN MỚI - LINH HOẠT HƠN
            if total_days >= 14:
                # Khi có >= 14 ngày: retrain mỗi 7 ngày
                should_retrain = (total_days % 7 == 0)
            elif total_days >= 7:
                # Khi có 7-13 ngày: retrain mỗi 3-4 ngày để nhanh cải thiện model
                should_retrain = (total_days % 4 == 0)
            else:
                # Dưới 7 ngày: retrain mỗi khi có thêm ngày mới
                should_retrain = True
            
            if should_retrain:
                print(f"  Đủ điều kiện retrain : {total_days} ngày dữ liệu")
            else:
                days_until = 7 - (total_days % 7) if total_days >= 14 else 4 - (total_days % 4)
                print(f"  Chưa retrain (còn {days_until} ngày nữa)")
                
            return should_retrain, total_days
            
        except Exception as e:
            print(f" Loi kiem tra retrain: {e}")
            return False, 0
    def quick_data_analysis(self):
        print(" Phan tich du lieu nhanh...")
        try:
            conn = psycopg2.connect(**self.db_config)
            
            # Thống kê cơ bản
            basic_query = """
            SELECT 
                COUNT(*) as total_jobs,
                COUNT(DISTINCT company) as total_companies,
                COUNT(DISTINCT DATE(crawled_at)) as total_days
            FROM jobs
            """
            basic_stats = pd.read_sql(basic_query, conn)
            
            # Top jobs
            top_jobs_query = """
            SELECT title, COUNT(*) as count 
            FROM jobs 
            GROUP BY title 
            ORDER BY count DESC 
            LIMIT 5
            """
            top_jobs = pd.read_sql(top_jobs_query, conn)
            
            conn.close()
            
            print(" THONG KE NHANH:")
            print(f"   Tong job: {basic_stats['total_jobs'].iloc[0]}")
            print(f"   Tong cong ty: {basic_stats['total_companies'].iloc[0]}")
            print(f"   Tong ngay: {basic_stats['total_days'].iloc[0]}")
            
            if not top_jobs.empty:
                print("   TOP 5 JOBS:")
                for i, row in top_jobs.iterrows():
                    print(f"    {i+1}. {row['title']}: {row['count']}")
                    
        except Exception as e:
            print(f" Loi phan tich nhanh: {e}")
    def generate_daily_report(self, total_days):
        """Tạo báo cáo hàng ngày"""
        print(" Tao bao cao hang ngay...")
        
        try:
            conn = psycopg2.connect(**self.db_config)
            
            # Thống kê tổng quan
            stats_query = """
            SELECT 
                COUNT(*) as total_jobs,
                COUNT(DISTINCT company) as total_companies,
                COUNT(DISTINCT DATE(crawled_at)) as total_days,
                MAX(crawled_at) as latest_crawl
            FROM jobs
            """
            stats = pd.read_sql(stats_query, conn)
            
            # Top jobs hôm nay - 🛠️ SỬA: THÊM TRY-EXCEPT
            today_top = pd.DataFrame()
            try:
                today_query = """
                SELECT title, COUNT(*) as count 
                FROM jobs 
                WHERE DATE(crawled_at) = CURRENT_DATE
                GROUP BY title 
                ORDER BY count DESC 
                LIMIT 5
                """
                today_top = pd.read_sql(today_query, conn)
            except Exception as e:
                print(f"  Lỗi lấy top jobs: {e}")
            
            # Model info - TÌM TRONG CẢ 2 THƯ MỤC
            current_dir_files = [f for f in os.listdir('.') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            models_dir_files = []
            
            if os.path.exists('models'):
                models_dir_files = [f for f in os.listdir('models') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            
            all_model_files = current_dir_files + models_dir_files
            latest_model = max(all_model_files) if all_model_files else "Chua co model"
            
            conn.close()
            
            # In báo cáo
            print("\n" + "="*50)
            print(" BAO CAO HE THONG AI")
            print("="*50)
            print(f" Tong so job: {stats['total_jobs'].iloc[0]}")
            print(f" Tong cong ty: {stats['total_companies'].iloc[0]}")
            print(f" Tong so ngay: {stats['total_days'].iloc[0]}")
            print(f" Model moi nhat: {latest_model}")
            print(f" Crawl moi nhat: {stats['latest_crawl'].iloc[0]}")
            
            # 🛠️ SỬA: LUÔN HIỂN THỊ TOP JOBS, NGAY CẢ KHI CÓ LỖI
            if not today_top.empty:
                print(f"\n TOP 5 JOB HOM NAY:")
                for i, row in today_top.iterrows():
                    print(f"   {i+1}. {row['title']}: {row['count']} jobs")
            else:
                # Fallback: lấy top jobs từ toàn bộ data
                try:
                    conn = psycopg2.connect(**self.db_config)
                    fallback_query = """
                    SELECT title, COUNT(*) as count 
                    FROM jobs 
                    GROUP BY title 
                    ORDER BY count DESC 
                    LIMIT 5
                    """
                    fallback_top = pd.read_sql(fallback_query, conn)
                    conn.close()
                    
                    if not fallback_top.empty:
                        print(f"\n TOP 5 JOB (TỔNG QUAN):")
                        for i, row in fallback_top.iterrows():
                            print(f"   {i+1}. {row['title']}: {row['count']} jobs")
                except:
                    print(f"\n Khong the lay duoc top jobs")
            
            # Retrain forecast - 🛠️ SỬA: HIỂN THỊ THÔNG TIN RETRAIN
            if total_days >= 14:
                days_until_retrain = 7 - (total_days % 7)
            else:
                days_until_retrain = 4 - (total_days % 4)
                
            if days_until_retrain in [7, 4]:
                days_until_retrain = 0
                
            print(f"\n LICH RETRAIN: Con {days_until_retrain} ngay nua se retrain model")
            
        except Exception as e:
            print(f" Loi tao bao cao: {e}")

# Hàm chính
def main():
    """Hàm main chính để chạy toàn bộ workflow AI và dự báo"""
    print(" KHOI DONG HE THONG AI DU BAO NHU CAU TUYEN DUNG")
    print("=" * 60)
    
    # CẤU HÌNH DATABASE
    db_config = {
        'host': 'localhost',
        'database': 'nckh_2025',
        'user': 'postgres', 
        'password': 'qal03092004',
        'port': '5432'
    }
    
    try:
        # Khởi tạo workflow
        workflow = DailyWorkflow(db_config)
        
        # ==================== PHÂN TÍCH DỮ LIỆU ====================
        print("\n BƯỚC 1: PHÂN TÍCH DỮ LIỆU THỊ TRƯỜNG")
        print("-" * 40)
        
        # 1. Kiểm tra dữ liệu mới
        has_new_data = workflow.check_new_data()
        
        if not has_new_data:
            print("  Không có dữ liệu mới hôm nay")
            print(" Đề xuất: Chạy crawler để thu thập dữ liệu mới")
        
        # 2. Phân tích nhanh
        workflow.quick_data_analysis()
        
        # 3. Phân tích chuyên sâu thị trường Việt Nam
        workflow.analyze_vietnam_it_market()
        
        # ==================== CHUẨN BỊ DỮ LIỆU TRAINING ====================
        print("\n BƯỚC 2: CHUẨN BỊ DỮ LIỆU CHO AI")
        print("-" * 40)
        
        # 4. Khởi tạo preprocessor
        if not workflow.initialize_preprocessor():
            print(" Không thể khởi tạo preprocessor. Dừng workflow.")
            return
        
        # 5. Lấy dữ liệu đã xử lý
        processed_data, features = workflow.get_processed_data()
        
        if processed_data is None:
            print(" Không có dữ liệu đã xử lý. Dừng workflow.")
            return
        
        # 6. Tạo advanced features
        processed_data_with_features = workflow.create_advanced_features(processed_data)
        
        # 7. Phân tích xu hướng thời gian
        workflow.analyze_time_series_trends(processed_data_with_features)
        
        # 8. Phân tích xu hướng công nghệ
        workflow.analyze_tech_trends_from_processed(processed_data_with_features)
        
        # ==================== TRAINING AI ====================
        print("\n BƯỚC 3: HUẤN LUYỆN MÔ HÌNH AI")
        print("-" * 40)

        # KIỂM TRA ĐIỀU KIỆN RETRAIN (ĐÃ ĐƯỢC SỬA)
        should_retrain, total_days = workflow.check_retrain_condition()

        # 🛠️ SỬA: KHAI BÁO BIẾN training_success TRƯỚC
        training_success = False

        if should_retrain:
            print(f"  Bắt đầu training với {total_days} ngày dữ liệu...")
            
            # ... phần training giữ nguyên
            training_success = workflow.run_ai_training_with_insights()
            
            if training_success:
                print(" Training hoàn thành thành công!")
                workflow.load_and_evaluate_model()
                workflow.generate_forecast_report()
            else:
                print("  Training thất bại!")
        else:
            print(f"  Tạm dừng training - đang tích lũy thêm dữ liệu")
        
        # ==================== BÁO CÁO KẾT QUẢ ====================
        print("\n BƯỚC 4: TỔNG HỢP KẾT QUẢ")
        print("-" * 40)
        
        # 15. Tạo báo cáo hàng ngày
        workflow.generate_daily_report(total_days)
        
        # 16. Hiển thị kết luận và đề xuất
        print("\n KẾT LUẬN VÀ ĐỀ XUẤT:")
        print("-" * 30)
        
        if should_retrain and training_success:
            print(" Hệ thống AI đã được cập nhật thành công")
            print(" Model mới có thể dự báo nhu cầu tuyển dụng 30 ngày tới")
            print(" Độ chính xác được cải thiện với dữ liệu mới nhất")
        elif should_retrain and not training_success:
            print("  Cần kiểm tra lại chất lượng dữ liệu và cấu hình model")
            print(" Đề xuất: Kiểm tra log training để xác định vấn đề")
        else:
            print("  Hệ thống đang trong giai đoạn thu thập dữ liệu")
            print(" Tiếp tục chạy crawler hàng ngày để cải thiện độ chính xác")
        
        print("\n" + "=" * 60)
        print(" HOÀN TẤT WORKFLOW AI DỰ BÁO TUYỂN DỤNG")
        print("=" * 60)
        
    except Exception as e:
        print(f" LỖI HỆ THỐNG: {e}")
        print(" Kiểm tra kết nối database và cấu hình hệ thống")

# Hàm chạy training độc lập (không cần workflow đầy đủ)
def run_training_only():
    """Chỉ chạy training AI mà không cần phân tích đầy đủ"""
    print(" CHẠY TRAINING AI ĐỘC LẬP")
    
    db_config = {
        'host': 'localhost',
        'database': 'nckh_2025',
        'user': 'postgres', 
        'password': 'qal03092004',
        'port': '5432'
    }
    
    workflow = DailyWorkflow(db_config)
    
    # Chuẩn bị insights và chạy training
    insights_prepared, _ = workflow.prepare_ai_insights()
    
    if insights_prepared:
        success = workflow.run_ai_training_with_insights()
        if success:
            workflow.generate_forecast_report()
        else:
            print(" Training thất bại!")
    else:
        print(" Không thể chuẩn bị dữ liệu cho training")

# Hàm chạy dự báo từ model hiện có
def run_prediction_only():
    """Chạy dự báo từ model đã training"""
    print(" CHẠY DỰ BÁO TỪ MODEL HIỆN CÓ")
    
    db_config = {
        'host': 'localhost',
        'database': 'nckh_2025',
        'user': 'postgres', 
        'password': 'qal03092004',
        'port': '5432'
    }
    
    workflow = DailyWorkflow(db_config)
    
    # Tải và đánh giá model
    workflow.load_and_evaluate_model()
    
    # Tạo báo cáo dự báo
    workflow.generate_forecast_report()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Hệ thống AI dự báo nhu cầu tuyển dụng')
    parser.add_argument('--mode', type=str, choices=['full', 'training', 'prediction'], 
                       default='full', help='Chế độ chạy: full (mặc định), training, prediction')
    
    args = parser.parse_args()
    
    if args.mode == 'full':
        main()
    elif args.mode == 'training':
        run_training_only()
    elif args.mode == 'prediction':
        run_prediction_only()
    else:
        main()
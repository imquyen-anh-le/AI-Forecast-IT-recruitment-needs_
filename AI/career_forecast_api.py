from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
import json
import psycopg2
from sklearn.metrics import mean_absolute_error, mean_squared_error
import sys
import warnings

# Thêm import từ daily_workflow
sys.path.append('.')  # Thêm current directory để import modules
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

class CareerForecastAI:
    def __init__(self, db_config):
        self.db_config = db_config
        self.model = None
        self.daily_workflow = None
        self.preprocessor = None
        self.load_model()
        self.initialize_workflow()
    
    def initialize_workflow(self):
        """Khởi tạo DailyWorkflow và preprocessor"""
        try:
            from daily_workflow import DailyWorkflow
            self.daily_workflow = DailyWorkflow(self.db_config)
            
            # Khởi tạo preprocessor từ daily_workflow
            if self.daily_workflow.initialize_preprocessor():
                self.preprocessor = self.daily_workflow.preprocessor
                print("✅ Đã kết nối với DailyWorkflow và Preprocessor")
                return True
            else:
                print("❌ Không thể khởi tạo preprocessor")
                return False
                
        except Exception as e:
            print(f"❌ Lỗi khởi tạo workflow: {e}")
            return False
    
    def load_model(self):
        """Load AI model đã training từ daily_workflow"""
        try:
            # Tìm model mới nhất từ daily_workflow
            current_files = [f for f in os.listdir('.') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            models_files = []
            if os.path.exists('models'):
                models_files = [f for f in os.listdir('models') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            
            all_models = current_files + models_files
            if all_models:
                latest_model = max(all_models)
                model_path = latest_model if latest_model in current_files else os.path.join('models', latest_model)
                
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"✅ Đã load model: {model_path}")
                return True
            else:
                print("❌ Không tìm thấy model file")
                return False
        except Exception as e:
            print(f"❌ Lỗi load model: {e}")
            return False
    
    def get_real_time_market_data(self, career):
        """Lấy dữ liệu thị trường thời gian thực từ database"""
        try:
            conn = psycopg2.connect(**self.db_config)
            
            # Lấy dữ liệu thống kê theo career
            query = """
            SELECT 
                COUNT(*) as total_jobs,
                COUNT(DISTINCT company) as unique_companies,
                AVG(CASE WHEN salary IS NOT NULL THEN salary END) as avg_salary,
                MIN(crawled_at) as first_crawl,
                MAX(crawled_at) as latest_crawl
            FROM jobs 
            WHERE title ILIKE %s AND crawled_at >= CURRENT_DATE - INTERVAL '30 days'
            """
            
            career_keywords = self.get_career_keywords(career)
            stats = pd.read_sql(query, conn, params=[f"%{career_keywords}%"]).iloc[0]
            
            # Phân tích trend 7 ngày gần nhất
            trend_query = """
            SELECT 
                DATE(crawled_at) as date,
                COUNT(*) as daily_jobs
            FROM jobs 
            WHERE title ILIKE %s AND crawled_at >= CURRENT_DATE - INTERVAL '7 days'
            GROUP BY DATE(crawled_at)
            ORDER BY date
            """
            
            trend_data = pd.read_sql(trend_query, conn, params=[f"%{career_keywords}%"])
            conn.close()
            
            # Tính toán growth rate
            if len(trend_data) >= 2:
                latest = trend_data['daily_jobs'].iloc[-1]
                previous = trend_data['daily_jobs'].iloc[-2]
                growth_rate = ((latest - previous) / previous * 100) if previous > 0 else 0
            else:
                growth_rate = 0
            
            # Phân tích competition level dựa trên số company/job
            competition_ratio = stats['unique_companies'] / max(stats['total_jobs'], 1)
            
            return {
                'total_jobs_30days': int(stats['total_jobs']),
                'unique_companies': int(stats['unique_companies']),
                'avg_salary': round(stats['avg_salary'] / 1000000, 1) if pd.notna(stats['avg_salary']) else None,
                'growth_rate_7days': round(growth_rate, 1),
                'competition_level': self.assess_competition(competition_ratio),
                'data_freshness': stats['latest_crawl'].strftime('%Y-%m-%d %H:%M') if pd.notna(stats['latest_crawl']) else 'N/A'
            }
            
        except Exception as e:
            print(f"❌ Lỗi lấy real-time market data: {e}")
            return self.get_fallback_market_data(career)
    
    def assess_competition(self, competition_ratio):
        """Đánh giá mức độ cạnh tranh"""
        if competition_ratio > 0.3:
            return "Thấp"  # Nhiều job, ít company
        elif competition_ratio > 0.15:
            return "Trung bình"
        else:
            return "Cao"  # Ít job, nhiều company
    
    def get_fallback_market_data(self, career):
        """Fallback data khi không lấy được real-time data"""
        fallback_data = {
            "Web Development": {"total_jobs_30days": 1500, "growth_rate_7days": 5.2},
            "AI/Machine Learning": {"total_jobs_30days": 800, "growth_rate_7days": 8.7},
            "Data Science": {"total_jobs_30days": 1200, "growth_rate_7days": 6.3},
            "Mobile Development": {"total_jobs_30days": 900, "growth_rate_7days": 3.1},
            "DevOps/Cloud": {"total_jobs_30days": 700, "growth_rate_7days": 9.2},
            "Cybersecurity": {"total_jobs_30days": 600, "growth_rate_7days": 7.5}
        }
        return fallback_data.get(career, {"total_jobs_30days": 500, "growth_rate_7days": 4.0})
    
    def get_historical_data(self, career, location):
        """Lấy dữ liệu lịch sử từ preprocessor"""
        try:
            if not self.preprocessor:
                print("❌ Preprocessor chưa được khởi tạo")
                return pd.DataFrame()
            
            # Sử dụng preprocessor từ daily_workflow để lấy processed data
            processed_data, features = self.preprocessor.prepare_training_data()
            
            if processed_data is None or len(processed_data) == 0:
                print("❌ Không có processed data")
                return pd.DataFrame()
            
            # Lọc theo career và location (nếu có thể)
            career_data = self.filter_data_by_career(processed_data, career, location)
            
            return career_data
            
        except Exception as e:
            print(f"❌ Lỗi lấy historical data từ preprocessor: {e}")
            return pd.DataFrame()
    
    def filter_data_by_career(self, processed_data, career, location):
        """Lọc data theo career và location từ processed data"""
        try:
            # Tạo bản copy để tránh thay đổi data gốc
            df = processed_data.copy()
            
            # Scaling factor theo career
            scaling_factors = {
                "Web Development": 1.0,
                "AI/Machine Learning": 0.6,
                "Data Science": 0.8,
                "Mobile Development": 0.7,
                "DevOps/Cloud": 0.5,
                "Cybersecurity": 0.4
            }
            
            scale_factor = scaling_factors.get(career, 0.5)
            df['job_count'] = df['y'] * scale_factor
            
            return df[['ds', 'job_count']]
            
        except Exception as e:
            print(f"❌ Lỗi filter data: {e}")
            return processed_data[['ds', 'y']].rename(columns={'y': 'job_count'})
    
    def get_career_keywords(self, career):
        """Map ngành nghề sang keywords tìm kiếm"""
        keyword_map = {
            "Web Development": "web|frontend|front-end|backend|back-end|fullstack|react|angular|vue|node",
            "AI/Machine Learning": "ai|machine learning|ml|deep learning|nlp|computer vision",
            "Data Science": "data scientist|data analyst|data engineer|data science|bi|business intelligence",
            "Mobile Development": "mobile|android|ios|flutter|react native|swift|kotlin",
            "DevOps/Cloud": "devops|cloud|aws|azure|docker|kubernetes|sre",
            "Cybersecurity": "cyber|security|bảo mật|an ninh mạng"
        }
        return keyword_map.get(career, career.lower())
    
    def forecast_jobs(self, career, location, experience, forecast_period):
        """Dự báo cơ hội việc làm sử dụng AI model"""
        try:
            # Lấy dữ liệu lịch sử từ preprocessor
            historical_data = self.get_historical_data(career, location)
            
            if len(historical_data) < 7:
                print("⚠️ Không đủ dữ liệu lịch sử, sử dụng fallback forecast")
                return self.get_fallback_forecast(career, location, forecast_period)
            
            # Sử dụng AI model để dự báo nếu có
            if self.model:
                return self.predict_with_ai_model(historical_data, career, forecast_period, experience)
            else:
                return self.calculate_statistical_forecast(historical_data, career, forecast_period, experience)
            
        except Exception as e:
            print(f"❌ Lỗi forecasting: {e}")
            return self.get_fallback_forecast(career, location, forecast_period)
    
    def predict_with_ai_model(self, historical_data, career, forecast_period, experience):
        """Dự báo sử dụng AI model"""
        try:
            days_to_forecast = self.get_days_from_period(forecast_period)
            
            # Chuẩn bị features cho model
            future_dates = pd.date_range(
                start=historical_data['ds'].max() + timedelta(days=1),
                periods=days_to_forecast,
                freq='D'
            )
            
            # Tạo future dataframe
            future_df = pd.DataFrame({'ds': future_dates})
            
            # Thêm features cần thiết
            future_df['day_of_week'] = future_df['ds'].dt.dayofweek
            future_df['month'] = future_df['ds'].dt.month
            future_df['year'] = future_df['ds'].dt.year
            
            # Dự báo với model - SỬA LỖI Ở ĐÂY
            # Giả sử model có method predict, nếu không dùng statistical
            if hasattr(self.model, 'predict'):
                try:
                    forecast = self.model.predict(future_df)
                    # Xử lý kết quả forecast tùy thuộc vào model type
                    if hasattr(forecast, 'yhat'):
                        forecast_values = forecast.yhat.values
                    elif isinstance(forecast, (pd.DataFrame, pd.Series)):
                        forecast_values = forecast.values
                    else:
                        forecast_values = forecast
                except Exception as model_error:
                    print(f"❌ Lỗi khi predict với model: {model_error}")
                    return self.calculate_statistical_forecast(historical_data, career, forecast_period, experience)
            else:
                print("⚠️ Model không có method predict, sử dụng statistical forecast")
                return self.calculate_statistical_forecast(historical_data, career, forecast_period, experience)
            
            # Đảm bảo forecast_values là numpy array
            if not isinstance(forecast_values, np.ndarray):
                forecast_values = np.array(forecast_values)
            
            total_forecast = np.sum(forecast_values)
            avg_daily = total_forecast / days_to_forecast
            
            # Điều chỉnh theo kinh nghiệm
            exp_factor = self.get_experience_factor(experience)
            adjusted_total = total_forecast * exp_factor
            adjusted_avg = avg_daily * exp_factor
            
            return {
                'total_jobs': max(0, int(adjusted_total)),
                'avg_daily_jobs': round(max(0, adjusted_avg), 1),
                'forecast_period': days_to_forecast,
                'confidence': self.calculate_model_confidence(historical_data),
                'trend': self.analyze_trend_from_forecast(forecast_values),
                'daily_breakdown': [round(float(x), 1) for x in forecast_values[:7]],
                'forecast_method': 'AI Model'
            }
            
        except Exception as e:
            print(f"❌ Lỗi AI model prediction: {e}")
            return self.calculate_statistical_forecast(historical_data, career, forecast_period, experience)
    
    def calculate_statistical_forecast(self, historical_data, career, forecast_period, experience):
        """Dự báo thống kê khi không có AI model"""
        days_to_forecast = self.get_days_from_period(forecast_period)
        
        # Phân tích historical data
        recent_mean = historical_data['job_count'].tail(30).mean()
        trend = self.analyze_trend(historical_data)
        
        # Điều chỉnh theo trend
        trend_factor = 1.05 if trend == "increasing" else 0.95 if trend == "decreasing" else 1.0
        
        # Điều chỉnh theo kinh nghiệm
        exp_factor = self.get_experience_factor(experience)
        
        base_forecast = recent_mean * trend_factor * exp_factor
        total_forecast = base_forecast * days_to_forecast
        avg_daily = base_forecast
        
        return {
            'total_jobs': max(0, int(total_forecast)),
            'avg_daily_jobs': round(max(0, avg_daily), 1),
            'forecast_period': days_to_forecast,
            'confidence': self.calculate_statistical_confidence(historical_data),
            'trend': trend,
            'daily_breakdown': [round(avg_daily, 1)] * min(7, days_to_forecast),
            'forecast_method': 'Statistical'
        }
    
    def get_days_from_period(self, period):
        """Chuyển đổi timeframe sang số ngày"""
        period_map = {
            "1 tuần": 7,
            "2 tuần": 14,
            "1 tháng": 30,
            "3 tháng": 90,
            "6 tháng": 180,
            "1 năm": 365
        }
        return period_map.get(period, 30)
    
    def get_experience_factor(self, experience):
        """Hệ số điều chỉnh theo kinh nghiệm"""
        factors = {
            "Dưới 1 năm": 0.8,
            "1-3 năm": 1.0,
            "3-5 năm": 1.2,
            "5-7 năm": 1.1,
            "Trên 7 năm": 0.9
        }
        return factors.get(experience, 1.0)
    
    def analyze_trend(self, df):
        """Phân tích xu hướng từ historical data"""
        if len(df) < 14:
            return "stable"
        
        recent_data = df.tail(14)
        if len(recent_data) < 2:
            return "stable"
            
        first_half = recent_data['job_count'].head(7).mean()
        second_half = recent_data['job_count'].tail(7).mean()
        
        if second_half > first_half * 1.1:
            return "increasing"
        elif second_half < first_half * 0.9:
            return "decreasing"
        else:
            return "stable"
    
    def analyze_trend_from_forecast(self, forecast_values):
        """Phân tích xu hướng từ forecast values"""
        if len(forecast_values) < 7:
            return "stable"
        
        first_half = np.mean(forecast_values[:7])
        second_half = np.mean(forecast_values[-7:])
        
        if second_half > first_half * 1.05:
            return "increasing"
        elif second_half < first_half * 0.95:
            return "decreasing"
        else:
            return "stable"
    
    def calculate_model_confidence(self, historical_data):
        """Tính độ tin cậy cho AI model"""
        data_points = len(historical_data)
        confidence = 70  # Base confidence
        
        if data_points >= 90:
            confidence += 20
        elif data_points >= 30:
            confidence += 10
        
        return max(50, min(95, confidence))
    
    def calculate_statistical_confidence(self, historical_data):
        """Tính độ tin cậy cho statistical forecast"""
        data_points = len(historical_data)
        
        if data_points >= 60:
            return 80
        elif data_points >= 30:
            return 70
        elif data_points >= 14:
            return 60
        else:
            return 50
    
    def get_fallback_forecast(self, career, location, days_to_forecast):
        """Dự báo fallback khi không đủ dữ liệu"""
        base_estimates = {
            "Web Development": 150,
            "AI/Machine Learning": 80,
            "Data Science": 120,
            "Mobile Development": 90,
            "DevOps/Cloud": 70,
            "Cybersecurity": 60
        }
        
        base_jobs = base_estimates.get(career, 50) * (days_to_forecast / 30)
        
        return {
            'total_jobs': int(base_jobs),
            'avg_daily_jobs': round(base_jobs / days_to_forecast, 1),
            'forecast_period': days_to_forecast,
            'confidence': 50,
            'trend': "stable",
            'daily_breakdown': [round(base_jobs / days_to_forecast, 1)] * min(7, days_to_forecast),
            'forecast_method': 'Fallback',
            'note': 'Dự báo dựa trên dữ liệu thị trường trung bình'
        }
    
    def assess_opportunity_level(self, avg_daily_jobs, growth_rate):
        """Đánh giá mức độ cơ hội"""
        if avg_daily_jobs > 50 and growth_rate > 5:
            return "Rất cao"
        elif avg_daily_jobs > 20:
            return "Cao" 
        elif avg_daily_jobs > 10:
            return "Trung bình"
        else:
            return "Thấp"
    
    def assess_demand_level(self, total_jobs_30days):
        """Đánh giá mức độ nhu cầu"""
        if total_jobs_30days > 1000:
            return "Rất cao"
        elif total_jobs_30days > 500:
            return "Cao"
        elif total_jobs_30days > 200:
            return "Trung bình"
        else:
            return "Thấp"
    
    def assess_timeframe_suitability(self, days, career):
        """Đánh giá tính phù hợp của timeframe"""
        if days <= 30:
            return "Tốt cho tìm việc ngắn hạn"
        elif days <= 90:
            return "Lý tưởng cho kế hoạch 3 tháng"
        else:
            return "Phù hợp cho kế hoạch dài hạn"
    
    def generate_dynamic_tech_recommendations(self, career, experience, location, real_time_data):
        """Đề xuất công nghệ động dựa trên real-time data"""
        base_tech = {
            "Web Development": {
                "core": ["JavaScript", "React", "Node.js", "HTML/CSS", "TypeScript"],
                "advanced": ["Next.js", "GraphQL", "WebSocket", "Microservices"],
                "emerging": ["Web3", "Svelte", "Qwik"]
            },
            "AI/Machine Learning": {
                "core": ["Python", "TensorFlow", "PyTorch", "Pandas", "NumPy"],
                "advanced": ["LLM", "Computer Vision", "Reinforcement Learning"],
                "emerging": ["AutoML", "MLOps", "Federated Learning"]
            },
            # ... thêm các career khác
        }
        
        career_tech = base_tech.get(career, {"core": [], "advanced": [], "emerging": []})
        
        # Điều chỉnh theo kinh nghiệm
        if experience in ["Dưới 1 năm", "1-3 năm"]:
            core_tech = career_tech.get("core", [])
            emerging_tech = career_tech.get("emerging", [])[:2]
        else:
            core_tech = career_tech.get("core", []) + career_tech.get("advanced", [])
            emerging_tech = career_tech.get("emerging", [])
        
        return {
            'core_technologies': core_tech,
            'emerging_tech': emerging_tech,
            'learning_focus': "Nền tảng" if experience in ["Dưới 1 năm", "1-3 năm"] else "Chuyên sâu",
            'priority_level': "Cao" if experience in ["Dưới 1 năm", "1-3 năm"] else "Trung bình"
        }
    
    def generate_dynamic_market_comment(self, career, real_time_data, forecast_result):
        """Tạo market comment động"""
        growth = real_time_data['growth_rate_7days']
        trend = forecast_result['trend']
        
        if growth > 10 and trend == "increasing":
            return f"Ngành {career} đang bùng nổ với tốc độ tăng trưởng {growth}% và xu hướng tăng mạnh"
        elif growth > 5:
            return f"Ngành {career} đang phát triển ổn định với tăng trưởng {growth}%"
        else:
            return f"Ngành {career} có tốc độ tăng trưởng {growth}%, thị trường ổn định"
    
    def generate_personalized_advice(self, career, experience, location, forecast_result, real_time_data):
        """Tạo lời khuyên cá nhân hóa"""
        advice = []
        
        # Advice dựa trên kinh nghiệm
        if experience == "Dưới 1 năm":
            advice.extend([
                "Tập trung xây dựng portfolio project",
                "Tham gia internship hoặc junior positions",
                "Học core technologies thật vững"
            ])
        elif experience == "1-3 năm":
            advice.extend([
                "Mở rộng skill set sang related technologies",
                "Tìm cơ hội mid-level positions", 
                "Tham gia open source projects"
            ])
        
        # Advice dựa trên forecast
        if forecast_result['trend'] == "increasing":
            advice.append("Thị trường đang tăng trưởng - Thời điểm tốt để tìm kiếm cơ hội mới")
        
        return advice
    
    def generate_career_insights(self, career, experience, location, real_time_data):
        """Tạo insights về ngành nghề"""
        insights = []
        
        insights.append(f"Ngành {career} có {real_time_data['total_jobs_30days']} việc làm trong 30 ngày qua")
        insights.append(f"Tốc độ tăng trưởng: {real_time_data['growth_rate_7days']}% (7 ngày gần nhất)")
        
        if experience in ["1-3 năm", "3-5 năm"]:
            insights.append(f"Với {experience} kinh nghiệm, bạn có thể target mid-senior level positions")
        
        return insights
    
    def get_fallback_market_analysis(self, career, experience, location, forecast_result):
        """Fallback market analysis khi có lỗi"""
        return {
            'market_analysis': {
                'career_demand': 'Trung bình',
                'competition_level': 'Trung bình',
                'market_growth': '10% năm',
                'market_comment': f'Phân tích thị trường {career} đang được cập nhật',
                'key_technologies': ['Python', 'JavaScript', 'SQL'],
                'emerging_technologies': ['AI/ML', 'Cloud', 'DevOps'],
                'data_freshness': 'N/A'
            },
            'opportunity_assessment': {
                'opportunity_level': 'Trung bình',
                'total_opportunities': forecast_result['total_jobs'],
                'daily_opportunities': forecast_result['avg_daily_jobs'],
                'forecast_confidence': f"{forecast_result['confidence']}%",
                'market_trend': forecast_result['trend'],
                'timeframe_suitability': self.assess_timeframe_suitability(forecast_result['forecast_period'], career),
                'recent_growth': 5.0
            },
            'technology_recommendations': {
                'core_technologies': ['Python', 'JavaScript', 'SQL'],
                'emerging_tech': ['AI/ML', 'Cloud Computing'],
                'learning_focus': 'Nền tảng',
                'priority_level': 'Cao'
            },
            'personalized_advice': [
                "Cập nhật kỹ năng liên tục",
                "Xây dựng network trong ngành",
                "Theo dõi xu hướng công nghệ mới"
            ],
            'career_insights': [
                f"Ngành {career} đang phát triển ổn định",
                "Nhu cầu nhân sự chất lượng cao vẫn duy trì"
            ]
        }

    def analyze_career_profile(self, profile_data):
        """Phân tích profile và tạo báo cáo đầy đủ"""
        try:
            career = profile_data.get('career')
            location = profile_data.get('location') 
            experience = profile_data.get('experience')
            forecast_period = profile_data.get('forecast_period', '1 tháng')
            
            print(f"🔍 Phân tích profile:")
            print(f"   Ngành nghề: {career}")
            print(f"   Khu vực: {location}")
            print(f"   Kinh nghiệm: {experience}")
            print(f"   Thời gian dự báo: {forecast_period}")
            
            # 1. Dự báo cơ hội việc làm
            forecast_result = self.forecast_jobs(career, location, experience, forecast_period)
            
            # 2. Phân tích thị trường và đánh giá
            market_analysis = self.analyze_market_conditions(career, location, experience, forecast_result)
            
            return {
                'success': True,
                'forecast': forecast_result,
                'market_analysis': market_analysis,
                'profile_summary': {
                    'career': career,
                    'location': location, 
                    'experience': experience,
                    'forecast_period': forecast_period
                }
            }
            
        except Exception as e:
            print(f"❌ Lỗi phân tích profile: {e}")
            return {'success': False, 'error': str(e)}

# Database configuration
db_config = {
    'host': 'localhost',
    'database': 'nckh_2025',
    'user': 'postgres', 
    'password': 'qal03092004',
    'port': '5432'
}

# Khởi tạo AI analyzer
ai_analyzer = CareerForecastAI(db_config)

@app.route('/')
def home():
    """Trang chủ đơn giản"""
    return jsonify({
        'message': 'Career Forecast AI API đang hoạt động',
        'endpoints': {
            'GET /api/health': 'Kiểm tra tình trạng server',
            'POST /api/analyze-career': 'Phân tích và dự báo nghề nghiệp',
            'GET /api/db-status': 'Kiểm tra kết nối database'
        },
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/analyze-career', methods=['POST','GET'])
def analyze_career():
    """API endpoint nhận input từ form và trả về phân tích AI"""
    try:
        # Nếu là GET request, trả về phân tích mẫu
        if request.method == 'GET':
            sample_analysis = {
                'success': True,
                'forecast': {
                    'total_jobs': 150,
                    'avg_daily_jobs': 5.0,
                    'forecast_period': 30,
                    'confidence': 85,
                    'trend': 'increasing',
                    'forecast_method': 'AI Model'
                },
                'market_analysis': {
                    'career_demand': 'Cao',
                    'market_comment': 'Ngành IT đang phát triển mạnh',
                    'key_technologies': ['Python', 'JavaScript', 'React'],
                    'opportunity_level': 'Rất cao'
                },
                'profile_summary': {
                    'career': 'Web Development',
                    'experience': '1-3 năm',
                    'location': 'Hà Nội'
                },
                'timestamp': datetime.now().isoformat()
            }
            return jsonify(sample_analysis)
        
        # Nếu là POST request, xử lý như bình thường
        data = request.get_json()
        
        print("📥 Nhận request phân tích career:", data)
        
        # Validate input
        if not data or 'career' not in data:
            return jsonify({
                'success': False,
                'error': 'Thiếu thông tin ngành nghề quan tâm'
            }), 400
        
        # Phân tích với AI
        result = ai_analyzer.analyze_career_profile(data)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Lỗi API: {e}")
        return jsonify({
            'success': False,
            'error': f'Lỗi hệ thống: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': ai_analyzer.model is not None,
        'workflow_connected': ai_analyzer.daily_workflow is not None,
        'preprocessor_connected': ai_analyzer.preprocessor is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/db-status', methods=['GET'])
def db_status():
    """Kiểm tra kết nối database"""
    try:
        conn = psycopg2.connect(**db_config)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) as total_jobs FROM jobs")
        total_jobs = cursor.fetchone()[0]
        
        cursor.execute("SELECT MAX(crawled_at) as latest_crawl FROM jobs")
        latest_crawl = cursor.fetchone()[0]
        
        cursor.close()
        conn.close()
        
        return jsonify({
            'database_connected': True,
            'total_jobs': total_jobs,
            'latest_crawl': latest_crawl.strftime('%Y-%m-%d %H:%M') if latest_crawl else 'N/A'
        })
        
    except Exception as e:
        return jsonify({
            'database_connected': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("🚀 Khởi động Career Forecast AI Server...")
    app.run(host='0.0.0.0', port=5800, debug=False, threaded=True)
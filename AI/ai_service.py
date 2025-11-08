# ai_service.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import psycopg2
import json
import os
from typing import Dict, List, Optional

app = Flask(__name__)
CORS(app)  # Cho phép C# API gọi qua

# Config database
DB_CONFIG = {
    'host': 'localhost',
    'database': 'nckh_2025',
    'user': 'postgres', 
    'password': 'qal03092004',
    'port': '5432'
}

class AIAnalysisService:
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load model AI mới nhất"""
        try:
            model_files = [f for f in os.listdir('.') if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            if os.path.exists('models'):
                model_files += [os.path.join('models', f) for f in os.listdir('models') 
                              if f.startswith('it_jobs_model_') and f.endswith('.pkl')]
            
            if model_files:
                latest_model = max(model_files)
                with open(latest_model, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"✅ Đã load AI model: {latest_model}")
            else:
                print("⚠️ Chưa có model nào được training")
        except Exception as e:
            print(f"❌ Lỗi load model: {e}")
    
    def get_historical_data(self, industry: str = None, location: str = None, days: int = 30) -> pd.DataFrame:
        """Lấy dữ liệu lịch sử từ database với filter"""
        try:
            conn = psycopg2.connect(**DB_CONFIG)
            
            # Base query
            query = """
            SELECT 
                DATE(crawled_at) as ds,
                COUNT(*) as y
            FROM jobs 
            WHERE 1=1
            """
            
            params = []
            
            # Filter theo ngành (industry)
            if industry and industry != 'all':
                query += " AND title ILIKE %s"
                params.append(f'%{industry}%')
            
            # Filter theo khu vực (location)  
            if location and location != 'all':
                query += " AND location ILIKE %s"
                params.append(f'%{location}%')
            
            query += " GROUP BY DATE(crawled_at) ORDER BY ds"
            
            data = pd.read_sql(query, conn, params=params)
            conn.close()
            
            if len(data) > 0:
                data['ds'] = pd.to_datetime(data['ds'])
            
            return data
            
        except Exception as e:
            print(f"❌ Lỗi get_historical_data: {e}")
            return pd.DataFrame()
    
    def generate_forecast(self, historical_data: pd.DataFrame, periods: int = 30) -> Dict:
        """Tạo dự báo từ dữ liệu lịch sử"""
        try:
            if self.model is None or len(historical_data) < 7:
                return self.generate_fallback_forecast(historical_data, periods)
            
            # Tạo future dataframe
            future = self.model.make_future_dataframe(periods=periods)
            forecast = self.model.predict(future)
            
            # Lấy phần dự báo tương lai
            future_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods)
            
            # Phân tích trend
            trend_analysis = self.analyze_trend(forecast, historical_data)
            
            return {
                'forecast': future_forecast.to_dict('records'),
                'trend_analysis': trend_analysis,
                'confidence': 'high',
                'model_used': True
            }
            
        except Exception as e:
            print(f"❌ Lỗi generate_forecast: {e}")
            return self.generate_fallback_forecast(historical_data, periods)
    
    def generate_fallback_forecast(self, historical_data: pd.DataFrame, periods: int) -> Dict:
        """Dự báo fallback khi không có model hoặc ít data"""
        if len(historical_data) == 0:
            # Trả về dự báo mặc định nếu không có data
            default_forecast = []
            current_date = datetime.now().date()
            avg_jobs = 100  # Giá trị mặc định
            
            for i in range(periods):
                date = current_date + timedelta(days=i+1)
                default_forecast.append({
                    'ds': date.isoformat(),
                    'yhat': avg_jobs,
                    'yhat_lower': avg_jobs * 0.7,
                    'yhat_upper': avg_jobs * 1.3
                })
            
            return {
                'forecast': default_forecast,
                'trend_analysis': {
                    'trend': 'stable',
                    'growth_rate': 0,
                    'confidence': 'low',
                    'message': 'Không đủ dữ liệu lịch sử để phân tích'
                },
                'confidence': 'low',
                'model_used': False
            }
        
        # Simple forecasting dựa trên historical average
        avg_jobs = historical_data['y'].mean()
        last_date = historical_data['ds'].max()
        
        forecast_data = []
        for i in range(periods):
            date = last_date + timedelta(days=i+1)
            forecast_data.append({
                'ds': date.isoformat(),
                'yhat': avg_jobs,
                'yhat_lower': avg_jobs * 0.8,
                'yhat_upper': avg_jobs * 1.2
            })
        
        return {
            'forecast': forecast_data,
            'trend_analysis': {
                'trend': 'stable',
                'growth_rate': 0,
                'confidence': 'medium',
                'message': 'Dự báo dựa trên trung bình lịch sử'
            },
            'confidence': 'medium',
            'model_used': False
        }
    
    def analyze_trend(self, forecast: pd.DataFrame, historical_data: pd.DataFrame) -> Dict:
        """Phân tích xu hướng từ forecast và historical data"""
        try:
            if len(historical_data) < 2:
                return {
                    'trend': 'unknown',
                    'growth_rate': 0,
                    'confidence': 'low',
                    'message': 'Không đủ dữ liệu để phân tích xu hướng'
                }
            
            # Tính growth rate
            recent_data = historical_data.tail(7)
            if len(recent_data) >= 2:
                first = recent_data['y'].iloc[0]
                last = recent_data['y'].iloc[-1]
                growth_rate = ((last - first) / first * 100) if first > 0 else 0
            else:
                growth_rate = 0
            
            # Xác định trend
            if growth_rate > 10:
                trend = 'up'
                trend_message = f"Xu hướng TĂNG mạnh ({growth_rate:.1f}%)"
            elif growth_rate > 5:
                trend = 'up'
                trend_message = f"Xu hướng tăng ({growth_rate:.1f}%)"
            elif growth_rate < -10:
                trend = 'down' 
                trend_message = f"Xu hướng GIẢM mạnh ({growth_rate:.1f}%)"
            elif growth_rate < -5:
                trend = 'down'
                trend_message = f"Xu hướng giảm ({growth_rate:.1f}%)"
            else:
                trend = 'stable'
                trend_message = "Xu hướng ỔN ĐỊNH"
            
            # Độ tin cậy
            confidence = 'high' if len(historical_data) >= 14 else 'medium' if len(historical_data) >= 7 else 'low'
            
            return {
                'trend': trend,
                'growth_rate': growth_rate,
                'trend_message': trend_message,
                'confidence': confidence,
                'historical_data_points': len(historical_data)
            }
            
        except Exception as e:
            print(f"❌ Lỗi analyze_trend: {e}")
            return {
                'trend': 'unknown',
                'growth_rate': 0,
                'confidence': 'low',
                'message': f'Lỗi phân tích: {str(e)}'
            }
    
    def generate_insights(self, industry: str, location: str, historical_data: pd.DataFrame) -> Dict:
        """Tạo insights và nhận xét thông minh"""
        try:
            insights = []
            
            # Phân tích theo ngành
            if industry and industry != 'all':
                industry_insights = self.get_industry_insights(industry, historical_data)
                insights.extend(industry_insights)
            
            # Phân tích theo khu vực
            if location and location != 'all':
                location_insights = self.get_location_insights(location, historical_data)
                insights.extend(location_insights)
            
            # Phân tích tổng quan
            general_insights = self.get_general_insights(historical_data)
            insights.extend(general_insights)
            
            return {
                'insights': insights,
                'summary': self.generate_summary(insights),
                'generated_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            print(f"❌ Lỗi generate_insights: {e}")
            return {
                'insights': ['Hệ thống đang phân tích dữ liệu...'],
                'summary': 'Đang xử lý thông tin',
                'error': str(e)
            }
    
    def get_industry_insights(self, industry: str, data: pd.DataFrame) -> List[str]:
        """Insights theo ngành cụ thể"""
        insights = []
        
        if len(data) > 0:
            avg_jobs = data['y'].mean()
            max_jobs = data['y'].max()
            
            insights.append(f"📊 Ngành {industry.upper()} có trung bình {avg_jobs:.1f} jobs/ngày")
            
            if max_jobs > avg_jobs * 2:
                insights.append(f"🚀 Có ngày đỉnh điểm lên đến {max_jobs:.0f} jobs")
            
            if len(data) >= 7:
                recent_avg = data.tail(7)['y'].mean()
                if recent_avg > avg_jobs * 1.2:
                    insights.append("📈 Tuần gần đây có xu hướng tăng so với trung bình")
                elif recent_avg < avg_jobs * 0.8:
                    insights.append("📉 Tuần gần đây có xu hướng giảm so với trung bình")
        
        return insights
    
    def get_location_insights(self, location: str, data: pd.DataFrame) -> List[str]:
        """Insights theo khu vực"""
        insights = []
        
        if len(data) > 0:
            total_jobs = data['y'].sum()
            insights.append(f"🏙️ Khu vực {location.upper()} có tổng {total_jobs:.0f} jobs")
            
            if len(data) >= 14:
                # Phân tích tính ổn định
                std_dev = data['y'].std()
                avg_jobs = data['y'].mean()
                cv = (std_dev / avg_jobs * 100) if avg_jobs > 0 else 0
                
                if cv < 30:
                    insights.append("✅ Thị trường khá ổn định")
                elif cv > 70:
                    insights.append("⚡ Thị trường biến động mạnh")
        
        return insights
    
    def get_general_insights(self, data: pd.DataFrame) -> List[str]:
        """Insights tổng quan"""
        insights = []
        
        if len(data) >= 7:
            # Phân tích weekly pattern
            data['day_of_week'] = data['ds'].dt.dayofweek
            weekly_pattern = data.groupby('day_of_week')['y'].mean()
            
            best_day = weekly_pattern.idxmax()
            worst_day = weekly_pattern.idxmax()
            
            days = ['Thứ 2', 'Thứ 3', 'Thứ 4', 'Thứ 5', 'Thứ 6', 'Thứ 7', 'Chủ nhật']
            insights.append(f"📅 {days[best_day]} thường có nhiều jobs nhất")
            insights.append(f"📅 {days[worst_day]} thường có ít jobs nhất")
        
        return insights
    
    def generate_summary(self, insights: List[str]) -> str:
        """Tạo summary từ insights"""
        if not insights:
            return "Chưa có đủ dữ liệu để đưa ra nhận định"
        
        positive_keywords = ['tăng', 'TĂNG', 'ổn định', 'nhiều', 'đỉnh điểm']
        negative_keywords = ['giảm', 'GIẢM', 'biến động', 'ít']
        
        positive_count = sum(1 for insight in insights if any(keyword in insight for keyword in positive_keywords))
        negative_count = sum(1 for insight in insights if any(keyword in insight for keyword in negative_keywords))
        
        if positive_count > negative_count:
            return "Thị trường có dấu hiệu tích cực"
        elif negative_count > positive_count:
            return "Thị trường cần theo dõi thêm"
        else:
            return "Thị trường đang trong giai đoạn ổn định"

# Khởi tạo service
ai_service = AIAnalysisService()

# ==================== API ROUTES ====================

@app.route('/health', methods=['GET'])
def health_check():
    """Kiểm tra tình trạng service"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': ai_service.model is not None,
        'timestamp': datetime.now().isoformat(),
        'service': 'AI Job Market Analysis'
    })

@app.route('/analyze', methods=['POST'])
def analyze_market():
    """
    API phân tích thị trường và dự báo
    Body: {
        "industry": "ai",  # optional: 'all', 'ai', 'java', 'frontend', ...
        "location": "hanoi", # optional: 'all', 'hanoi', 'hcm', 'danang', ...
        "forecast_days": 30  # optional
    }
    """
    try:
        data = request.get_json()
        
        # Get parameters
        industry = data.get('industry', 'all')
        location = data.get('location', 'all') 
        forecast_days = data.get('forecast_days', 30)
        
        print(f"🔍 Nhận request: industry={industry}, location={location}, days={forecast_days}")
        
        # Lấy historical data
        historical_data = ai_service.get_historical_data(industry, location, forecast_days)
        
        # Tạo forecast
        forecast_result = ai_service.generate_forecast(historical_data, forecast_days)
        
        # Tạo insights
        insights_result = ai_service.generate_insights(industry, location, historical_data)
        
        # Kết hợp kết quả
        response = {
            'success': True,
            'parameters': {
                'industry': industry,
                'location': location,
                'forecast_days': forecast_days
            },
            'data_summary': {
                'historical_data_points': len(historical_data),
                'date_range': {
                    'start': historical_data['ds'].min().isoformat() if len(historical_data) > 0 else None,
                    'end': historical_data['ds'].max().isoformat() if len(historical_data) > 0 else None
                } if len(historical_data) > 0 else None
            },
            'forecast': forecast_result['forecast'],
            'trend_analysis': forecast_result['trend_analysis'],
            'insights': insights_result['insights'],
            'summary': insights_result['summary'],
            'confidence': forecast_result['confidence'],
            'model_used': forecast_result.get('model_used', False),
            'generated_at': datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Lỗi API analyze: {e}")
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Có lỗi xảy ra khi phân tích dữ liệu'
        }), 500

@app.route('/industries', methods=['GET'])
def get_industries():
    """API lấy danh sách ngành nghề có sẵn"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = """
        SELECT DISTINCT 
            CASE 
                WHEN title ILIKE '%ai%' OR title ILIKE '%machine learning%' THEN 'AI/ML'
                WHEN title ILIKE '%java%' OR title ILIKE '%spring%' THEN 'Java'
                WHEN title ILIKE '%python%' THEN 'Python' 
                WHEN title ILIKE '%javascript%' OR title ILIKE '%react%' OR title ILIKE '%vue%' THEN 'JavaScript'
                WHEN title ILIKE '%frontend%' OR title ILIKE '%front-end%' THEN 'Frontend'
                WHEN title ILIKE '%backend%' OR title ILIKE '%back-end%' THEN 'Backend'
                WHEN title ILIKE '%mobile%' OR title ILIKE '%android%' OR title ILIKE '%ios%' THEN 'Mobile'
                WHEN title ILIKE '%devops%' OR title ILIKE '%cloud%' THEN 'DevOps'
                WHEN title ILIKE '%data%' OR title ILIKE '%database%' THEN 'Data'
                ELSE 'Other'
            END as industry
        FROM jobs
        WHERE title IS NOT NULL
        """
        industries = pd.read_sql(query, conn)
        conn.close()
        
        industry_list = [row['industry'] for _, row in industries.iterrows() if row['industry'] != 'Other']
        industry_list = list(set(industry_list))  # Remove duplicates
        
        return jsonify({
            'industries': ['all'] + sorted(industry_list)
        })
        
    except Exception as e:
        print(f"❌ Lỗi get_industries: {e}")
        return jsonify({
            'industries': ['all', 'AI/ML', 'Java', 'Python', 'JavaScript', 'Frontend', 'Backend', 'Mobile', 'DevOps', 'Data']
        })

@app.route('/locations', methods=['GET'])
def get_locations():
    """API lấy danh sách khu vực có sẵn"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = """
        SELECT DISTINCT location
        FROM jobs 
        WHERE location IS NOT NULL AND location != ''
        """
        locations = pd.read_sql(query, conn)
        conn.close()
        
        location_list = [row['location'] for _, row in locations.iterrows()]
        location_list = list(set(location_list))  # Remove duplicates
        
        return jsonify({
            'locations': ['all'] + sorted(location_list)
        })
        
    except Exception as e:
        print(f"❌ Lỗi get_locations: {e}")
        return jsonify({
            'locations': ['all', 'Hà Nội', 'TP HCM', 'Đà Nẵng']
        })

if __name__ == '__main__':
    print("🚀 Khởi động AI Analysis Service...")
    print("📊 Endpoints:")
    print("   GET  /health      - Kiểm tra tình trạng service")
    print("   POST /analyze     - Phân tích và dự báo thị trường")
    print("   GET  /industries  - Danh sách ngành nghề")
    print("   GET  /locations   - Danh sách khu vực")
    app.run(debug=True, host='0.0.0.0', port=5001)
# AI/explore_data.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import psycopg2
from datetime import datetime
import numpy as np

def explore_data():
    # Kết nối database - THAY ĐỔI THEO CẤU HÌNH CỦA BẠN
    conn = psycopg2.connect(
        host="localhost",
        database="nckh_2025",
        user="postgres", 
        password="qal03092004",
        port="5432"
    )
    
    # Lấy toàn bộ dữ liệu từ bảng jobs
    query = "SELECT * FROM jobs ORDER BY crawled_at"
    
    df = pd.read_sql(query, conn)
    conn.close()
    
    print("=" * 60)
    print(" BÁO CÁO PHÂN TÍCH DỮ LIỆU TUYỂN DỤNG IT")
    print("=" * 60)
    
    # 1. THÔNG TIN CƠ BẢN
    print("\n THÔNG TIN TỔNG QUAN:")
    print(f"• Tổng số job: {len(df):,} jobs")
    print(f"• Số công ty: {df['company'].nunique():,} companies")
    print(f"• Địa điểm tuyển dụng: {df['location'].nunique()} locations")
    
    # 2. PHÂN TÍCH THỜI GIAN - FIX LỖI DIVISION BY ZERO
    print(f"\n PHÂN TÍCH THỜI GIAN:")
    if 'crawled_at' in df.columns:
        # Chuyển đổi sang datetime và extract date
        df['crawled_date'] = pd.to_datetime(df['crawled_at']).dt.date
        start_date = df['crawled_date'].min()
        end_date = df['crawled_date'].max()
        days_range = (end_date - start_date).days
        
        print(f"• Thời gian: {start_date} → {end_date}")
        print(f"• Số ngày có dữ liệu: {days_range + 1} ngày")  # +1 vì tính cả start và end
        
        # Kiểm tra nếu chỉ có 1 ngày
        if days_range == 0:
            print(f"•   CẢNH BÁO: Tất cả dữ liệu đều từ 1 ngày duy nhất!")
            print(f"• Số job trong ngày: {len(df)} jobs")
        else:
            print(f"• Số job trung bình/ngày: {len(df)/(days_range + 1):.1f} jobs")
    
    # 3. PHÂN TÍCH CHI TIẾT NGÀY THÁNG
    if 'crawled_at' in df.columns:
        print(f"\n PHÂN TÍCH CHI TIẾT THEO THỜI GIAN:")
        df['crawled_datetime'] = pd.to_datetime(df['crawled_at'])
        
        # Phân tích theo ngày
        daily_stats = df.groupby(df['crawled_datetime'].dt.date).agg({
            'job_id': 'count',
            'company': 'nunique'
        }).reset_index()
        daily_stats.columns = ['date', 'job_count', 'company_count']
        
        print(f"• Số ngày có dữ liệu: {len(daily_stats)} ngày")
        print(f"• Ngày nhiều job nhất: {daily_stats.loc[daily_stats['job_count'].idxmax()]['date']} ({daily_stats['job_count'].max()} jobs)")
        print(f"• Ngày ít job nhất: {daily_stats.loc[daily_stats['job_count'].idxmin()]['date']} ({daily_stats['job_count'].min()} jobs)")
        
        # Hiển thị phân bố theo ngày
        print(f"\n PHÂN BỐ JOB THEO NGÀY:")
        for _, row in daily_stats.iterrows():
            print(f"  • {row['date']}: {row['job_count']} jobs, {row['company_count']} công ty")
    
    # 4. TOP VỊ TRÍ TUYỂN DỤNG
    print(f"\n TOP 10 VỊ TRÍ TUYỂN DỤNG HOT NHẤT:")
    if 'title' in df.columns:
        top_titles = df['title'].value_counts().head(10)
        for i, (title, count) in enumerate(top_titles.items(), 1):
            print(f"  {i:2d}. {title}: {count} jobs")
    else:
        print("  • Không có cột 'title' trong database")
    
    # 5. TOP CÔNG TY TUYỂN DỤNG
    print(f"\n TOP 10 CÔNG TY TUYỂN DỤNG NHIỀU NHẤT:")
    if 'company' in df.columns:
        top_companies = df['company'].value_counts().head(10)
        for i, (company, count) in enumerate(top_companies.items(), 1):
            print(f"  {i:2d}. {company}: {count} jobs")
    else:
        print("  • Không có cột 'company' trong database")
    
    # 6. PHÂN BỐ ĐỊA ĐIỂM
    print(f"\n PHÂN BỐ ĐỊA ĐIỂM TUYỂN DỤNG:")
    if 'location' in df.columns:
        top_locations = df['location'].value_counts().head(10)
        for i, (location, count) in enumerate(top_locations.items(), 1):
            print(f"  {i:2d}. {location}: {count} jobs")
    else:
        print("  • Không có cột 'location' trong database")
    
    # 7. PHÂN TÍCH MỨC LƯƠNG
    print(f"\n PHÂN TÍCH MỨC LƯƠNG:")
    salary_columns = ['salary_min', 'salary_max']
    if all(col in df.columns for col in salary_columns):
        salary_data = df[(df['salary_min'].notna()) & (df['salary_max'].notna())]
        if len(salary_data) > 0:
            print(f"• Số job có thông tin lương: {len(salary_data):,}")
            print(f"• Lương thấp nhất: {salary_data['salary_min'].min():,} VND")
            print(f"• Lương cao nhất: {salary_data['salary_max'].max():,} VND")
            print(f"• Lương trung bình: {salary_data[['salary_min', 'salary_max']].mean().mean():,.0f} VND")
        else:
            print("• Không có thông tin lương trong database")
    else:
        print("• Không có cột lương trong database")
    
    # 8. PHÂN TÍCH KINH NGHIỆM
    print(f"\n PHÂN TÍCH YÊU CẦU KINH NGHIỆM:")
    if 'exp' in df.columns:
        exp_counts = df['exp'].value_counts().head(10)
        for i, (exp, count) in enumerate(exp_counts.items(), 1):
            print(f"  {i:2d}. {exp}: {count} jobs")
    else:
        print("  • Không có cột 'exp' trong database")
    
    # 9. KIỂM TRA DỮ LIỆU THIẾU
    print(f"\n  KIỂM TRA DỮ LIỆU THIẾU:")
    missing_data = df.isnull().sum()
    has_missing = False
    for column, missing_count in missing_data.items():
        if missing_count > 0:
            percentage = (missing_count / len(df)) * 100
            print(f"  • {column}: {missing_count} missing ({percentage:.1f}%)")
            has_missing = True
    if not has_missing:
        print("  •  Không có dữ liệu thiếu") 
    
    return df

def draw_charts(df):
    """Vẽ các biểu đồ phân tích dữ liệu (nhiều ngày)"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('PHÂN TÍCH DỮ LIỆU TUYỂN DỤNG IT', fontsize=16, fontweight='bold')
        
        # 1. Biểu đồ số job theo thời gian
        daily_jobs = df.groupby('crawled_date').size()
        
        axes[0, 0].plot(daily_jobs.index, daily_jobs.values, linewidth=2, marker='o')
        axes[0, 0].set_title('Số lượng job theo ngày')
        axes[0, 0].set_xlabel('Ngày')
        axes[0, 0].set_ylabel('Số job')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Biểu đồ top job titles
        if 'title' in df.columns:
            top_titles = df['title'].value_counts().head(10)
            axes[0, 1].barh(range(len(top_titles)), top_titles.values)
            axes[0, 1].set_yticks(range(len(top_titles)))
            axes[0, 1].set_yticklabels([str(x)[:30] + '...' if len(str(x)) > 30 else str(x) for x in top_titles.index], fontsize=9)
            axes[0, 1].set_title('Top 10 vị trí tuyển dụng')
            axes[0, 1].set_xlabel('Số job')
        
        # 3. Biểu đồ top companies
        if 'company' in df.columns:
            top_companies = df['company'].value_counts().head(8)
            axes[1, 0].bar(range(len(top_companies)), top_companies.values, color='orange', alpha=0.7)
            axes[1, 0].set_xticks(range(len(top_companies)))
            axes[1, 0].set_xticklabels([str(x)[:20] + '...' if len(str(x)) > 20 else str(x) for x in top_companies.index], 
                                     rotation=45, ha='right', fontsize=9)
            axes[1, 0].set_title('Top 8 công ty tuyển dụng')
            axes[1, 0].set_ylabel('Số job')
        
        # 4. Biểu đồ phân bố location
        if 'location' in df.columns:
            top_locations = df['location'].value_counts().head(8)
            axes[1, 1].pie(top_locations.values, labels=top_locations.index, autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title('Phân bố địa điểm tuyển dụng')
        
        plt.tight_layout()
        # plt.savefig('job_analysis_report.png', dpi=300, bbox_inches='tight')
        plt.show()
    except Exception as e:
        print(f" Lỗi khi vẽ biểu đồ: {e}")

def draw_simple_charts(df):
    """Vẽ biểu đồ đơn giản khi chỉ có 1 ngày dữ liệu"""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('PHÂN TÍCH DỮ LIỆU TUYỂN DỤNG IT - 1 NGÀY', fontsize=16, fontweight='bold')
        
        # 1. Biểu đồ top job titles
        if 'title' in df.columns:
            top_titles = df['title'].value_counts().head(10)
            axes[0].barh(range(len(top_titles)), top_titles.values, color='skyblue')
            axes[0].set_yticks(range(len(top_titles)))
            axes[0].set_yticklabels([str(x)[:30] + '...' if len(str(x)) > 30 else str(x) for x in top_titles.index], fontsize=9)
            axes[0].set_title('Top 10 vị trí tuyển dụng')
            axes[0].set_xlabel('Số job')
        
        # 2. Biểu đồ top companies
        if 'company' in df.columns:
            top_companies = df['company'].value_counts().head(8)
            axes[1].bar(range(len(top_companies)), top_companies.values, color='lightcoral', alpha=0.7)
            axes[1].set_xticks(range(len(top_companies)))
            axes[1].set_xticklabels([str(x)[:20] + '...' if len(str(x)) > 20 else str(x) for x in top_companies.index], 
                                  rotation=45, ha='right', fontsize=9)
            axes[1].set_title('Top 8 công ty tuyển dụng')
            axes[1].set_ylabel('Số job')
        
        plt.tight_layout()
        # plt.savefig('job_analysis_single_day.png', dpi=300, bbox_inches='tight')
        plt.show()
    except Exception as e:
        print(f" LOI KHI VE BIEU DO: {e}")

def check_data_quality(df):
    """Kiểm tra chất lượng dữ liệu cho AI training"""
    print("\n" + "=" * 60)
    print(" KIỂM TRA CHẤT LƯỢNG DỮ LIỆU CHO AI")
    print("=" * 60)
    
    issues = []
    warnings = []
    
    # Kiểm tra số lượng dữ liệu
    if len(df) < 100:
        issues.append(f" Dữ liệu quá ít ({len(df)} jobs). Cần ít nhất 100 jobs")
    elif len(df) < 500:
        warnings.append(f" Dữ liệu hơi ít ({len(df)} jobs). Nên crawl thêm")
    else:
        print(f" Số lượng dữ liệu tốt: {len(df)} jobs")
    
    # Kiểm tra thời gian - FIX CHO 1 NGÀY
    if 'crawled_at' in df.columns:
        df['crawled_date'] = pd.to_datetime(df['crawled_at']).dt.date
        unique_dates = df['crawled_date'].nunique()
        
        if unique_dates <= 1:
            issues.append(f" CHỈ CÓ 1 NGÀY DỮ LIỆU! Cần crawl nhiều ngày để train AI")
            issues.append(f"   • Hiện tại: {unique_dates} ngày")
            issues.append(f"   • Yêu cầu: Ít nhất 7-30 ngày để AI học được patterns")
        elif unique_dates < 7:
            issues.append(f" Chỉ có {unique_dates} ngày dữ liệu. Cần ít nhất 7 ngày")
        elif unique_dates < 30:
            warnings.append(f"  Chỉ có {unique_dates} ngày dữ liệu. Nên crawl 30+ ngày")
        else:
            print(f" Số ngày dữ liệu tốt: {unique_dates} ngày")
    
    # Kiểm tra dữ liệu thiếu quan trọng
    critical_columns = ['title', 'company', 'crawled_at']
    for col in critical_columns:
        if col in df.columns and df[col].isnull().sum() > 0:
            issues.append(f" Cột {col} có {df[col].isnull().sum()} giá trị thiếu")
    
    # Hiển thị kết quả kiểm tra
    if issues:
        print("\n VẤN ĐỀ NGHIÊM TRỌNG:")
        for issue in issues:
            print(f"  {issue}")
    else:
        print(" Không có vấn đề nghiêm trọng")
    
    if warnings:
        print("\n CẢNH BÁO:")
        for warning in warnings:
            print(f"  {warning}")
    
    # Đề xuất giải pháp
    if any("CHỈ CÓ 1 NGÀY" in issue for issue in issues):
        print(f"\n ĐỀ XUẤT GIẢI PHÁP:")
        print(f"  1. Chạy crawler nhiều ngày liên tiếp")
        print(f"  2. Crawl dữ liệu lịch sử (nếu có)")
        print(f"  3. Đợi thêm vài ngày để có đủ dữ liệu thời gian")
    
    return len(issues) == 0

if __name__ == "__main__":
    print("Dang Phan Tich Du Lieuu...")
    df = explore_data()
    
    # Kiểm tra chất lượng cho AI
    is_ready_for_ai = check_data_quality(df)
    
    if is_ready_for_ai:
        print("\n ALREADY FOR TRAINING AI!")
    else:
        print("\n YOU NEED IMPROVE DATA BEFORE TRAINING AI")
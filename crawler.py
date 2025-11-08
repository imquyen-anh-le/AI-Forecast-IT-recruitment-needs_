import requests
from bs4 import BeautifulSoup
import psycopg2
from datetime import datetime
import hashlib
import re
import unicodedata

# ----------------------------- #
# ⚙️ Cấu hình PostgreSQL
# ----------------------------- #
DB_CONFIG = {
    "dbname": "nckh_2025",
    "user": "postgres",
    "password": "qal03092004",
    "host": "localhost",
    "port": 5432
}

# ----------------------------- #
# 🧠 Kiểm tra kết nối CSDL
# ----------------------------- #
def test_db_connection():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        conn.close()
        print(" Kết nối PostgreSQL thành công!")
    except Exception as e:
        print(" Lỗi kết nối PostgreSQL:", e)
        exit(1)

test_db_connection()

mapping = {
    1: [ 
        "backend", "back-end", "spring boot", "java developer", "java engineer", "java core",
        "backend nodejs", "backend nestjs", "expressjs", "laravel", "symfony", "codeigniter",
        ".net", "asp.net", "c#", "golang", "api", "python developer", "django", "flask",
        "ruby", "rails", "server-side", "microservice", "restful api", "backend engineer",
        "lập trình viên backend", "lập trình backend", "lập trình viên java",
        "lập trình viên php", "lập trình viên .net", "lập trình viên c#", 
        "lập trình viên golang", "lập trình viên python", "lập trình viên api"
    ],
    2: [ 
        "frontend", "front-end", "react", "vue", "vuejs", "angular", "javascript", "typescript",
        "nextjs", "nuxtjs", "html", "css", "sass", "frontend engineer", "web developer",
        "ui developer", "frontend developer",
        "lập trình viên frontend", "lập trình viên front-end", "lập trình web", 
        "lập trình viên reactjs", "lập trình viên angular", "lập trình viên vuejs"
    ],
    3: [ 
        "fullstack", "full-stack", "mern", "mean", "lamp", "fullstack engineer",
        "frontend & backend", "reactjs; php", "reactjs, nodejs", "java + reactjs",
        "react + spring boot", "fullstack developer",
        "lập trình viên fullstack", "lập trình viên full stack", "kỹ sư fullstack"
    ],
    4 : [ 
        "mobile", "android", "ios", "flutter", "react native", "swift", "kotlin",
        "objective-c", "mobile developer", "mobile engineer", "xamarin",
        "lập trình viên mobile", "lập trình viên android", "lập trình viên ios",
        "lập trình viên flutter", "kỹ sư di động"
    ],
    5 : [ 
        "tester", "qa", "qc", "test engineer", "automation", "manual tester",
        "automation tester", "qa engineer", "software tester", "test lead",
        "quality assurance", "selenium", "test automation", "cypress", "postman",
        "kiểm thử", "kỹ sư kiểm thử", "nhân viên kiểm thử phần mềm", "kiểm thử tự động",
        "kiểm thử viên", "kiểm thử thủ công", "chuyên viên qa qc"
    ],
    6 : [ 
        "ai", "machine learning", "data engineer", "data analyst", "data scientist", "ml",
        "deep learning", "nlp", "computer vision", "data visualization", "bi engineer",
        "big data", "data warehouse", "etl", "pytorch", "tensorflow",
        "kỹ sư dữ liệu", "phân tích dữ liệu", "khoa học dữ liệu", "trí tuệ nhân tạo",
        "học máy", "học sâu", "xử lý ngôn ngữ tự nhiên", "thị giác máy tính"
    ],
    7 : [ 
        "devops", "system", "network", "dba", "database administrator", "infrastructure",
        "cloud", "aws", "azure", "gcp", "system engineer", "linux", "sysadmin",
        "it support", "helpdesk", "network engineer", "operations", "ci/cd", "docker", "kubernetes",
        "kỹ sư hệ thống", "kỹ sư mạng", "quản trị hệ thống", "quản trị mạng",
        "chuyên viên hạ tầng", "chuyên viên it", "hỗ trợ kỹ thuật", "kỹ sư devops",
        "quản trị cơ sở dữ liệu", "chuyên viên cloud"
    ],
    8 : [ 
        "designer", "design", "ui", "ux", "ui/ux", "ui-ux", "graphic", "animator", "multimedia",
        "3d","2d", "product designer", "interaction designer", "visual designer", "illustrator",
        "motion", "video editor", "game artist", "uiux designer","artist"
        "thiết kế", "đồ họa", "giao diện", "trải nghiệm người dùng",
        "thiết kế sản phẩm", "họa sĩ", "thiết kế web","nghệ sĩ 3d"
    ],
    9 : [ 
        "business analyst", "ba", "product owner", "product manager", "project manager","manager"
        "scrum master", "product executive", "product specialist", "product coordinator",
        "product operations", "po", "pm", "project coordinator", "product marketing",
        "chuyên viên phân tích nghiệp vụ", "chủ sản phẩm", "trưởng phòng sản phẩm",
        "quản lý dự án", "quản lý sản phẩm", "trưởng nhóm dự án", "chuyên viên sản phẩm"
    ],
    10 : [ 
        "sales", "presales", "consultant", "support", "customer support",
        "technical support", "account manager", "solution engineer", "implementation specialist",
        "kinh doanh", "bán hàng", "tư vấn", "triển khai", "chăm sóc khách hàng",
        "hỗ trợ kỹ thuật", "chuyên viên triển khai", "chuyên viên tư vấn giải pháp"
    ],
    11 : [ 
        "security", "cyber security", "pentest", "penetration tester", "information security",
        "infosec", "network security", "security engineer", "soc", "siem", "vulnerability",
        "compliance", "security analyst",
        "an ninh mạng", "bảo mật thông tin", "chuyên viên bảo mật", "kỹ sư an toàn thông tin",
        "kiểm thử xâm nhập", "chuyên viên an toàn thông tin","attt","bảo mật"
    ],
    12 : [ 
        "embedded", "iot", "firmware", "microcontroller", "c/c++", "stm32", "hardware",
        "r&d engineer", "electronics", "robotics", "control engineer", "mechatronics",
        "nhúng", "thiết bị nhúng", "internet vạn vật", "kỹ sư iot", "kỹ sư điện tử",
        "kỹ sư điều khiển","cơ điện tử","lập trình nhúng"
    ],
    13 : [ 
        "game", "unity", "unreal", "game",
        "game tester", "level designer", "game producer", "game programmer",
        "phát triển game", "lập trình game", "thiết kế game", "kiểm thử game",
        "làm game", "kỹ sư game"
    ],
    15 : ["blockchain","web3", "crypto"]
}

def normalize_text(text: str) -> str:
    """Chuyển về chữ thường, giữ lại tiếng Việt và loại bỏ ký tự đặc biệt."""
    if not text:
        return ""
    
    # Chuyển về chữ thường
    text = text.lower()
    
    # Chuẩn hóa unicode (giữ lại dấu tiếng Việt)
    text = unicodedata.normalize("NFC", text)
    
    # Thay thế các ký tự đặc biệt không cần thiết bằng khoảng trắng
    # Giữ lại các ký tự: chữ cái, số, dấu cách, dấu #+-. và chữ cái tiếng Việt
    text = re.sub(r"[^a-z0-9\s#\+\-\.àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", " ", text)
    
    # Chuẩn hóa khoảng trắng
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def get_segment_id(title: str, mapping: dict) -> int:
    """Phân tích title và trả về id_itis tương ứng. Trả về 14 nếu không tìm thấy."""
    normalized_title = normalize_text(title)
    
    # Debug: in ra title đã chuẩn hóa để kiểm tra
    # print(f"Title: {title} -> Normalized: {normalized_title}")
    
    for seg_id, keywords in mapping.items():
        for keyword in keywords:
            normalized_keyword = normalize_text(keyword)
            # Tìm từ khóa như một từ hoàn chỉnh (tránh trường hợp "java" khớp với "javascript")
            if re.search(r'\b' + re.escape(normalized_keyword) + r'\b', normalized_title):
                # print(f"  → Khớp: '{keyword}' -> Segment {seg_id}")
                return seg_id
    
    return 14

# ----------------------------- #
# 🌐 Crawl dữ liệu TopCV
# ----------------------------- #
url = "https://www.topcv.vn/tim-viec-lam-cong-nghe-thong-tin-cr257"
headers = {
    "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
}

def parse_salary(salary_text):
    """Tách min – max lương (nếu có)"""
    if not salary_text or "Thỏa thuận" in salary_text:
        return None, None
    try:
        salary_text = salary_text.replace("triệu", "").replace("đ", "").replace(",", ".").strip()
        parts = salary_text.split("-")
        if len(parts) == 2:
            return float(parts[0]), float(parts[1])
        elif len(parts) == 1:
            return float(parts[0]), float(parts[0])
    except:
        pass
    return None, None

all_jobs = []
crawl_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

for page in range(55,61):
    params = {"page": page}
    res = requests.get(url, headers=headers, params=params)

    if res.status_code != 200:
        print(f" Lỗi khi tải trang {page}: {res.status_code}")
        continue

    soup = BeautifulSoup(res.text, "html.parser")
    jobs = soup.select("div.job-item-search-result")
    print(f" Trang {page}: tìm thấy {len(jobs)} job")

    for job in jobs:
        title_tag = job.select_one("h3.title")
        company_tag = job.select_one("a.company")
        address_tag = job.select_one("span.city-text")
        salary_tag = job.select_one("label.title-salary")
        exp_tag = job.select_one("label.exp>span")

        title = title_tag.get_text(strip=True) if title_tag else ""
        company = company_tag.get_text(strip=True) if company_tag else ""
        location = address_tag.get_text(strip=True) if address_tag else ""
        salary_text = salary_tag.get_text(strip=True) if salary_tag else ""
        exp = exp_tag.get_text(strip=True) if exp_tag else ""
        source_url = company_tag["href"] if company_tag and company_tag.has_attr("href") else ""

        salary_min, salary_max = parse_salary(salary_text)
        id_itis = get_segment_id(title, mapping) or 0  # Gán 0 nếu không xác định

        # ⚙️ Sinh unique_hash để tránh trùng lặp
        unique_str = f"{title}-{company}-{location}"
        unique_hash = hashlib.sha256(unique_str.encode("utf-8")).hexdigest()

        all_jobs.append({
            "title": title,
            "company": company,
            "location": location,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "exp": exp,
            "source_url": source_url,
            "crawled_at": crawl_time,
            "unique_hash": unique_hash,
            "id_itis": id_itis
        })

print(f" Tổng số job crawl được: {len(all_jobs)}")

def save_to_db(jobs):
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Tạo bảng nếu chưa có
    cur.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id SERIAL PRIMARY KEY,
            title TEXT,
            company TEXT,
            location TEXT,
            salary_min NUMERIC,
            salary_max NUMERIC,
            exp TEXT,
            source_url TEXT,
            crawled_at TIMESTAMP,
            unique_hash TEXT UNIQUE,
            id_itis INT
        );
    """)
    conn.commit()

    inserted, skipped = 0, 0
    for job in jobs:
        try:
            cur.execute("""
                INSERT INTO jobs (title, company, location, salary_min, salary_max, exp, source_url, crawled_at, unique_hash, id_itis)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (unique_hash)
                DO UPDATE SET
                    salary_min = EXCLUDED.salary_min,
                    salary_max = EXCLUDED.salary_max,
                    exp = EXCLUDED.exp,
                    crawled_at = EXCLUDED.crawled_at,
                    id_itis = EXCLUDED.id_itis;
            """, (
                job["title"], job["company"], job["location"],
                job["salary_min"], job["salary_max"], job["exp"],
                job["source_url"], job["crawled_at"],
                job["unique_hash"], job["id_itis"]
            ))
            inserted += 1
        except Exception as e:
            skipped += 1
            conn.rollback()
            print(f" Bỏ qua 1 bản ghi: {e}")

    conn.commit()
    cur.close()
    conn.close()
    print(f" Đã lưu {inserted} job (bỏ qua {skipped})")

save_to_db(all_jobs)

#!/usr/bin/python
# coding=utf-8
import sqlite3
from flask import Flask, render_template, jsonify, request, send_from_directory
import warnings
import os
import base64
import uuid
import threading
import time
import re
from datetime import datetime
from collections import deque

from llava_function import parse_llava_output
from yolo_function import detect_objects

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

# 配置上传文件夹
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 视频流地址（默认值，用户可在前端页面修改）
VIDEO_STREAM_URL = ""

# 全局状态
login_name = None
violation_records = {}
analysis_running = {}
analysis_queues = {}

# ===== 辅助函数：从文件名提取时间 =====
def extract_time_from_filename(filename):
    """从snapshot_YYYYMMDD_HHMMSS.jpg格式的文件名中提取时间"""
    try:
        # 使用正则表达式匹配时间部分
        match = re.search(r'snapshot_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})', filename)
        if match:
            year, month, day, hour, minute, second = match.groups()
            # 转换为datetime对象以便格式化
            dt = datetime(
                int(year), int(month), int(day),
                int(hour), int(minute), int(second)
            )
            # 格式化为"HH:MM:SS"
            return dt.strftime("%H:%M:%S")
    except Exception as e:
        print(f"解析文件名时间失败: {e}")
    return datetime.now().strftime("%H:%M:%S")  # 默认返回当前时间

# ===== 页面路由 =====
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stream')
def stream_page():
    stream_url = (VIDEO_STREAM_URL + "/video") if VIDEO_STREAM_URL else ""
    return render_template("live_stream.html", stream_url=stream_url)

@app.route('/model_predict')
def model_predict():
    stream_url = (VIDEO_STREAM_URL + "/video") if VIDEO_STREAM_URL else ""
    return render_template("model_predict.html", stream_url=stream_url)

@app.route('/changping_vis')
def changping_vis():
    return render_template("changping_vis.html")

@app.route('/video_analysis')
def video_analysis():
    return render_template("video_analysis.html")

# ===== 用户系统 =====
# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
@app.route('/check_login')
def check_login():
    return jsonify({'username': login_name, 'login': login_name is not None})

@app.route('/register/<name>/<password>')
def register(name, password):
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'user_info.db'))
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS user(name TEXT, password TEXT);")
    cursor.execute("INSERT INTO user (name, password) VALUES (?, ?)", (name, password))
    conn.commit()
    return jsonify({'info': '用户注册成功！', 'status': 'ok'})

@app.route('/login/<name>/<password>')
def login(name, password):
    global login_name
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'user_info.db'))
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM user WHERE name=? AND password=?", (name, password))
    if cursor.fetchone():
        login_name = name
        return jsonify({'info': f'{name} 用户登录成功！', 'status': 'ok'})
    else:
        return jsonify({'info': '当前用户不存在！', 'status': 'error'})

@app.route('/logout')
def logout():
    global login_name
    old_user = login_name
    login_name = None
    return jsonify({
        'info': f'{old_user} 用户已退出登录' if old_user else '当前无用户登录',
        'status': 'ok' if old_user else 'warning',
        'logout': True
    })

# ===== 上传截图并缓存到分析队列 =====
# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
@app.route('/upload_snapshot', methods=['POST'])
def upload_snapshot():
    try:
        data_url = request.json.get('image_data', '')
        session_id = request.args.get('session_id', None)

        if not session_id:
            return jsonify({'status': 'error', 'message': '缺少 session_id'}), 400
        if not data_url.startswith('data:image/jpeg;base64,'):
            return jsonify({'status': 'error', 'message': '无效的图像数据'}), 400

        # 保存图像
        base64_str = data_url.split(',')[1]
        image_data = base64.b64decode(base64_str)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshot_{timestamp}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        with open(filepath, 'wb') as f:
            f.write(image_data)

        print(f"📸 已保存截图: {filepath}")

        # 将图片加入分析队列
        if session_id not in analysis_queues:
            analysis_queues[session_id] = deque()
        analysis_queues[session_id].append(filepath)

        return jsonify({'status': 'success', 'saved_path': f'/static/uploads/{filename}'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

# ===== 启动分析会话 =====
@app.route('/start_live_session')
def start_live_session():
    session_id = str(uuid.uuid4())
    violation_records[session_id] = []
    analysis_queues[session_id] = deque()
    analysis_running[session_id] = True
    print(f"🟢 启动实时识别会话: {session_id}")

    thread = threading.Thread(target=analyze_loop, args=(session_id,))
    thread.start()

    return jsonify({'status': 'success', 'session_id': session_id})

# ===== 分析线程从队列中取帧分析 =====
# AI辅助生成：DeepSeek-R1-0528, 2025-11-03
def analyze_loop(session_id):
    print(f"🧠 分析线程启动: {session_id}")
    while analysis_running.get(session_id, False):
        queue = analysis_queues.get(session_id, deque())
        if not queue:
            time.sleep(0.1)
            continue

        frame_path = queue.popleft()
        if not os.path.exists(frame_path):
            continue

        try:
            llava_label, llava_think = parse_llava_output(frame_path)
            print(llava_label)
            print(llava_think)
            yolo_labels, yolo_boxes = detect_objects(frame_path)
            print(yolo_labels)

            result_type = "无文明行为"
            has_violation = False

            if llava_label or yolo_labels:
                has_violation = True
                if llava_label and llava_label in yolo_labels:
                    result_type = "双模型监测结果一致"
                else:
                    result_type = "人工复核"

                # 从文件名提取时间
                filename = os.path.basename(frame_path)
                capture_time = extract_time_from_filename(filename)

                violation_records[session_id].append({
                    'timestamp': capture_time,  # 使用从文件名提取的时间
                    'frame_path': f"/static/uploads/{filename}",
                    'llava_label': llava_label,
                    'llava_think': llava_think,
                    'yolo_labels': yolo_labels,
                    'yolo_boxes': yolo_boxes,
                    'result_type': result_type,
                    'needs_review': result_type == "人工复核",
                    'review_result': ""
                })

                print(f"🚨 检测到违规: {llava_label or yolo_labels}, 时间: {capture_time}")

        except Exception as e:
            print(f"❌ 分析失败: {e}")

        time.sleep(0.1)  # 控制频率

# ===== 获取识别记录 =====
@app.route('/get_violations/<session_id>')
def get_violations(session_id):
    records = violation_records.get(session_id, [])
    # 添加调试信息
    print(f"📊 返回会话 {session_id} 的 {len(records)} 条记录")
    return jsonify({'status': 'success', 'violations': records})

# ===== 访问上传文件 =====
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# ===== 提交复核结果 =====
@app.route('/submit_review', methods=['POST'])
def submit_review():
    try:
        data = request.json
        session_id = data.get("session_id")
        timestamp = data.get("timestamp")
        review_result = data.get("review_result")

        if not session_id or not timestamp:
            return jsonify({'status': 'error', 'message': '参数缺失'}), 400

        records = violation_records.get(session_id, [])
        for record in records:
            if record['timestamp'] == timestamp:
                record['review_result'] = review_result
                return jsonify({'status': 'success', 'message': '复核结果已保存'})

        return jsonify({'status': 'error', 'message': '未找到对应记录'}), 404
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
    
# ===== 启动 Flask =====
if __name__ == "__main__":
    print(f"\n🌟 Flask 应用已启动")
    print(f"🔗 访问地址: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(host='127.0.0.1', port=5000, debug=True)

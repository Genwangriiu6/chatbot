from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import requests
import time

app = Flask(__name__)
CORS(app)  # 跨域配置，解决前端调用问题

# --------------------------
# 1. 数据库初始化（医疗知识库）
# --------------------------
def init_db():
    conn = sqlite3.connect('medical.db')
    c = conn.cursor()
    # 创建疾病知识库表
    c.execute('''
        CREATE TABLE IF NOT EXISTS diseases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            symptoms TEXT,
            suggestion TEXT,
            risk_level TEXT
        )
    ''')
    # 插入示例数据
    sample_data = [
        ("感冒", "发热、咳嗽、流鼻涕、乏力", "多喝水，注意休息，体温超过38.5℃建议就医", "低"),
        ("急性肠胃炎", "腹痛、腹泻、呕吐、恶心", "清淡饮食，补充电解质，严重脱水请立即就医", "中"),
        ("高血压急症", "剧烈头痛、呕吐、视物模糊、血压骤升", "立即卧床休息，拨打120，避免活动", "高")
    ]
    c.executemany('INSERT OR IGNORE INTO diseases (name, symptoms, suggestion, risk_level) VALUES (?, ?, ?, ?)', sample_data)
    conn.commit()
    conn.close()

init_db()

# --------------------------
# 2. NLP引擎：意图识别 + 槽位填充（调用Ollama）
# --------------------------
OLLAMA_API = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3:8b"

def call_ollama(prompt):
    """调用本地Ollama模型"""
    try:
        response = requests.post(OLLAMA_API, json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }, timeout=10)
        return response.json().get("response", "")
    except Exception as e:
        print(f"模型调用失败: {e}")
        return None

def intent_recognition(user_input):
    """意图识别：判断用户意图是咨询症状、查询疾病还是紧急求助"""
    prompt = f"""
    你是一个医疗对话系统的意图识别器，用户输入: {user_input}
    请只返回一个意图类型，可选值：
    - symptom_consult（用户描述症状，咨询可能疾病）
    - disease_query（用户询问已知疾病的信息）
    - emergency（用户描述紧急症状，需风险评估）
    - unknown（无法识别意图）
    仅返回关键词，不要额外解释
    """
    intent = call_ollama(prompt)
    return intent.strip() if intent else "unknown"

def slot_filling(user_input, intent):
    """槽位填充：提取关键信息，如症状、疾病名称、用户情况"""
    if intent == "symptom_consult":
        prompt = f"""
        从用户输入中提取所有症状，用逗号分隔，用户输入: {user_input}
        仅返回症状列表，不要其他内容
        """
        symptoms = call_ollama(prompt)
        return {"symptoms": symptoms.strip() if symptoms else ""}
    elif intent == "disease_query":
        prompt = f"""
        从用户输入中提取疾病名称，用户输入: {user_input}
        仅返回疾病名称，不要其他内容
        """
        disease = call_ollama(prompt)
        return {"disease": disease.strip() if disease else ""}
    return {}

# --------------------------
# 3. 知识库检索 + 风险评估
# --------------------------
def query_knowledge(symptoms=None, disease=None):
    """从医疗知识库中检索匹配信息"""
    conn = sqlite3.connect('medical.db')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    if disease:
        c.execute('SELECT * FROM diseases WHERE name LIKE ?', (f'%{disease}%',))
    elif symptoms:
        # 简单匹配症状关键词
        c.execute('SELECT * FROM diseases WHERE symptoms LIKE ?', (f'%{symptoms}%',))
    result = [dict(row) for row in c.fetchall()]
    conn.close()
    return result

def risk_assessment(risk_level):
    """根据风险等级生成评估提示"""
    if risk_level == "高":
        return "⚠️ 高风险提示：您描述的症状可能属于急症，请立即停止活动，拨打120或前往最近的急诊就医！"
    elif risk_level == "中":
        return "⚠️ 中风险提示：建议您尽快前往医院就诊，避免延误病情。"
    else:
        return "ℹ️ 低风险提示：您的症状多为常见轻症，可先居家护理观察，若加重请及时就医。"

# --------------------------
# 4. API网关：对话管理接口
# --------------------------
@app.route('/api/chat', methods=['POST'])
def chat():
    start_time = time.time()
    data = request.get_json()
    user_input = data.get("message", "").strip()
    if not user_input:
        return jsonify({"reply": "请输入您的问题，我将为您提供医疗咨询服务。"}), 400

    # 步骤1：意图识别
    intent = intent_recognition(user_input)
    print(f"识别意图: {intent}")

    # 步骤2：槽位填充
    slots = slot_filling(user_input, intent)
    print(f"提取槽位: {slots}")

    # 步骤3：知识库检索
    knowledge = []
    if intent == "symptom_consult" and "symptoms" in slots:
        knowledge = query_knowledge(symptoms=slots["symptoms"])
    elif intent == "disease_query" and "disease" in slots:
        knowledge = query_knowledge(disease=slots["disease"])

    # 步骤4：风险评估
    risk_tip = ""
    if knowledge:
        risk_tip = risk_assessment(knowledge[0]["risk_level"])

    # 步骤5：生成回复（结合知识库+模型）
    prompt = f"""
    你是一个医疗咨询助手，根据以下信息回答用户问题：
    用户输入: {user_input}
    知识库信息: {knowledge}
    风险提示: {risk_tip}
    请用通俗易懂的语言回复用户，不要给出诊断结论，只提供建议和风险提示。
    """
    model_reply = call_ollama(prompt) or "抱歉，当前模型服务繁忙，请稍后再试。"

    end_time = time.time()
    print(f"对话处理耗时: {end_time - start_time:.2f}s")

    return jsonify({
        "intent": intent,
        "slots": slots,
        "knowledge": knowledge,
        "risk_tip": risk_tip,
        "reply": model_reply
    })

@app.route('/')
def index():
    return "医疗咨询对话机器人后端服务已启动！请访问前端页面使用。"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
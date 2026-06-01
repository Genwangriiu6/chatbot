from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import requests
import time

app = Flask(__name__)
CORS(app)

# --------------------------
# 0. 数据加载工具函数
# --------------------------
def load_diseases_from_file(filename='diseases.txt'):
    """从文件加载疾病数据，格式：id|名称|描述|建议|风险等级"""
    diseases = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('|')
                if len(parts) == 5:
                    diseases.append(tuple(parts))
    except FileNotFoundError:
        print(f"警告：{filename} 未找到，使用空疾病库。")
    return diseases

def load_symptoms_from_file(filename='symptoms.txt'):
    """加载症状列表，格式：id|名称"""
    symptoms = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('|')
                if len(parts) == 2:
                    symptoms.append(tuple(parts))
    except FileNotFoundError:
        print(f"警告：{filename} 未找到。")
    return symptoms

def load_relations_from_file(filename='disease_symptom.txt'):
    """加载疾病-症状关联，格式：disease_id|symptom_id|weight"""
    relations = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('|')
                if len(parts) == 3:
                    relations.append(tuple(int(p) for p in parts))
    except FileNotFoundError:
        print(f"警告：{filename} 未找到。")
    return relations

def load_synonyms_from_file(filename='symptom_synonyms.txt'):
    """加载同义词映射，格式：口语词=标准词"""
    synonyms = {}
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                synonyms[key.strip()] = value.strip()
    except FileNotFoundError:
        print(f"警告：{filename} 未找到。")
    return synonyms

# --------------------------
# 1. 数据库初始化
# --------------------------
def init_db():
    conn = sqlite3.connect('medical.db')
    c = conn.cursor()

    c.execute('''CREATE TABLE IF NOT EXISTS diseases (
        id INTEGER PRIMARY KEY,
        name TEXT UNIQUE,
        description TEXT,
        suggestion TEXT,
        risk_level TEXT
    )''')

    c.execute('''CREATE TABLE IF NOT EXISTS symptoms (
        id INTEGER PRIMARY KEY,
        name TEXT UNIQUE
    )''')

    c.execute('''CREATE TABLE IF NOT EXISTS disease_symptom (
        disease_id INTEGER,
        symptom_id INTEGER,
        weight INTEGER DEFAULT 1,
        PRIMARY KEY (disease_id, symptom_id),
        FOREIGN KEY (disease_id) REFERENCES diseases(id),
        FOREIGN KEY (symptom_id) REFERENCES symptoms(id)
    )''')

    # 导入疾病数据
    diseases = load_diseases_from_file()
    if diseases:
        c.executemany('INSERT OR IGNORE INTO diseases VALUES (?,?,?,?,?)', diseases)

    # 导入症状数据
    symptoms = load_symptoms_from_file()
    if symptoms:
        c.executemany('INSERT OR IGNORE INTO symptoms VALUES (?,?)', symptoms)

    # 导入关联数据
    relations = load_relations_from_file()
    if relations:
        c.executemany('INSERT OR IGNORE INTO disease_symptom VALUES (?,?,?)', relations)

    conn.commit()
    conn.close()

init_db()

# --------------------------
# 2. 同义词标准化
# --------------------------
SYMPTOM_SYNONYMS = load_synonyms_from_file()

def normalize_symptoms(raw_text):
    """将症状字符串清洗、分隔并标准化为列表"""
    if not raw_text:
        return []
    # 分隔：中文逗号或英文逗号
    items = [s.strip() for s in raw_text.replace('，', ',').split(',')]
    normalized = []
    for item in items:
        clean = ''.join([c for c in item if '\u4e00' <= c <= '\u9fff'])  # 只保留中文
        if clean:
            standard = SYMPTOM_SYNONYMS.get(clean, clean)
            normalized.append(standard)
    return normalized

# --------------------------
# 3. Ollama 调用
# --------------------------
OLLAMA_API = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3:8b"

def call_ollama(prompt):
    try:
        response = requests.post(OLLAMA_API, json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {          # 新增：限制生成长度
                "num_predict": 200,      # 最多生成 200 个 token
                "temperature": 0.7
            }
        }, timeout=30)  # 从 10 秒改成 30 秒
        return response.json().get("response", "")
    except Exception as e:
        print(f"模型调用失败: {e}")
        return None

def intent_recognition(user_input):
    prompt = f"""你是一个医疗对话系统的意图识别器，用户输入: {user_input}
    只返回一个意图关键词：
    - symptom_consult（描述症状，咨询可能疾病）
    - disease_query（询问已知疾病信息）
    - emergency（紧急症状需风险评估）
    - unknown
    仅返回关键词，不要解释。
    """
    intent = call_ollama(prompt)
    return intent.strip() if intent else "unknown"

def slot_filling(user_input, intent):
    if intent == "symptom_consult":
        prompt = f"""从用户输入中提取所有症状，用中文逗号分隔，用户输入: {user_input}
        仅返回症状列表，不要其他内容。如果症状为空，返回“无”。
        """
        symptoms = call_ollama(prompt)
        return {"symptoms": symptoms.strip() if symptoms else ""}
    elif intent == "disease_query":
        prompt = f"""从用户输入中提取疾病名称，用户输入: {user_input}
        仅返回疾病名称，不要其他内容。
        """
        disease = call_ollama(prompt)
        return {"disease": disease.strip() if disease else ""}
    return {}

# --------------------------
# 4. 知识库检索（多对多匹配）
# --------------------------
def query_knowledge(symptoms_list=None, disease_name=None):
    """根据症状列表或疾病名称查询知识库，症状列表已标准化"""
    conn = sqlite3.connect('medical.db')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    if disease_name:
        c.execute('SELECT * FROM diseases WHERE name LIKE ?', (f'%{disease_name}%',))
        result = [dict(row) for row in c.fetchall()]
        conn.close()
        return result

    if symptoms_list:
        if not symptoms_list:
            conn.close()
            return []
        placeholders = ','.join(['?'] * len(symptoms_list))
        c.execute(f'SELECT id, name FROM symptoms WHERE name IN ({placeholders})', symptoms_list)
        symptom_ids = [row['id'] for row in c.fetchall()]
        if not symptom_ids:
            conn.close()
            return []

        placeholders = ','.join(['?'] * len(symptom_ids))
        c.execute(f'''
            SELECT d.id, d.name, d.description, d.suggestion, d.risk_level,
                   COUNT(ds.symptom_id) as match_count,
                   SUM(ds.weight) as total_weight
            FROM diseases d
            JOIN disease_symptom ds ON d.id = ds.disease_id
            WHERE ds.symptom_id IN ({placeholders})
            GROUP BY d.id
            ORDER BY match_count DESC, total_weight DESC
            LIMIT 5
        ''', symptom_ids)
        result = [dict(row) for row in c.fetchall()]
        conn.close()
        return result

    conn.close()
    return []

def risk_assessment(knowledge_list):
    if not knowledge_list:
        return ""
    risk_order = {"低": 0, "中": 1, "高": 2}
    max_risk = max(knowledge_list, key=lambda x: risk_order.get(x["risk_level"], 0))
    level = max_risk["risk_level"]
    if level == "高":
        return "⚠️ 高风险提示：您的症状可能提示急症，请立即停止活动，拨打120或前往最近的急诊就医！"
    elif level == "中":
        return "⚠️ 中风险提示：建议您尽快前往医院就诊，避免延误病情。"
    else:
        return "ℹ️ 低风险提示：您的症状多为常见轻症，可先居家护理观察，若加重请及时就医。"

# --------------------------
# 5. 会话记忆（累积症状匹配）
# --------------------------
session_symptoms = {}   # {session_id: [标准症状1, 标准症状2, ...]}

def merge_session_symptoms(session_id, new_symptoms_text):
    """将新症状标准化后合并到会话历史，返回去重后的症状列表"""
    if session_id not in session_symptoms:
        session_symptoms[session_id] = []
    current = session_symptoms[session_id]
    normalized = normalize_symptoms(new_symptoms_text)
    for sym in normalized:
        if sym and sym not in current:
            current.append(sym)
    return current

def clear_session(session_id):
    """清除会话记忆"""
    if session_id in session_symptoms:
        del session_symptoms[session_id]

# --------------------------
# 6. API 接口
# --------------------------
@app.route('/api/chat', methods=['POST'])
def chat():
    start_time = time.time()
    data = request.get_json()
    user_input = data.get("message", "").strip()
    session_id = data.get("session_id", "default")

    if not user_input:
        return jsonify({"reply": "请输入您的问题。"}), 400

    # 特殊命令：重置会话
    if user_input.lower() in ["重置对话", "重置", "清除历史"]:
        clear_session(session_id)
        return jsonify({
            "reply": "会话已重置，您可以重新描述症状。",
            "intent": "unknown",
            "slots": {},
            "knowledge": [],
            "risk_tip": ""
        })

    # 步骤1：意图识别
    intent = intent_recognition(user_input)
    print(f"意图: {intent}")

    # 步骤2：槽位填充
    slots = slot_filling(user_input, intent)
    print(f"槽位: {slots}")

    # 步骤3：知识库检索（若为症状咨询，则累积历史症状）
    knowledge = []
    if intent == "symptom_consult" and "symptoms" in slots:
        # 合并历史症状
        all_symptoms = merge_session_symptoms(session_id, slots["symptoms"])
        print(f"累积症状: {all_symptoms}")
        knowledge = query_knowledge(symptoms_list=all_symptoms)
    elif intent == "disease_query" and "disease" in slots:
        knowledge = query_knowledge(disease_name=slots["disease"])

    # 步骤4：风险评估
    risk_tip = risk_assessment(knowledge)

    # 步骤5：生成回复
    if knowledge:
        kb_text = "\n".join([
            f"- {k['name']}（{k['description']}），建议：{k['suggestion']}（风险：{k['risk_level']}）"
            for k in knowledge[:3]
        ])
    else:
        kb_text = "未在知识库中找到高度匹配的疾病，请仅提供一般性健康建议。"

    prompt = f"""你是一个医疗咨询助手，只能提供健康科普和就医建议，不能给出诊断或药物处方。
    根据以下信息回答用户问题：
    用户输入: {user_input}
    知识库匹配结果（最近似）:
    {kb_text}
    风险提示: {risk_tip}
    请用通俗易懂的语言回复，并强调“本内容仅为科普，不能替代医生诊断，如症状严重请立即就医”。
    """
    model_reply = call_ollama(prompt) or "抱歉，模型服务繁忙，请稍后再试。"

    elapsed = time.time() - start_time
    print(f"耗时: {elapsed:.2f}s")

    return jsonify({
        "intent": intent,
        "slots": slots,
        "knowledge": knowledge,
        "risk_tip": risk_tip,
        "reply": model_reply
    })

@app.route('/')
def index():
    return "医疗咨询对话机器人后端已启动，请使用前端页面访问。"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
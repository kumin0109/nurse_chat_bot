import json
import os
import time
import pandas as pd
import numpy as np
from numpy import dot, linalg
from openai import OpenAI
import random

# ==================== 환경 변수 및 OpenAI 초기화 ====================
OPENAI_API_KEY = os.environ['OPENAI_API_KEY']
client = OpenAI(api_key=OPENAI_API_KEY)

EXCEL_PATH = "/opt/data/nursing_data.xlsx"
quiz_data = None

_embedding_cache = {}

# ==================== 세션 저장/로드 ====================
def load_user_state(user_id):
    filename = f"/tmp/nursing_{user_id}.txt"
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"problem_id": None, "category": None}

def save_user_state(user_id, state):
    filename = f"/tmp/nursing_{user_id}.txt"
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
    except Exception:
        pass

def clear_user_state(user_id):
    filename = f"/tmp/nursing_{user_id}.txt"
    try:
        if os.path.exists(filename):
            os.remove(filename)
    except Exception:
        pass

# ==================== 텍스트 임베딩 ====================
def get_embedding(text):
    response = client.embeddings.create(input=text, model='text-embedding-3-large')
    return response.data[0].embedding

def safe_get_embedding(text, max_len=2000):
    if not text:
        text = " "
    if len(text) > max_len:
        text = text[:max_len]
    return get_embedding(text)

# ==================== 코사인 유사도 ====================
def cos_sim(A, B):
    return dot(A, B) / (linalg.norm(A) * linalg.norm(B))

# ==================== 엑셀 데이터 로드 ====================
def load_quiz_data():
    global quiz_data
    if quiz_data is not None:
        return quiz_data
    try:
        xls = pd.ExcelFile(EXCEL_PATH)
        data_dict = {sheet: pd.read_excel(EXCEL_PATH, sheet_name=sheet) for sheet in xls.sheet_names}
        all_problems = []
        for sheet, df in data_dict.items():
            for idx, row in df.iterrows():
                pid = f"{sheet}_{idx}"
                standard_answer = row.get("모범답변", row.get("표준답변", "")) or ""
                all_problems.append({
                    "id": pid,
                    "sheet": sheet,
                    "situation": row.get("상황", "") or "",
                    "question": row.get("질의", row.get("문제", "")) or "",
                    "standard_answer": standard_answer,
                    "embedding": None
                })
        quiz_data = (data_dict, xls.sheet_names, all_problems)
        return quiz_data
    except Exception as e:
        print(f"엑셀 로드 오류: {e}")
        return {}, [], []

# ==================== 문제 추출 ====================
def get_random_problem(all_problems, category=None):
    try:
        if category and category != "전체":
            filtered = [p for p in all_problems if p["sheet"] == category]
            return random.choice(filtered) if filtered else None
        return random.choice(all_problems)
    except Exception as e:
        print(f"문제 추출 오류: {e}")
        return None

# ==================== 답변 유사도 계산 ====================
def calculate_similarity(user_answer, problem):
    try:
        pid = problem["id"]
        emb = _embedding_cache.get(pid)
        if emb is None:
            if not problem.get("embedding"):
                problem["embedding"] = safe_get_embedding(problem["standard_answer"])
            emb = np.array(problem["embedding"])
            _embedding_cache[pid] = emb
        user_embedding = np.array(safe_get_embedding(user_answer))
        return cos_sim(user_embedding, emb)
    except Exception as e:
        print(f"유사도 계산 오류: {e}")
        return 0.5

# ==================== GPT 평가 프롬프트 생성 ====================
def create_evaluation_prompt(user_answer, problem, similarity):
    return f"""
너는 간호 교육 평가위원이다. 아래 학생 답변을 간단히 평가해라.

[출력 형식]
피드백: 학생 답변에 대한 짧은 총평 (2~3문장)

장점:
- 1~2개 bullet point

단점:
- 1~2개 bullet point

점수:
- 0~100점 사이 정수 1개

개선 답변:
- 학생 답변을 간단히 보완한 예시 (짧게)

[상황]
{problem['situation']}

[질문]
{problem['question']}

[표준답변]
{problem['standard_answer']}

[학생 답변]
{user_answer}

[유사도 점수]
{similarity:.2f}
    """

# ==================== GPT 응답 생성 ====================
def generate_evaluation(prompt):
    try:
        result = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "너는 간호 교육 전문가이며 평가위원이다."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=400
        )
        return result.choices[0].message.content
    except Exception as e:
        print(f"GPT 응답 생성 오류: {e}")
        return "죄송합니다. 채점 중 오류가 발생했습니다."

# ==================== (추가) 카카오 안전 문자열 정제 ====================
def sanitize_for_kakao(text: str) -> str:
    """
    Kakao simpleText에서 문제가 될 수 있는 문자들을 안전하게 정제합니다.
    - CR/LF 정규화
    - 유니코드 Line/Paragraph Separator 제거
    - NULL 등 제어문자 제거
    - 따옴표/역슬래시로 인한 JSON 파싱 이슈 예방
    - 선행/후행 공백 제거
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    # 개행 정규화
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 유니코드 분리자 치환
    text = text.replace("\u2028", "\n").replace("\u2029", "\n")

    # NULL 등 제어문자 제거
    text = text.replace("\x00", "").replace("\x1e", "").replace("\x1f", "")

    # 따옴표/역슬래시 처리
    text = text.replace('"', '"')      # 쌍따옴표 → 안전 문자
    text = text.replace("'", "'")      # 홑따옴표 → 안전 문자
    text = text.replace("\\", "\\u005C")  # 역슬래시를 유니코드 표기로

    # 지나치게 긴 연속 공백/개행 축소(선택적: 원문 보존 위해 최소화)
    # text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()

# ==================== 카카오톡 응답 생성 ====================
def make_kakao_response(answer_text, quick_replies=None, chunk_size=500):
    # --- 추가: 본문/퀵리플라이 문자열 정제 ---
    safe_text = sanitize_for_kakao(answer_text)

    # 청크 분할
    chunks = [safe_text[i:i+chunk_size] for i in range(0, len(safe_text), chunk_size)] or [""]
    outputs = [{"simpleText": {"text": c}} for c in chunks]

    # 퀵리플라이 정제
    safe_quick_replies = []
    for qr in (quick_replies or []):
        safe_quick_replies.append({
            "action": qr.get("action", "message"),
            "label": sanitize_for_kakao(qr.get("label", "")),
            "messageText": sanitize_for_kakao(qr.get("messageText", ""))
        })

    response = {
        "version": "2.0",
        "template": {
            "outputs": outputs,
            "quickReplies": safe_quick_replies
        }
    }
    print(f"생성된 응답: {json.dumps(response, ensure_ascii=False)}")
    return response

# ==================== 타임아웃 가드 응답 ====================
def timeover_response():
    return make_kakao_response(
        "응답 준비 중입니다. 다음 문제로 이동하시겠습니까?",
        quick_replies=[
            {"action": "message", "label": "다음 문제", "messageText": "다음 문제"},
            {"action": "message", "label": "카테고리 변경", "messageText": "카테고리 변경"},
        ]
    )

# ==================== Lambda 메인 핸들러 ====================
def lambda_handler(event, context):
    RESP_BUDGET_SEC = 5.0
    start = time.time()

    try:
        print(f"받은 이벤트: {json.dumps(event, ensure_ascii=False)}")
        
        if 'body' in event and event['body']:
            body = json.loads(event['body'])
            user_id = body.get("userRequest", {}).get("user", {}).get("id", "test_user")
            user_msg = body.get("userRequest", {}).get("utterance", "시작")
        else:
            user_id = event.get("userRequest", {}).get("user", {}).get("id", "test_user")
            user_msg = event.get("userRequest", {}).get("utterance", "시작")

        raw = user_msg or "시작"
        txt = " ".join(raw.strip().split())
        txt_lower = txt.lower()
        print(f"사용자 ID: {user_id}, 메시지(정규화): {txt}")

        if txt_lower in ["시작하기", "시작", "start"]:
            quick_reply = make_kakao_response("⏳ 데이터를 준비 중입니다. 잠시만 기다려주세요!")
            load_quiz_data()
            data_dict, sheet_names, _ = load_quiz_data()
            quick_replies = [{"label": "전체", "action": "message", "messageText": "전체"}] + [
                {"label": sheet, "action": "message", "messageText": sheet} for sheet in list(sheet_names)
            ]
            return make_kakao_response("✅ 문제를 풀 카테고리를 선택해주세요!", quick_replies=quick_replies)

        data_dict, sheet_names, all_problems = load_quiz_data()
        if not data_dict:
            return make_kakao_response("데이터 로드 실패")

        state = load_user_state(user_id)
        current_category = state.get("category")
        current_problem_id = state.get("problem_id")

        # 카테고리 변경 처리 추가
        if "카테고리 변경" in txt:
            state = {"category": None, "problem_id": None}
            save_user_state(user_id, state)
            quick_replies = [{"label": "전체", "action": "message", "messageText": "전체"}] + [
                {"label": sheet, "action": "message", "messageText": sheet} for sheet in list(sheet_names)
            ]
            return make_kakao_response("✅ 문제를 풀 카테고리를 선택해주세요!", quick_replies=quick_replies)

        wants_next = ("다음 문제" in txt) or ("다음 문제 풀기" in txt) or (txt_lower == "next")

        if wants_next:
            problem = get_random_problem(all_problems, current_category)
            if not problem:
                return make_kakao_response("⚠️ 문제를 찾을 수 없습니다.")
            state["problem_id"] = problem["id"]
            save_user_state(user_id, state)

            answer_text = (
                f"🎯 새로운 문제입니다!\n\n"
                f"📍 부서: {problem['sheet']}\n"
                f"📋 상황: {problem['situation']}\n"
                f"❓ 질문: {problem['question']}\n"
                f"💡 답변을 입력해주세요!"
            )
            return make_kakao_response(
                answer_text,
                quick_replies=[
                    {"label": "다음 문제", "action": "message", "messageText": "다음 문제"},
                    {"label": "카테고리 변경", "action": "message", "messageText": "카테고리 변경"}
                ]
            )

        if txt in (["전체"] + list(sheet_names)):
            # ✅ 상태 업데이트
            state["category"] = txt
            state["problem_id"] = None  # 일단 None으로 초기화
            
            problem = get_random_problem(all_problems, txt)
            if not problem:
                save_user_state(user_id, state)  # 실패해도 카테고리는 저장
                return make_kakao_response("⚠️ 해당 카테고리에서 문제를 찾을 수 없습니다.")

            # 문제 찾기 성공 시에만 problem_id 설정
            state["problem_id"] = problem["id"]
            
            # ✅ 디버깅 로그 추가
            print(f"🔍 카테고리 선택 후 state: {state}")
            print(f"🔍 선택된 문제 ID: {problem['id']}")
            
            # 반드시 상태 저장
            save_user_state(user_id, state)
            
            # ✅ 저장 후 재확인
            saved_state = load_user_state(user_id)
            print(f"🔍 저장 후 재로드한 state: {saved_state}")

            answer_text = (
                f"🎯 새로운 문제입니다!\n\n"
                f"📍 부서: {problem['sheet']}\n"
                f"📋 상황: {problem['situation']}\n"
                f"❓ 질문: {problem['question']}\n"
                f"💡 답변을 입력해주세요!"
            )
            return make_kakao_response(
                answer_text,
                quick_replies=[
                    {"label": "다음 문제", "action": "message", "messageText": "다음 문제"},
                    {"label": "카테고리 변경", "action": "message", "messageText": "카테고리 변경"}
                ]
            )

        if current_problem_id:
            # ✅ 디버깅 로그 추가
            print(f"🔍 채점 시작 - current_problem_id: {current_problem_id}")
            print(f"🔍 현재 state: {state}")
            
            problem = next((p for p in all_problems if p["id"] == current_problem_id), None)
            if not problem:
                print(f"🔍 문제를 찾을 수 없음 - ID: {current_problem_id}")
                clear_user_state(user_id)
                return make_kakao_response("⚠️ 문제 상태를 찾을 수 없습니다. '시작하기'를 눌러 새 문제를 받아주세요.")
            
            print(f"🔍 채점할 문제 찾음: {problem['id']}")

            similarity = calculate_similarity(txt, problem)
            evaluation_prompt = create_evaluation_prompt(txt, problem, similarity)
            gpt_feedback = generate_evaluation(evaluation_prompt)

            answer_text = (
                f"📊 채점 결과:\n\n{gpt_feedback}\n\n"
                f"🔄 다음 문제를 풀고 싶으면 '다음 문제' 버튼을 눌러주세요!"
            )

            state["problem_id"] = None
            save_user_state(user_id, state)

            return make_kakao_response(
                answer_text,
                quick_replies=[
                    {"label": "다음 문제", "action": "message", "messageText": "다음 문제"},
                    {"label": "카테고리 변경", "action": "message", "messageText": "카테고리 변경"}
                ]
            )

        return make_kakao_response(
            "⚠️ 알 수 없는 명령어입니다.\n'시작하기' 또는 '다음 문제'를 입력해 주세요.",
            quick_replies=[
                {"action": "message", "label": "시작하기", "messageText": "시작하기"},
                {"action": "message", "label": "다음 문제", "messageText": "다음 문제"},
                {"action": "message", "label": "카테고리 변경", "messageText": "카테고리 변경"},
            ]
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            if 'user_id' in locals():
                clear_user_state(user_id)
        except:
            pass
        return make_kakao_response(f"오류 발생: {str(e)[:100]}...")
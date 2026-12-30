# 파일 위치: _models/CS_m/rag_qa_test.py
import json
import requests
import re
import sys
from pathlib import Path

# ── [프로젝트 전역 경로 자동 등록] ──────────────────────────────────────────
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")

if str(root_path) not in sys.path:
    sys.path.append(str(root_path))
if str(current_path.parent) not in sys.path:
    sys.path.append(str(current_path.parent))

from _models.CS_m.rag_engine_rank_bm25 import CSCorpusSearcher 

OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "cs-bot"

def generate_cs_recommend_answer(user_message, estimated_intent="일반 문의"):
    print("\n============================================================")
    print(f"📥 [슬랙 API 수신] 유저 원문: '{user_message}'")
    
    # 1. 통합된 이커머스 JIRA CSV 기반 RAG 엔진 가동
    searcher = CSCorpusSearcher()
    context_data, matched_meta = searcher.search_similar_answer(user_message, estimated_intent=estimated_intent)
    
    # [이중 방어선] 외계어 차단 및 unknown 격리
    is_fallback_triggered = "[안내 가이드라인]" in context_data or estimated_intent == "unknown"
    
    if is_fallback_triggered:
        print("🛡️ [외계어/장난방어선 발동] 유효하지 않은 질문 흐름 차단. 표준 안내문 배출.")
        return ("안녕하세요, 통합 고객센터 AI 상담원입니다.\n\n"
                "입력하신 내용으로는 정확한 안내가 어렵습니다.\n"
                "문의 사항을 다시 한번 입력해 주시면 신속하게 도움을 드리겠습니다.")

    # 🎯 [100% 무결점 스키마 기반 구조화 프롬프트]
    # 페르소나, 예외 규칙, 수동 팁 주석을 전면 삭제했습니다.
    # 오직 기계적인 JSON 스키마 규격만 던져 소형 모델이 질문을 베끼거나 사족을 달 틈을 주지 않습니다.
    rag_prompt = f"""Analyze the user's inquiry and provide a response in a strict JSON object format.

[Context from Database]
{context_data}

[User Inquiry]
"{user_message}"

[Output Schema Format]
{{
  "empathy_and_apology": "고객의 상황에 깊이 공감하고 정중하게 사과하는 한국어 첫인사 문장",
  "solution_guidance": "고객이 해당 문제를 스스로 해결할 수 있도록 마이페이지(My Page) 또는 적절한 메뉴 경로 기반의 구체적인 대안 방법을 제시하는 한국어 안내 문장"
}}
Output only the pure JSON block. Do not include any other text."""

    payload = {
        "model": MODEL_NAME, 
        "prompt": rag_prompt, 
        "stream": False,
        "format": "json",            # 🌟 Ollama 내장 JSON Mode 강제 가동
        "options": { 
            "temperature": 0.0,       # 완벽한 결정론적 고정
            "num_predict": 250 
        }
    }
    
    try:
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=30)
        if response.status_code == 200:
            raw_reply = response.json().get("response", "").strip()
            
            # JSON 데이터 역직렬화 및 가공
            parsed_json = json.loads(raw_reply)
            
            # 스키마에서 공감문과 해결책을 각각 안전하게 추출
            apology = parsed_json.get("empathy_and_apology", "죄송합니다 고객님. 이용에 불편을 드려 대단히 죄송합니다.").strip()
            solution = parsed_json.get("solution_guidance", "마이페이지(My Page)에서 관련 내역을 확인해 주시거나 고객센터로 접수해 주시면 신속히 처리해 드리겠습니다.").strip()
            
            # 🚨 [하이브리드 자동 합성 사출] 
            # 사람이 수동으로 자를 필요 없이, 스키마 블록이 알아서 이쁘게 여러 줄 줄바꿈 문장으로 합성합니다.
            perfect_answer = f"{apology}\n\n{solution}"
            
            # 사후 대괄호 기호 스크러빙 청소
            perfect_answer = perfect_answer.replace('"', '')
            perfect_answer = re.sub(r"\[.*?\]", "고객센터", perfect_answer)
            
            print("\n🤖 [JSON 구조화 스키마 통과 최종 배출 추천 답변]")
            print(perfect_answer)
            print("============================================================")
            return perfect_answer
            
    except Exception as e:
        print(f"🚨 파이프라인 구조화 연동 예외 발생: {e}")
        return "죄송합니다, 잠시 후 다시 문의해 주세요."

if __name__ == "__main__":
    generate_cs_recommend_answer(
        user_message="회사 지출 증빙해야 해서 그런데 지난주 결제 건에 대한 지출증빙용 영수증이랑 세금계산서 출력 링크 좀 열어주세요.",
        estimated_intent="check_invoice"
    )

# 파일 위치: _models/CS_m/rag_ollama.py
import sys
import json
import time
import requests
import re
import numpy as np
import pandas as pd
from pathlib import Path

current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from _models.jira_m.jira_classifier import get_embeddings_batch

CS_KB_PATH = root_path / "_data" / "processing_03_after" / "CS_a" / "cs_knowledge_base.csv"
OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "gemma2:2b"

session = requests.Session()
CS_KB_DF = pd.read_csv(CS_KB_PATH, encoding="utf-8-sig").dropna(subset=["intent", "response_ko"])
KB_TEXT_VECS = get_embeddings_batch(CS_KB_DF["text"].astype(str).tolist())

def _extract_manuals_fast(user_message: str, intents: list, q_vec: np.ndarray) -> str:
    """의도별 최고 유사도 매뉴얼 본문 자동 추출"""
    manuals = []
    for intent in intents:
        idx_list = CS_KB_DF.index[CS_KB_DF["intent"] == intent].tolist()
        if not idx_list:
            continue
        sub_vecs = KB_TEXT_VECS[idx_list]
        best_local_idx = int(np.argmax(sub_vecs @ q_vec))
        ko_resp = str(CS_KB_DF.iloc[idx_list[best_local_idx]]["response_ko"])
        manuals.append(f"- {ko_resp[:500]}")
    return "\n".join(manuals)

def _safe_extract_answer(raw_text: str) -> str:
    """JSON 파싱 실패 또는 토큰 잘림 시에도 본문을 안전하게 복구"""
    try:
        parsed = json.loads(raw_text)
        return str(parsed.get("answer", "")).strip()
    except json.JSONDecodeError:
        # JSON이 중간에 잘렸거나 내부 따옴표가 깨진 경우 정규식으로 answer 값 추출
        match = re.search(r'"answer"\s*:\s*"(.*)', raw_text, re.DOTALL)
        if match:
            extracted = match.group(1)
            # 끝에 남은 불완전한 따옴표나 중괄호 정리
            extracted = re.sub(r'"\s*\}\s*$', '', extracted).strip()
            return extracted
        return ""

def generate_cs_recommend_answer(user_message: str, estimated_intent: str = "일반 문의") -> str:
    print("\n============================================================")
    print(f"📥 [슬랙 API 수신] 유저 원문: '{user_message}' | 분류된 의도: '{estimated_intent}'")

    if not estimated_intent or estimated_intent == "unknown":
        return "안녕하세요, 고객센터입니다.\n\n입력하신 내용으로는 정확한 안내가 어렵습니다. 문의 사항을 구체적으로 다시 말씀해 주시면 도와드리겠습니다."

    intents = [i.strip() for i in str(estimated_intent).split(",") if i.strip()]
    q_vec = get_embeddings_batch([user_message.strip()])[0]
    combined_manuals = _extract_manuals_fast(user_message, intents, q_vec)

    prompt = f"""당신은 온라인 쇼핑몰 고객센터 상담원입니다.
아래 [참고 안내]의 해결 방법을 바탕으로 [고객 문의]의 모든 요청에 답변하세요.

[작성 원칙]
- 반드시 "안녕하세요, 고객님."으로 시작하고, 되묻는 질문이나 이모티콘, 마크다운 기호(*, #)를 쓰지 마세요.
- 답변 본문 안에 큰따옴표(") 대신 작은따옴표(')를 사용하세요.
- [참고 안내]에 주어나 목적어가 생략되어 어색한 부분(예: '에서 확인', '로 이동')이 있다면 문맥에 맞는 자연스러운 한국어(예: '웹사이트에서 확인', '해당 메뉴로 이동')로 스스로 다듬어 작성하세요.
- 반드시 아래 JSON 형식으로만 출력하세요: {{"answer": "최종 상담원 답변"}}

[참고 안내]
{combined_manuals}

[고객 문의]
"{user_message}"

JSON 출력:"""

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            res = session.post(
                OLLAMA_GENERATE_URL,
                json={
                    "model": LLM_MODEL,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "keep_alive": "1m",  # 매번 모델을 내리지 않고 1분간 RAM에 유지하여 속도 및 안정성 향상
                    "options": {
                        "temperature": 0.1,
                        "repeat_penalty": 1.15,
                        "num_predict": 800  # 복합 문의 답변이 잘리지 않도록 400 -> 800으로 확장
                    }
                },
                timeout=90
            )
            res.raise_for_status()
            raw_json = res.json().get("response", "").strip()
            final_answer = _safe_extract_answer(raw_json)

            if not final_answer:
                raise ValueError(f"빈 응답 또는 파싱 불가: {raw_json[:100]}")

            final_answer = re.sub(r"\s+", " ", final_answer).replace("?", ".").strip()

            print("\n🤖 [최종 추천 답변]")
            print(final_answer)
            print("============================================================")
            return final_answer

        except Exception as e:
            print(f"⚠️ [시도 {attempt + 1}/{max_retries + 1}] 예외 발생: {e}")
            if attempt < max_retries:
                time.sleep(1.5)
            else:
                print("🚨 최종 폴백 응답 반환")
                return "일시적인 오류가 발생했습니다. 잠시 후 다시 문의해 주세요."

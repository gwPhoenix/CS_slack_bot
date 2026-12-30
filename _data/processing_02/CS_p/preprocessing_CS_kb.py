# 파일 위치: _data/clean_cs_kb.py
import re
import json
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
CS_KB_PATH = root_path / "_data" / "processing_03_after" / "CS_a" / "cs_knowledge_base.csv"

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "gemma2:2b"

# ⚠️ CSV의 한국어 질문 컬럼명이 다르면 이 변수명만 맞춰주세요 (예: "text", "text_ko")
QUESTION_COL = "text"

session = requests.Session()
df = pd.read_csv(CS_KB_PATH, encoding="utf-8-sig")

def _ask_ollama_clean(prompt: str, fallback_text: str) -> str:
    """수동 규칙 없이 Ollama가 스스로 문맥을 파악해 교정하는 공통 엔진"""
    try:
        res = session.post(
            OLLAMA_GENERATE_URL,
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "keep_alive": "2m",
                "options": {"temperature": 0.1, "num_predict": 400}
            },
            timeout=45
        )
        res.raise_for_status()
        parsed = json.loads(res.json().get("response", "{}"))
        cleaned = str(parsed.get("cleaned_text", "")).strip()
        return cleaned if cleaned else fallback_text
    except Exception:
        return fallback_text

# ── [1단계] 답변 매뉴얼(response_ko) 100% AI 자동 교정 ─────────────────────────
def auto_clean_manual(row) -> str:
    raw_resp = str(row.get("response_ko", "")).strip()
    intent = str(row.get("intent", "")).strip()
    if not raw_resp or raw_resp == "nan":
        return ""

    # 마크다운 기호 및 빈 괄호 등 최소한의 포맷 노이즈만 제거
    base_text = re.sub(r"\*\*|\(\)|\[\]", "", raw_resp).strip()

    prompt = f"""당신은 한국어 쇼핑몰 CS 매뉴얼 감수자입니다.
아래 [원본 매뉴얼]은 영문을 기계 번역하여 직역투 용어나 주어가 빠진 어색한 문장이 섞여 있습니다.
[의도(Intent)]에 맞는 자연스럽고 정중한 한국어 고객센터 안내 문장으로 완전히 다듬어 주세요.

- 이미 자연스러운 부분은 유지하고, 어색한 번역투나 생략된 주어/목적어만 스스로 보완하세요.
- 반드시 JSON 형식으로만 출력: {{"cleaned_text": "교정된 매뉴얼"}}

[의도(Intent)]: {intent}
[원본 매뉴얼]: "{base_text}"
"""
    return _ask_ollama_clean(prompt, base_text)

# ── [2단계] 고객 질문(QUESTION_COL) 100% AI 자동 교정 ──────────────────────────
def auto_clean_question(row) -> str:
    raw_q = str(row.get(QUESTION_COL, "")).strip()
    intent = str(row.get("intent", "")).strip()
    ref_ans = str(row.get("response_ko", ""))[:200]
    if not raw_q or raw_q == "nan":
        return raw_q

    prompt = f"""당신은 한국어 쇼핑몰 고객센터 데이터셋 감수자입니다.
아래 [원본 질문]은 기계 번역으로 인해 비문이나 오역이 섞여 있습니다.
[의도(Intent)]와 [참고 매뉴얼]의 문맥을 파악하여, 실제 한국인 고객이 채팅창에 입력할 법한 자연스러운 한국어 질문으로 교정하세요.

- 원래 질문에 포함된 주문번호(예: 123456)나 복합 문의 개수는 그대로 유지하세요.
- 이미 자연스러운 한국어라면 억지로 바꾸지 말고 그대로 두세요.
- 반드시 JSON 형식으로만 출력: {{"cleaned_text": "교정된 질문"}}

[의도(Intent)]: {intent}
[참고 매뉴얼]: {ref_ans}
[원본 질문]: "{raw_q}"
"""
    return _ask_ollama_clean(prompt, raw_q)

# 백업 생성 후 자동 실행
df["response_ko_backup"] = df["response_ko"]
df[f"{QUESTION_COL}_backup"] = df[QUESTION_COL]

tqdm.pandas(desc="1️⃣ 매뉴얼(response_ko) AI 자동 교정")
df["response_ko"] = df.progress_apply(auto_clean_manual, axis=1)

tqdm.pandas(desc="2️⃣ 고객질문(text) AI 자동 교정")
df[QUESTION_COL] = df.progress_apply(auto_clean_question, axis=1)

df.to_csv(CS_KB_PATH, index=False, encoding="utf-8-sig")
print(f"\n🎉 [100% AI 자동 정제 완료] 총 {len(df)}행 저장 완료: {CS_KB_PATH}")

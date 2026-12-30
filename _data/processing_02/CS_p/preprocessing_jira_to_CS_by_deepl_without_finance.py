# 파일 위치: _data/build_cs_kb.py
import os
import re
import sys
import deepl
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

# ── [1] 프로젝트 루트 경로 및 DeepL 클라이언트 초기화 ────────────────────────
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

load_dotenv(root_path / ".env")
DEEPL_API_KEY = os.getenv("DEEPL_API_KEY")
if not DEEPL_API_KEY:
    raise ValueError(".env 파일에 DEEPL_API_KEY가 설정되어 있는지 확인하세요.")

client = deepl.DeepLClient(DEEPL_API_KEY)

# 회원님의 공통 전처리 모듈 임포트 (경로가 다르면 파일 위치에 맞게 확인)
from _data.processing_02.core_clean import remove_raw, remove_post_normalized_duplicates

RAW_DATA_PATH = root_path / "_data" / "processing_01_before" / "jira_b" / "jira 티켓 분류용 데이터셋.csv"
OUTPUT_CS_PATH = root_path / "_data" / "processing_03_after" / "CS_a" / "cs_knowledge_base.csv"
OUTPUT_CS_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── [2] 원본 로드 및 공통 중복 제거 ──────────────────────────────────────────
df = pd.read_csv(RAW_DATA_PATH, encoding="utf-8-sig").dropna(subset=["instruction", "intent", "response"])
df = remove_raw(df, text_col="instruction", intent_col="intent")

# ── [3] 비쇼핑몰(은행/금융/인출/우편리베이트/티켓예매) 상황 사전 필터링 ──────
non_ecommerce_pattern = (
    r"financial institution|bank|withdrawal|checking account|rebate|"
    r"designated address|ticket|event is canceled|rescheduled date"
)
before_cnt = len(df)
df = df[
    ~df["instruction"].str.contains(non_ecommerce_pattern, case=False, na=False) &
    ~df["response"].str.contains(non_ecommerce_pattern, case=False, na=False)
].copy()
print(f"🧹 비쇼핑몰 노이즈 제거 완료: {before_cnt}행 ➡️ {len(df)}행")

# ── [4] 영문 플레이스홀더({{...}}) 일괄 제거 및 최종 중복 압축 ───────────────
def strip_placeholders(text: str) -> str:
    cleaned = re.sub(r"#?\{\{.*?\}\}", "", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()

df["text"] = df["instruction"].apply(strip_placeholders)
df["clean_response"] = df["response"].apply(strip_placeholders)
df = remove_post_normalized_duplicates(df, norm_text_col="text", intent_col="intent")

# 인텐트별 가장 상세한 순수 이커머스 모범 답변 상위 3개씩 선별
df["resp_len"] = df["clean_response"].str.len()
cs_kb_df = (
    df.sort_values(by="resp_len", ascending=False)
    .groupby("intent", group_keys=False)
    .head(3)[["text", "intent", "clean_response"]]
    .rename(columns={"clean_response": "response"})
    .reset_index(drop=True)
)

# ── [5] DeepL API 고품질 한국어 번역 실행 (영어 보존 + 한국어 추가) ──────────
def translate_with_deepl(en_text: str) -> str:
    try:
        translated = client.translate_text(en_text, source_lang="EN", target_lang="KO")
        return translated.text.strip()
    except Exception as e:
        print(f"⚠️ DeepL 번역 예외: {e}")
        return ""

tqdm.pandas(desc="🌐 순수 이커머스 한국어 매뉴얼 구축중")
cs_kb_df["response_ko"] = cs_kb_df["response"].progress_apply(translate_with_deepl)

cs_kb_df.to_csv(OUTPUT_CS_PATH, index=False, encoding="utf-8-sig")
print(f"\n✅ 순수 이커머스 영어(response) + 한국어(response_ko) 재가공 완료! ({len(cs_kb_df)}행) ➡️ {OUTPUT_CS_PATH}")

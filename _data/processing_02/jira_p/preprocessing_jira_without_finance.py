"""
Jira 문의 분류용 전처리 (RAG 벡터 DB 구축용 경량화 버전)

하는 일
  1) 텍스트 정규화: 유니코드/공백/따옴표 정리, 소문자화, {{플레이스홀더}} -> <토큰>
  2) 비쇼핑몰(은행/금융/인출/티켓 등) 노이즈 필터링 + 중복 제거 + 라벨 충돌 행 제거
  3) intent -> 담당 부서(department) / 중요도(priority) 매핑 추가
  4) jira_clean.csv 단일 마스터 파일 저장 및 기존 벡터 캐시(.npy) 자동 초기화
"""

import sys
from pathlib import Path

current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")

target_clean_dir = root_path / "_data" / "processing_02"
if str(target_clean_dir) not in sys.path:
    sys.path.append(str(target_clean_dir))

import argparse
import re
import unicodedata
import numpy as np
import pandas as pd

from core_clean import remove_raw, remove_post_normalized_duplicates

# ── 전역 설정 상수 ─────────────────────────────────────────────────
DEFAULT_INPUT_PATH = root_path / "_data" / "processing_01_before" / "jira_b" / "jira 티켓 분류용 데이터셋.csv"
DEFAULT_OUT_DIR = root_path / "_data" / "processing_03_after" / "jira_a"
EMBED_CACHE_PATH = root_path / "_models" / "jira_m" / "jira_bge_m3_embeddings.npy"

TICKET_MAP = {
    # [주문 관련]
    "cancel_order": ("ORDER_CS", "MEDIUM"),
    "change_order": ("ORDER_CS", "LOW"),
    "place_order": ("ORDER_CS", "LOW"),

    # [물류/배송 관련]
    "track_order": ("LOGISTICS_CS", "LOW"),
    "change_shipping_address": ("LOGISTICS_CS", "LOW"),
    "set_up_shipping_address": ("LOGISTICS_CS", "LOW"),
    "delivery_options": ("LOGISTICS_CS", "LOW"),
    "delivery_period": ("LOGISTICS_CS", "LOW"),

    # [환불 관련]
    "check_refund_policy": ("REFUND_CS", "LOW"),
    "get_refund": ("REFUND_CS", "MEDIUM"),
    "track_refund": ("REFUND_CS", "MEDIUM"),

    # [결제내역/영수증/취소수수료 관련]
    "check_cancellation_fee": ("BILLING_CS", "LOW"),
    "check_invoice": ("BILLING_CS", "LOW"),
    "get_invoice": ("BILLING_CS", "LOW"),

    # [결제 관련]
    "check_payment_methods": ("PAYMENT_OPS", "LOW"),
    "payment_issue": ("PAYMENT_OPS", "HIGH"),

    # [계정 및 보안 관련]
    "create_account": ("ACCOUNT_OPS", "LOW"),
    "delete_account": ("ACCOUNT_OPS", "MEDIUM"),
    "edit_account": ("ACCOUNT_OPS", "LOW"),
    "recover_password": ("SECURITY_OPS", "MEDIUM"),
    "registration_problems": ("ACCOUNT_OPS", "MEDIUM"),
    "switch_account": ("ACCOUNT_OPS", "LOW"),

    # [클레임/리뷰/일반상담/구독 관련]
    "complaint": ("ESCALATION_CS", "HIGH"),
    "review": ("CX_OPS", "LOW"),
    "contact_customer_service": ("GENERAL_CS", "LOW"),
    "contact_human_agent": ("GENERAL_CS", "MEDIUM"),
    "newsletter_subscription": ("MARKETING_OPS", "LOW"),
}
FALLBACK_ROUTING = ("GENERAL_CS", "MEDIUM")

INTENT_TO_DEPT = {k: v[0] for k, v in TICKET_MAP.items()}
INTENT_TO_PRIORITY = {k: v[1] for k, v in TICKET_MAP.items()}

REPORT: list[str] = []


def log(msg: str = "") -> None:
    print(msg)
    REPORT.append(msg)


# ---------------------------------------------------------------------
# 텍스트 정규화
# ---------------------------------------------------------------------
PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
BROKEN_PLACEHOLDER_RE = re.compile(r"\{\{[^}]*$")

REAL_VALUE_RULES = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), " <email_address> "),
    (re.compile(r"\+?\d[\d\- ]{8,}\d"), " <phone_number> "),
    (re.compile(r"#?\b\d{5,}\b"), " <order_number> "),
]


def _placeholder_to_tag(m: re.Match) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", m.group(1)).strip("_").lower()
    return f" <{name}> "


def normalize_ticket_text(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""

    t = unicodedata.normalize("NFKC", str(value))
    t = t.replace("\u200b", "").replace("\ufeff", "")
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')

    t = PLACEHOLDER_RE.sub(_placeholder_to_tag, t)
    t = BROKEN_PLACEHOLDER_RE.sub(" <slot> ", t)

    for pattern, token in REAL_VALUE_RULES:
        t = pattern.sub(token, t)

    return re.sub(r"\s+", " ", t).strip().lower()


# ---------------------------------------------------------------------
# 메인 데이터 처리 함수
# ---------------------------------------------------------------------
def preprocess(input_path: Path, keep_response: bool = False) -> pd.DataFrame:
    df = pd.read_csv(input_path, encoding="utf-8-sig")

    need = {"instruction", "category", "intent", "flags"}
    if need - set(df.columns):
        raise ValueError(f"필수 컬럼 누락: {sorted(need - set(df.columns))}")

    n0 = len(df)
    log(f"[입력] {input_path} / {n0:,}행")

    df["category"] = df["category"].astype(str).str.strip().str.upper()
    df["intent"] = df["intent"].astype(str).str.strip().str.lower()
    df["flags"] = df["flags"].fillna("").astype(str)
    df["raw_instruction"] = df["instruction"].astype(str)

    # 1단계: 원본 단순 중복 및 라벨 충돌 제거
    df = remove_raw(df, text_col="raw_instruction", intent_col="intent")

    # 2단계: 비쇼핑몰(은행/금융/인출/우편리베이트/티켓예매) 노이즈 필터링
    non_ecommerce_pattern = (
        r"financial institution|bank|withdrawal|checking account|rebate|"
        r"designated address|ticket|event is canceled|rescheduled date"
    )
    before_filter = len(df)
    cond = ~df["raw_instruction"].str.contains(non_ecommerce_pattern, case=False, na=False)
    if "response" in df.columns:
        cond = cond & ~df["response"].str.contains(non_ecommerce_pattern, case=False, na=False)
    df = df[cond].copy()
    log(f"[정리] 비쇼핑몰(금융/은행 등) 노이즈 제거: {before_filter:,} ->>> {len(df):,}행")

    # 3단계: 텍스트 정규화 및 빈 문장/라벨 충돌/최종 중복 제거
    df["text"] = df["raw_instruction"].map(normalize_ticket_text)

    empty = (df["text"] == "") | df["text"].isna()
    df = df[~empty]
    log(f"[정리] 빈 문장 제거: {int(empty.sum())}행")

    n_intent = df.groupby("text")["intent"].transform("nunique")
    df = df[n_intent == 1]
    log(f"[정리] 같은 문장에 다른 intent: {int((n_intent > 1).sum())}행 제거")

    after_clean = len(df)
    df = remove_post_normalized_duplicates(df, norm_text_col="text", intent_col="intent")
    log(f"[정리] 중복 제거: {after_clean:,} ->>> {len(df):,} (총 {n0 - len(df):,}행 감소)")

    # 4단계: 담당 부서 및 중요도 매핑
    routing = df["intent"].map(lambda x: TICKET_MAP.get(x, FALLBACK_ROUTING))
    df["department"] = [r[0] for r in routing]
    df["priority"] = [r[1] for r in routing]

    # 5단계: 메타 컬럼 생성 (train/val/test 분할 제거)
    df["has_flag_Z"] = df["flags"].str.contains("Z")
    df = df.reset_index(drop=True)
    df.insert(0, "ticket_id", [f"JIRA-{i + 1:05d}" for i in range(len(df))])

    log(f"[분포] category {df['category'].nunique()}종 / intent {df['intent'].nunique()}종 / "
        f"department {df['department'].nunique()}종")

    cols = ["ticket_id", "text", "raw_instruction", "category", "intent",
            "department", "priority", "flags", "has_flag_Z"]
    if keep_response and "response" in df.columns:
        cols.append("response")
    return df[cols]


# ---------------------------------------------------------------------
# 단일 마스터 파일 저장 및 캐시 초기화
# ---------------------------------------------------------------------
def save(df: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    master_file = out / "jira_clean.csv"
    df.to_csv(master_file, index=False, encoding="utf-8-sig")
    log(f"\n[저장 완료] {master_file} (총 {len(df):,}행)")

    report_file = out / "jira_preprocess_report.txt"
    report_file.write_text("\n".join(REPORT), encoding="utf-8-sig")

    if EMBED_CACHE_PATH.exists():
        EMBED_CACHE_PATH.unlink()
        print(f"🗑️ [캐시 초기화] 기존 벡터 캐시({EMBED_CACHE_PATH.name})를 삭제했습니다.")


def main():
    parser = argparse.ArgumentParser(description="Jira 문의 분류용 전처리 스크립트")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="입력 원본 CSV 경로")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="출력 폴더 경로")
    parser.add_argument("--keep-response", action="store_true", help="response 컬럼 유지 여부")
    args = parser.parse_args()

    df_clean = preprocess(args.input, keep_response=args.keep_response)
    save(df_clean, args.out)


if __name__ == "__main__":
    main()

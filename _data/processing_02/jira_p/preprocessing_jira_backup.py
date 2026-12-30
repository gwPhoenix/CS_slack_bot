"""
Jira 문의 분류용 전처리 (데이터셋 02)

하는 일
  1) 텍스트 정규화: 유니코드/공백/따옴표 정리, 소문자화, {{플레이스홀더}} -> <토큰>
  2) 중복 제거 (정규화한 문장 기준) + 같은 문장에 다른 라벨이 붙은 행 제거
  3) intent -> 담당 부서(department) / 중요도(priority) 매핑 추가
  4) intent 별 층화 분할 (train 80 / validation 10 / test 10)  ※ 중복을 먼저 제거하므로 누수 없음

출력 (--out 폴더, 기본 processed_jira)
  - train.csv / validation.csv / test.csv   classify_jira.py (BM25) 입력
  - jira_clean.csv                          jira_classifier.py (TF-IDF+LR) 입력 (split 컬럼 포함)
  - jira_preprocess_report.txt              처리 결과 요약

실행 예
  python preprocess_jira.py --input Jira_티켓_분류용_데이터셋.csv

다른 코드에서 쓰기 (학습 때와 추론 때 같은 정규화를 쓰기 위함)
  from preprocess_jira import normalize_ticket_text, INTENT_TO_DEPT, INTENT_TO_PRIORITY

필요 패키지: pandas, numpy
"""


# ── 다른 파이썬 함수 임포트용 ────────────────────────────────────────────────
import sys
from pathlib import Path
    
# 내 파일 위치에서 위로 거슬러 올라가 'slack_bot_workspace'라는 이름의 최상위 폴더 위치를 자동으로 찾습니다.
current_path = Path(__file__).resolve()
### 현재 파일의 경로 가져오기
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
### 최상위 디렉터리 찾을때까지 반복해서 root_path로 저장

# 찾아낸 최상위 폴더 하위의 'processing_02' 폴더 주소를 탐색 경로(sys.path)에 자동으로 명시
target_clean_dir = root_path / "_data" / "processing_02"
if str(target_clean_dir) not in sys.path:
    sys.path.append(str(target_clean_dir))
    ### 시스템 경로에 클린 디렉토리가 있는지 체크해서 없으면 추가


# ── 표준 라이브러리 ────────────────────────────────────────────────
import argparse       # 터미널 실행 시 옵션(--input, --out 등)을 파싱하기 위한 모듈????????????????????????????????
import re             # 정규표현식(플레이스홀더, 이메일/전화번호 패턴 치환) 처리용
import unicodedata    # 전각/반각 등 유니코드 문자열 정규화(NFKC)용

# ── 서드파티 라이브러리 ────────────────────────────────────────────
import numpy as np    # 난수 고정 및 배열 연산(층화 분할 셔플링 등)용
import pandas as pd   # CSV 파일 읽기/쓰기 및 데이터프레임 정제·집계용

# ── 전역 설정 상수 ─────────────────────────────────────────────────
SEED = 42  # 실행할 때마다 동일한 train/val/test 분할 결과를 얻기 위한 난수 시드
SPLIT_RATIOS = {"validation": 0.10, "test": 0.10}  # 분할 비율 /  검증 10%, 테스트 10% (나머지 80%는 학습용 train)

# intent(세부 의도) -> (담당 부서, 중요도) 매핑 테이블
# ※ 실제 운영 조직이나 SLA 기준이 바뀌면 이 딕셔너리 값만 수정하면 전체 파이프라인에 반영됨
TICKET_MAP = {
    # [주문 관련]
    "cancel_order": ("ORDER_CS", "MEDIUM"), ### 주문 취소
    "change_order": ("ORDER_CS", "LOW"), ### 주문 변경
    "place_order": ("ORDER_CS", "LOW"), ### 주문관련 문의

    # [물류/배송 관련]
    "track_order": ("LOGISTICS_CS", "LOW"), ### 주문 배송조회
    "change_shipping_address": ("LOGISTICS_CS", "LOW"), ### 배송지 변경
    "set_up_shipping_address": ("LOGISTICS_CS", "LOW"), ### 배송지 등록
    "delivery_options": ("LOGISTICS_CS", "LOW"), ### 배송옵션
    "delivery_period": ("LOGISTICS_CS", "LOW"), ### 배송기간

    # [환불 관련]
    "check_refund_policy": ("REFUND_CS", "LOW"), ### 환불정책
    "get_refund": ("REFUND_CS", "MEDIUM"), ### 환불요청방법
    "track_refund": ("REFUND_CS", "MEDIUM"), ### 환불진행상황

    # [결제내역/영수증/취소수수료 관련]
    "check_cancellation_fee": ("BILLING_CS", "LOW"), ### 수수료 확인
    "check_invoice": ("BILLING_CS", "LOW"), ### 영수증 조회방법
    "get_invoice": ("BILLING_CS", "LOW"), ### 영수증 발급방법

    # [결제 관련]
    "check_payment_methods": ("PAYMENT_OPS", "LOW"), ### 결제수단 확인
    "payment_issue": ("PAYMENT_OPS", "HIGH"), ### 결제 이슈(오류)

    # [계정 및 보안 관련]
    "create_account": ("ACCOUNT_OPS", "LOW"), ### 회원 가입
    "delete_account": ("ACCOUNT_OPS", "MEDIUM"), ### 회원 탈퇴
    "edit_account": ("ACCOUNT_OPS", "LOW"), # 정보 변경
    "recover_password": ("SECURITY_OPS", "MEDIUM"), ### 비밀번호 찾기
    "registration_problems": ("ACCOUNT_OPS", "MEDIUM"), ### 회원 등록 오류
    "switch_account": ("ACCOUNT_OPS", "LOW"), ### 계정 전환 관련

    # [클레임/리뷰/일반상담/구독 관련]
    "complaint": ("ESCALATION_CS", "HIGH"), ### 불만/클레임 / 클레임 대응팀
    "review": ("CX_OPS", "LOW"), ### 리뷰/후기 관련
    "contact_customer_service": ("GENERAL_CS", "LOW"), ### 고객센터 연락처, 운영시간
    "contact_human_agent": ("GENERAL_CS", "MEDIUM"), ### 상담원 연결
    "newsletter_subscription": ("MARKETING_OPS", "LOW"), ### 뉴스레터 구독
}
FALLBACK_ROUTING = ("GENERAL_CS", "MEDIUM")  # 매핑 표에 없는 새로운 intent가 들어올 때 사용할 기본값(예외 분류)

# 외부 분류기/슬랙봇 코드에서 바로 import해 조회하기 쉽도록 부서·중요도 딕셔너리를 각각 분리
INTENT_TO_DEPT = {k: v[0] for k, v in TICKET_MAP.items()} ### 부서만 저장
INTENT_TO_PRIORITY = {k: v[1] for k, v in TICKET_MAP.items()} ### 우선순위만 저장

# 전처리 과정의 요약 로그를 메모리에 쌓아두었다가 마지막에 리포트 파일(.txt)로 저장하기 위한 리스트
REPORT: list[str] = []

# ---------------------------------------------------------------------
# 로그 기록 함수
# ---------------------------------------------------------------------
def log(msg: str = "") -> None:
    """콘솔 화면에 메시지를 출력하는 동시에 리포트 저장용 리스트(REPORT)에도 기록한다."""
    print(msg)
    REPORT.append(msg)


# ---------------------------------------------------------------------
# 텍스트 정규화 (학습 데이터와 슬랙봇 실시간 입력에 반드시 동일한 함수를 사용할 것)
# ---------------------------------------------------------------------

# '{{Order Number}}' 처럼 정상적으로 닫힌 중괄호를 찾는 정규식
PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
### ex) \{\{ / \}\} ▶ {{ }}    \가 문자열 그대로를 의미함
### ex) \s* ▶ 안쪽에 공백이 있어도 되고 없어도 됨
### ex) ([^}]) ▶ } 뺀 모든 글자를 매칭   ^는 부정의 의미    [] 안의 범위를 뜻함
### ex) + ▶ 1개이상 반복
### ex) ? ▶ 최대한 짧게
### ex)  ( ) ▶ 괄호 안에 있는 텍스트는 따로 추출가능



# 잘린 문자열 때문에 닫히지 않은 '{{...' 형태를 찾는 정규식
BROKEN_PLACEHOLDER_RE = re.compile(r"\{\{[^}]*$")
### ex) "주문번호는 {{Order Num"



# 실제 운영 환경에서 고객이 입력한 값(이메일/전화번호/주문번호)을 학습 데이터의 플레이스홀더 토큰과 일치시키는 규칙
# ※ 적용 순서가 중요함: 이메일 안의 숫자나 전화번호가 주문번호 규칙에 먼저 걸리지 않도록 구체적인 패턴부터 치환
REAL_VALUE_RULES = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), " <email_address> "),  
    ### 이메일 주소 패턴 : 영문, 숫자, 밑줄, 마침표(.), 더하기(+), 빼기(-)로 이루어진 아이디 @ 도메인
    (re.compile(r"\+?\d[\d\- ]{8,}\d"), " <phone_number> "),
    ### 국제번호·하이픈·공백 포함 전화번호 패턴 : +82 010-1234-5678
    (re.compile(r"#?\b\d{5,}\b"), " <order_number> "),
    ### 5자리 이상 연속 숫자(주문/송장번호 등) 패턴 : #12345
]



# ---------------------------------------------------------------------
# 태그 변환 함수
# ---------------------------------------------------------------------
### 공백을 포함하여 달라질 수 있는 태그 통일 ex) {{Order Number}}   VS  {{  Order Number  }}
def _placeholder_to_tag(m: re.Match) -> str:
    """매칭된 '{{Order Number}}' 문자열에서 내부 이름만 추출해 '<order_number>' 태그 변환한다."""
    # 영숫자 외의 기호·공백은 밑줄(_)로 변환하고 앞뒤 밑줄 제거 후 소문자로 통일
    name = re.sub(r"[^A-Za-z0-9]+", "_", m.group(1)).strip("_").lower()
    return f" <{name}> "


# ---------------------------------------------------------------------
# 정규화 함수
# ---------------------------------------------------------------------
def normalize_ticket_text(value) -> str:
    """문의 텍스트의 유니코드·따옴표·플레이스홀더·실제 개인정보 값을 일관된 학습/추론용 포맷으로 정규화한다."""
    ### None 또는 판다스 결측치(NaN)인 경우 빈 문자열 반환 / NaN이 실수형 타입으로 인식되어 float로 확인
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""

    t = unicodedata.normalize("NFKC", str(value))
    # 전각 문자/호환 문자를 표준 반각 형태로 통일 (예: ＇ -> ', 전체폭 숫자 -> 일반 숫자)
    ### 맥북 문자같이 띄어서 써지는 것까지 보완해주는 표현식이 NFKC
    t = t.replace("\u200b", "").replace("\ufeff", "")
    # 눈에 보이지 않는 제로폭 공백(​)과 BOM(﻿) 제거
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    # 둥근 따옴표(‘, ’, “, ”)를 일반 ASCII 따옴표(', ")로 통일

    t = PLACEHOLDER_RE.sub(_placeholder_to_tag, t)
    # 1) 데이터셋의 '{{...}}' 플레이스홀더를 '<...>' 토큰으로 치환    
    t = BROKEN_PLACEHOLDER_RE.sub(" <slot> ", t)
    # 2) 끝이 잘린 비정상 '{{...' 패턴은 범용 '<slot>' 토큰으로 치환 / 임시 태그
    
    ### 태그로 마스킹 처리 ex) 010-1234-5678 ▶ <phone_number>
    for pattern, token in REAL_VALUE_RULES:
        t = pattern.sub(token, t)
    # 3) 실제 이메일·전화번호·주문번호가 들어온 경우 대응하는 '<...>' 토큰으로 치환

    # 연속된 공백/줄바꿈을 단일 공백으로 압축하고 앞뒤 공백 제거 후 소문자 변환(최종 보정후 리턴)
    return re.sub(r"\s+", " ", t).strip().lower()

# ---------------------------------------------------------------------
# 데이터 분할 함수 (학습용, 검증용, 평가용)
# ---------------------------------------------------------------------
def split_train_validation_test(df: pd.DataFrame, col: str) -> pd.Series:
    """지정한 컬럼(intent)의 클래스 비율을 유지하면서 train / validation / test로 분할한다."""
    rng = np.random.default_rng(SEED)  # 재현 가능한 무작위 섞기를 위한 난수 생성기(난수 고정)
    split = pd.Series("train", index=df.index)  # 모든 데이터가 우선은 학습용이라고 라벨링

    # 각 intent 그룹별로 인덱스를 무작위로 섞은 뒤 test -> validation 순서로 비율만큼 할당
    for _, idx in df.groupby(col).groups.items(): ### 열단위로 묶어서, 행데이터 처리됨 / 안쓰는 변수는 _처리
        idx = rng.permutation(np.array(idx)) ### 원본 데이터는 그대로 두고 복사본을 만들어 섞기
        n_test = int(round(len(idx) * SPLIT_RATIOS["test"])) ### 태그별로 10% 비율을 테스트용으로 적용하고, 소수점은 반올림
        n_val = int(round(len(idx) * SPLIT_RATIOS["validation"])) ### 태그별로 10% 비율을 검증용으로 적용하고, 소수점은 반올림
        split.loc[idx[:n_test]] = "test" ### 0번 인덱스 ~ 10% 전까지 데이터를 를 테스트용으로 라벨링
        split.loc[idx[n_test:n_test + n_val]] = "validation" ### 테스트 인덱스번호 ~ 테스트 + 검증용 인덱스 전까지 데이터를 를 검증으로 라벨링
    return split


# ---------------------------------------------------------------------
# 메인 데이터 처리 함수
# ---------------------------------------------------------------------
def preprocess(input_path: Path, keep_response: bool) -> pd.DataFrame:
    """원본 CSV를 읽어 정제·중복제거·부서매핑·데이터분할을 수행한 데이터프레임을 반환한다."""
    df = pd.read_csv(input_path, encoding="utf-8-sig")
    # UTF-8 BOM 포함 CSV도 깨짐 없이 읽도록 utf-8-sig 사용

    # 전처리에 반드시 필요한 핵심 컬럼 존재 여부 검증
    need = {"instruction", "category", "intent", "flags"}
    if need - set(df.columns): ### 컬럼이 존재하면, 공집합인 False가 되므로 if조건 Pass
        raise ValueError(f"필수 컬럼 누락: {sorted(need - set(df.columns))}") 
        ### 컬럼이 빠졌다면, 빠진 컬럼 정렬해서 출력

    n0 = len(df)
    log(f"[입력] {input_path} / {n0:,}행")
    ### 전체 행 갯수를 1000단위마다 쉼표처리해서 로그로 남김



    df["category"] = df["category"].astype(str).str.strip().str.upper() ### 대문자로 통일
    df["intent"] = df["intent"].astype(str).str.strip().str.lower() ### 소문자로 통일
    df["flags"] = df["flags"].fillna("").astype(str) ### 빈칸 문자열""로 처리

    # 원문 보존(raw_instruction)용 데이터 생성
    df["raw_instruction"] = df["instruction"].astype(str) 
    ### instruction 열만 보정이 필요한 데이터 열
    ### 새로운 열을 만들어서, 문자열 데이터로 변환(str)

    ### 1단계: 정규화 전 원본 기준 단순 중복 및 원본 라벨 충돌 제거 실행 (core_clean 모듈 호출)
    from core_clean import remove_raw, remove_post_normalized_duplicates
    df = remove_raw(df, text_col="raw_instruction", intent_col="intent")

    df["text"] = df["raw_instruction"].map(normalize_ticket_text)
    ### 정규화 함수 통과시켜서 가공된 텍스트 열 생성

    # 1단계 정리: 정규화 후 내용이 비어버린 행 제거
    empty = (df["text"] == "") | df["text"].isna()
    df = df[~empty]
    log(f"[정리] 빈 문장 제거: {int(empty.sum())}행")

    # 2단계 정리: 동일한 문장인데 서로 다른 intent 라벨이 붙어 혼란을 주는 데이터 통일
    n_intent = df.groupby("text")["intent"].transform("nunique")
    ### 유니크한 분류가 2 이상이면 동일 문의에 다르게 분류되고 있는 것으로 판단
    df = df[n_intent == 1]
    log(f"[정리] 같은 문장에 다른 intent: {int((n_intent > 1).sum())}행 제거")

    # 3단계 정리: 정규화 완료 후 텍스트와 인텐트가 동시에 일치하는 최종 축약본 중복 압축 실행 (core_clean 모듈 호출)
    after_clean = len(df)
    df = remove_post_normalized_duplicates(df, norm_text_col="text", intent_col="intent")
    log(f"[정리] 중복 제거: {after_clean:,} ->>> {len(df):,} (총 {n0 - len(df):,}행 감소)")



    # 하나의 intent가 여러 category에 걸쳐 있는지 무결성 점검 (하위 분류기 가정 검증)
    multi = df.groupby("intent")["category"].nunique()
    if (multi > 1).any(): ### any ▶ 리스트 중에 1개라도 True 값이 있는지.. 
        log(f"[경고] category 가 둘 이상인 intent: {multi[multi > 1].index.tolist()}")



    # 4단계 매핑: intent에 대응하는 담당 부서(department)와 중요도(priority) 부여
    unmapped = sorted(set(df["intent"]) - set(TICKET_MAP)) # 티켓맵은 위의 정의해둔 구분값들
    # set ▶ 데이터 목록을 중복없이 모음 / 차를 구해서 등록되지 않은 구분값 정렬
    if unmapped :
        log(f"[경고] TICKET_MAP 에 없는 intent -> {FALLBACK_ROUTING} 로 처리: {unmapped}")
    routing = df["intent"].map(lambda x: TICKET_MAP.get(x, FALLBACK_ROUTING))
    df["department"] = [r[0] for r in routing] ### 부서만
    df["priority"] = [r[1] for r in routing] ### 중요도만



    # 메타 컬럼 생성: 오탈자/변형 플래그('Z') 여부, 데이터 분할 라벨, 순번 기반 티켓 ID
    df["has_flag_Z"] = df["flags"].str.contains("Z")
    ### 오타가 발생한 케이스를 라벨러가 Z로 구분해둬서 Z가 포함되어 있으면 별도 열 생성
    df["split"] = split_train_validation_test(df, "intent")
    ### 학습용, 검증용, 테스트용 분리
    df.insert(0, "ticket_id", [f"JIRA-{i + 1:05d}" for i in range(len(df))])
    ### 고유티켓 일련번호 부여 ex) JITA-00001

    # 전처리 결과 통계 요약 로그 기록
    log(f"[분할] {df['split'].value_counts().to_dict()}")
    per = df.groupby(["intent", "split"]).size().unstack(fill_value=0)
    log(f"[분할] intent 별 최소 행 수: {per.min().to_dict()}")
    log(f"[분포] category {df['category'].nunique()}종 / intent {df['intent'].nunique()}종 / "
        f"department {df['department'].nunique()}종")
    log(f"[분포] priority {df['priority'].value_counts().to_dict()}")
    ph = pd.Series(PLACEHOLDER_RE.findall(" ".join(df["raw_instruction"]))).value_counts()
    log(f"[참고] 원문 플레이스홀더 {len(ph)}종: {ph.to_dict()}")
    log(f"[참고] 텍스트 길이(글자): 평균 {df['text'].str.len().mean():.0f} / "
        f"최대 {df['text'].str.len().max()}")

    # 최종 출력 컬럼 순서 지정 (--keep-response 옵션이 켜진 경우에만 response 컬럼 포함)
    cols = ["ticket_id", "text", "raw_instruction", "category", "intent",
            "department", "priority", "flags", "has_flag_Z", "split"]
    if keep_response and "response" in df.columns:
        cols.append("response")
    return df[cols]

# ---------------------------------------------------------------------
# CSV 파일로 저장 함수
# ---------------------------------------------------------------------
def save(df: pd.DataFrame, out: Path) -> None:
    """정제된 전체 데이터셋, 모델별 분할 CSV(train/validation/test), 전처리 리포트를 파일로 저장한다."""
    out.mkdir(parents=True, exist_ok=True)  # 출력 디렉터리가 없으면 상위 폴더까지 자동 생성

    # 1) 통합 파일 저장
    df.to_csv(out / "jira_clean.csv", index=False, encoding="utf-8-sig")

    # 2) 학습/검증/테스트용
    for name in ("train", "validation", "test"):
        part = df[df["split"] == name].copy()
        ### split 열의 훈련, 검증, 테스트 라벨과 일치하는 행 복사본 생성
        part["instruction"] = part["text"]
        part.drop(columns=["split"]).to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        ### 라벨링한 split 열을 제외하고 각각 train.csv/validataion.csv/test.csv 파일로 저장

    # 3) 전처리 요약 리포트 텍스트 저장
    (out / "jira_preprocess_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
    log(f"\n저장 완료: {out.resolve()}")



if __name__ == "__main__": ### 파일을 직접 실행했을때, 파일 이름이 __main__으로 자동으로 바뀜(True)
    # 커맨드라인 실행 인자 정의
    ap = argparse.ArgumentParser(description="Jira 티켓 분류용 데이터셋 전처리 스크립트")
    ### argparse.ArgumentParser ▶ 터미널에 사용자가 입력한 값을 처리하기 위해 객체 개성
    ### 모듈의 클래스에서 ArgumentParser가 클래스임
    ap.add_argument("--input", type=Path, default=Path("./_data/processing_01_before/jira_b/Jira 티켓 분류용 데이터셋.csv"), help="원본 CSV 파일 경로")
    ### input 옵션으로 경로의 파일 입력
    ap.add_argument("--out", type=Path, default=Path("./_data/processing_03_after/jira_a"), help="전처리 결과 저장 폴더")
    ### output 옵션으로 폴더경로 입력
    ap.add_argument("--keep-response", action="store_true", help="원본 response 컬럼도 결과 파일에 유지")
    ### keep-response 옵션으로 action="store_true" 이면 TRUE값 저장
    args = ap.parse_args()
    ### input/output 옵션 기준으로 파싱하여 의미 구분
   
    # 전처리 실행 및 결과 저장
    save(preprocess(args.input, args.keep_response), args.out)
    ### 데이터 처리 함수 호출 후 파일로 저장함수 호출
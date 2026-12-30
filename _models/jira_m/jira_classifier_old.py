# 파일명: train/jira_t/jira_classifier.py
from pathlib import Path
import json
import requests
import pandas as pd

# -------------------------------------------------------------------------
# [1] 마스터 데이터셋(jira_clean) 기반 동적 인텐트 목록 빌드
# -------------------------------------------------------------------------
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
MASTER_DATA_PATH = root_path / "_data" / "processing_03_after" / "jira_a" / "jira_clean.csv"

try:
    master_df = pd.read_csv(MASTER_DATA_PATH, encoding="utf-8-sig")
    ALLOWED_INTENTS = master_df["intent"].dropna().unique().tolist()
    print(f"✅ [인프라 엔진] 마스터 데이터셋(jira_clean)에서 {len(ALLOWED_INTENTS)}개의 고유 인텐트를 자동 빌드했습니다.")
except Exception as e:
    print(f"⚠️ [엔진 경고] 마스터 데이터셋 로드 실패 ({e}). 기본 정적 인텐트로 대체합니다.")
    ALLOWED_INTENTS = ["cancel_order", "change_shipping_address", "recover_password", "registration_problems"]

# 외부 개방 빗장 포트와 generate 엔드포인트 완벽 조립
address_pieces = [ "http://", "localhost", ":", "11434", "/api/generate" ]
OLLAMA_API_URL = "".join(address_pieces)
MODEL_NAME = "qwen2.5:1.5b"

def predict_korean_intent(user_korean_text):
    """
    Qwen2.5 기반 실시간 한국어 직배송 멀티 인텐트 동적 추론 함수
    - ⭕ 한국어 구어체의 뉘앙스를 LLM이 영어 인텐트 ID와 직접 매핑하도록 지시서를 강화했습니다.
    """
    if not user_korean_text or not user_korean_text.strip():
        return ["unknown"]

    # 🎯 [한국어 최적화 및 매핑 유도형 지시서]
    korean_prompt = f"""You are a strict Jira issue classifier assistant.
주어진 한국어 문장을 분석하여 사용자가 '명확하게 직접적으로' 요청한 핵심 의도들만 [허용된 의도 목록]에서 골라라.
각 영어 의도 명칭(ID)의 단어 의미를 직관적으로 해석하여 한국어 요청과 정확히 매칭해라.

[매핑 주의사항]
- 문장에 명확한 단어나 근거가 없는 추측성 의도, 연관 의도, 파생 의도는 절대로 포함하지 마라.
- 설명, 인사말, 대화, 마크다운 주석(```json)은 절대로 붙이지 말고 오직 파이썬 리스트 배열 양식으로만 짧게 출력해라.

[허용된 의도 목록]
{ALLOWED_INTENTS}

[출력 양식 규칙 및 예시]
문장: "비밀번호 바꾸고 주소 변경은 어디서 하나요?"
출력: ["recover_password", "change_shipping_address"]

문장: "지금 신용카드 결제 수단 확인하려는데 계속 오류 나면서 가입이 안 돼요. 그리고 아까 결제된 주문은 그냥 다 때려치우고 안 할 테니까 취소해 주시고 송장 영수증 발행된 거 어디서 보는지도 같이 알려주세요."
출력: ["check_payment_methods", "registration_problems", "cancel_order", "check_invoice"]

문장: "여기 서비스 마음에 안 들어서 회원 탈퇴 처리해 주시고, 지난달에 카드 긁힌 거 돈 다시 돌려보내 주세요. 그리고 세금 계산서 발행 이력 확인은 어디서 하는지도 링크 좀 줘요."
출력: ["delete_account", "get_refund", "check_invoice"]

문장: "{user_korean_text}"
출력:"""

    payload = {
        "model": MODEL_NAME,
        "prompt": korean_prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,      # 환각 및 유령 노이즈 방지를 위한 결정론적 고정
            "num_predict": 100       # 출력 토큰 최적화
        }
    }

    headers = {"Connection": "close"}

    try:
        response = requests.post(OLLAMA_API_URL, json=payload, headers=headers, timeout=60)
        if response.status_code != 200:
            print(f"🚨 Ollama 서버 응답 실패 (Status Code: {response.status_code})")
            return ["ERROR_OLLAMA_SERVER"]

        raw_output = response.json().get("response", "").strip()
        if not raw_output:
            print("🚨 [엔진 경고] qwen2.5:1.5b 모델이 빈 토큰을 생성했습니다.")
            return ["ERROR_EMPTY_RESPONSE"]

        # 마크다운 박스 껍데기 제거 및 공백 정제
        clean_json = raw_output
        if "[" in clean_json and "]" in clean_json:
            clean_json = "[" + clean_json.split("[")[-1].split("]")[0] + "]"
        clean_json = clean_json.replace("'", '"').strip()

        # 순수 JSON 배열 역직렬화 가동
        detected_intents = json.loads(clean_json)
        if isinstance(detected_intents, dict):
            detected_intents = list(detected_intents.values())
        if not isinstance(detected_intents, list):
            detected_intents = [str(detected_intents)]

        # 마스터 리스트에 존재하는 정상적인 인텐트만 최종 수령하는 순수 검증 필터
        final_filtered = [intent for intent in detected_intents if intent in ALLOWED_INTENTS]
        if not final_filtered:
            final_filtered = ["unknown"]

        print(f"🧩 [인텐트 엔진] 한글 유입: '{user_korean_text}' ➡️ 🤖 예측 멀티 의도: {final_filtered}")
        return final_filtered

    except json.JSONDecodeError:
        print(f"🚨 LLM 출력 포맷 오류 (JSON 파싱 불가). 날것의 출력: '{raw_output}'")
        return ["ERROR_INVALID_FORMAT"]
    except requests.exceptions.Timeout:
        print("🚨 [타임아웃] CPU 환경 추론 시간 한계 초과 (60초 만료).")
        return ["ERROR_TIMEOUT"]
    except Exception as e:
        print(f"🚨 시스템 내부 예외 발생: {e}")
        return ["ERROR"]

# -------------------------------------------------------------------------
# [2] 단독 실행 모의고사 검증 영역
# -------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n🕵️‍♂️ ====== [실전 멀티 인텐트 동적 확장형 로컬 LLM {MODEL_NAME} 테스트 시작] ======")
    test_sentences = [
            # 상황 1: [결제 오류] + [회원 탈퇴] 복합 상황 (payment_issue, delete_account 유도)
            "아까 카드 긁었는데 자꾸 한도 초과 오류라고 뜨네요. 이럴 거면 그냥 여기 서비스 안 쓸 테니까 회원 탈퇴 진행해 주시고 가입된 데이터 다 지워주세요.",
            
            # 상황 2: [주문 상품 변경] + [영수증/송장 확인] 복합 상황 (change_order, check_invoice 유도)
            "어제 산 거 사이즈 잘못 골라서 다른 제품으로 바꾸고 싶어요. 그리고 회사 제출용 세금계산서랑 영수증 발행 내역 어디서 보나요?",
            
            # 상황 3: [신규 주문/구매] 단일 상황이지만 구어체 뉘앙스 검증 (place_order 유도)
            "이거 장바구니에 담아둔 거 지금 바로 구매하고 싶은데 결제 버튼이 활성화가 안 돼요. 어떻게 주문하죠?",
            
            # 상황 4: 낚시 문장 검증 - '삭제' 단어가 드갔지만 회원탈퇴가 아닌 주문수정 (change_order 유도)
            "주문 내역에서 아까 담은 품목 하나 빼고 싶은데 어떻게 지우나요?",
            
            # 상황 5: 목록에 없는 질문 유입 시 방어력 테스트 (unknown 또는 예외 처리 유도)
            "혹시 여기 지점 위치가 어디에 있나요? 주차장 무료 이용 가능한지 궁금합니다.",
            "지금 신용카드 결제 수단 확인하려는데 계속 오류 나면서 가입이 안 돼요. 그리고 아까 결제된 주문은 그냥 다 때려치우고 안 할 테니까 취소해 주시고 송장 영수증 발행된 거 어디서 보는지도 같이 알려주세요.",
            "여기 서비스 마음에 안 들어서 회원 탈퇴 처리해 주시고, 지난달에 카드 긁힌 거 돈 다시 돌려보내 주세요. 그리고 세금 계산서 발행 이력 확인은 어디서 하는지도 링크 좀 줘요."
        ]

    for sentence in test_sentences:
        intents = predict_korean_intent(sentence)
        print(f"🎯 최종 슬랙봇 리턴 멀티 인텐트 목록: {intents}")
        print("-" * 60)

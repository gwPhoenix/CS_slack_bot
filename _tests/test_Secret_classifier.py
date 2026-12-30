import joblib
from pathlib import Path

current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
INPUT_DIR = root_path / "_data" / "processing_03_after" / "jira_a"
OUTPUT_MODEL_DIR = root_path / "_models" / "jira_m" # 학습이 완료된 최종 AI 파일이 저장될 위치
### 다른 함수 임포트할 일이 없으므로, 시스템 경로등록 없이, 인풋 아웃풋만 작성

# 기존 학습 및 저장 공정이 다 끝난 후, 맨 아래에 추가해서 실행해보기
print("\n🕵️‍♂️ [실전 암행어사 테스트 시작]")

# 1. 아까 저장한 뇌 파일 다시 로드
loaded = joblib.load(OUTPUT_MODEL_DIR / "jira_intent_model.joblib")
v = loaded["vectorizer"]
m = loaded["model"]

# 2. train/test.csv에 절대 없을 법한, 사람이 새로 꼬아서 만든 문장 주입!
# (질문자님의 실제 인텐트 한글/영어 의미에 맞게 문장을 바꿔보세요)
secret_tests = [
    "저기요 주문한거 그냥 다 때려치우고 안할래요", # cancel_order 예상
    "배송지 주소 바꾸고 싶은데 어디서 해요?",       # change_shipping_address 예상
    "로그인 오류나고 가입이 안되네요 짜증나게"       # registration_problems 예상
]

# 3. AI의 예측 결과 확인
for text in secret_tests:
    vec = v.transform([text])
    pred = m.predict(vec)[0]
    print(f"💬 입력문장: '{text}' ➡️ 🤖 AI 예측: [{pred}]")
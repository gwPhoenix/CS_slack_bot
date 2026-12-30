import importlib.util

print("\n===== Slack 패키지 확인 =====")

for package in ["slack_bolt", "slack_sdk", "dotenv"]:
    result = importlib.util.find_spec(package)
    print(f"{package}: {'설치 확인' if result else '설치 안 됨'}")

# ===== Slack 패키지 확인 =====
# slack_bolt: 설치 확인
# slack_sdk: 설치 확인
# dotenv: 설치 확인
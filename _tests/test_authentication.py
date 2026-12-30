import os
from dotenv import load_dotenv
from slack_sdk import WebClient

# .env 파일 불러오기
load_dotenv()

# 봇 토큰 가져오기
bot_token = os.getenv("SLACK_BOT_TOKEN")
# 토큰 확인
if not bot_token:
    raise ValueError("SLACK_BOT_TOKEN을 찾을 수 없습니다.") # raise → 오류를 강제로 발생
# Slack API 인증
client = WebClient(token=bot_token)

try:
    response = client.auth_test()

    print("Slack 인증 성공!")
    print("워크스페이스:", response["team"])
    print("봇 계정:", response["user"])
    print("봇 ID:", response["bot_id"])

except Exception as e:
    print("Slack 인증 실패:", e)

# Slack 인증 성공!
# 워크스페이스: slackBot_test
# 봇 계정: testbot
# 봇 ID: B0CM5TK3JJX

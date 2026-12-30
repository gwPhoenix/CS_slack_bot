
import os
from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

load_dotenv()
bot_token = os.getenv("SLACK_BOT_TOKEN")
app_token = os.getenv("SLACK_APP_TOKEN")

if not bot_token or not app_token:
    raise ValueError("Slack 토큰을 확인하세요.")  # raise → 오류를 강제로 발생

app = App(token=bot_token)

@app.event('message')
def handle_message(event, say):
    if event.get('bot_id') == 'B0CM5TK3JJX' :     # 봇 자신의 메시지는 무시
        return

    text = event.get('text', "")
    # 키값 : text의 value를 찾아서 가져오고, 없으면 공백처리
    print("수신 메시지 : ", text)
    say(f"메시지를 받았습니다 : {text}") # say 메시지 보내는 기능

try:
    print("Slack Socket Mode 연결 시작")
    handler = SocketModeHandler(app, app_token) # 소켓모드
    handler.start()
except Exception as e:
    print("Socket Mode 오류:", e)














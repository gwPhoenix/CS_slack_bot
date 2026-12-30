
import os
from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

load_dotenv()
bot_token = os.getenv('SLACK_BOT_TOKEN')
app_token = os.getenv('SLACK_APP_TOKEN')

if not bot_token or not app_token:
    raise ValueError("Slack 토큰을 확인하세요.")  # raise → 오류를 강제로 발생

app = App(token=bot_token)

###### 봇이 메시지 받았을 때
@app.event("message")
def handle_message(event, say): 
    # 봇 메시지 무시
    if event.get('bot_id') == 'B0CM5TK3JJX' :     # 봇 자신의 메시지는 무시
            return
    
    # 삭제 및 수정 이벤트 무시
    if event.get('subtype'):
        return
    
    # 실제 메시지 내용 가져오기
    text = event.get('text', "").strip()

    # 빈 메시지 무시
    if not text:
        return

    text = event.get('text', "")
        # 키값 : text의 value를 찾아서 가져오고, 없으면 공백처리
    print("수신 메시지 : ", text)
    say(f"메시지를 받았습니다 : {text}")
    # say → 봇이 대화방에 참여중일때, 메시지 보내는 기능



###### 봇 멘션 되었을때
import re
@app.event('app_mention')
def on_mention(event, say, context):
    # context["bot_user_id"]는 Bolt가 자동으로 채워 줍니다
    bot_id = context['bot_user_id']
    question = re.sub(rf"<@{bot_id}>", "", event['text']).strip()
    # 역슬래시와 포맷팅 적용(rf)해서 질문만 남김
    say(f"질문 : {question}", thread_ts=event.get('thread_ts', event['ts']))
    # 쓰레드로 답변 / ts는 메시지 고유번호



###### 커맨드 ask 입력 되었을때
@app.command('/ask')
def on_ask(ack, respond, command):
    ack("해당 요청을 확인중 입니다")  # 3초 안에 먼저 확인 응답
    question = command["text"]
    # 여기서 BM25 검색 + Ollama 호출 (오래 걸려도 됨) ★
    answer = f"질문 : {question}"
    respond(answer, response_type='in_channel')
    # 슬래시 커맨드에서 답변 메시지를 보내는 기능

try:
    print("Slack Socket Mode 연결 시작")
    handler = SocketModeHandler(app, app_token) 
    # 소켓모드, 핸들러가 자동으로 handle_message 함수 호출
    handler.start()
except Exception as e:
    print("Socket Mode 오류:", e)

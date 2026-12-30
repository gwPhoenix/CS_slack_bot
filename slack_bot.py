import os
import sys
import re
from pathlib import Path
from dotenv import load_dotenv
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

# ── [1] 프로젝트 루트 경로 추적 및 커스텀 모듈 자동 경로 임포트 ───────────────────
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")

if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

# 🎯 업그레이드된 bge-m3 다국어 RAG 지라 분류기 바인딩 (덕덕고 제거)
from _models.jira_m.jira_classifier import predict_korean_intent
from _models.CS_m.rag_ollama import generate_cs_recommend_answer

# ── [2] 환경 변수 세팅 및 슬랙 Bolt 앱 초기화 ───────────────────────────────────
load_dotenv()
bot_token = os.getenv('SLACK_BOT_TOKEN')
app_token = os.getenv('SLACK_APP_TOKEN')

if not bot_token or not app_token:
    raise ValueError("Slack 토큰을 확인하세요. .env 파일에 올바르게 기입되었는지 점검바랍니다.")

app = App(token=bot_token)

# 🌟 [추가 2] 동시 추론으로 인한 4GB RAM 초과 방지용 글로벌 락 선언
import threading  # 🌟 [추가 1] 스레드 동기화 모듈 임포트
OLLAMA_LOCK = threading.Lock()


# ── [공통 파이프라인] 인텐트 분류 + CS 답변 생성 + 슬랙 서식 포맷팅 ────────────
def process_inquiry(user_text: str) -> str:
    # 1단계: 다국어 벡터 RAG 분류기 가동 (멀티 인텐트 리스트 반환)

    with OLLAMA_LOCK : 
        detected_intents = predict_korean_intent(user_text)
        if not detected_intents:
            detected_intents = ["unknown"]

        primary_intent = detected_intents[0]
        # 멀티 인텐트인 경우 쉼표로 모두 표시 (예: `change_shipping_address, payment_issue`)
        intent_display = ", ".join(detected_intents)

        # 2단계: CS RAG 답변 생성기 호출 (멀티 의도 전체 맥락 전달)
        perfect_answer = generate_cs_recommend_answer(user_text, estimated_intent=intent_display)

    # 3단계: 상단 메타 헤더 조립
    is_fallback = "정확한 안내가 어렵습니다" in perfect_answer
    status_label = "🛡️ 보안 차단 (Fallback)" if is_fallback else "✅ 정상 답변 생성"
    multi_tag = " *(복합 문의 감지)*" if len(detected_intents) > 1 else ""

    meta_header = (
        f"📊 *[AI 인프라 분석 메트릭]*\n"
        f"• 예상 의도 분류 : `{intent_display}`{multi_tag}\n"
        f"• 답변 엔진 흐름 : `{status_label}`\n"
        f"──────────────────────────────\n\n"
    )
    return f"{meta_header}{perfect_answer}"


# ── [3] 이벤트 핸들러: 일반 대화방 메시지 감지부 ─────────────────────────────────
@app.event("message")
def handle_message(event, say):
    # 봇 자신의 메시지 및 시스템 서브타입 이벤트 무시
    if event.get('bot_id') or event.get('subtype'):
        return

    text = event.get('text', "").strip()
    if not text:
        return

    print(f"\n============================================================")
    print("📥 [통합 슬랙 백엔드 수신] 일반 대화:", text)

    final_payload = process_inquiry(text)
    say(final_payload)
    print(f"============================================================")


# ── [4] 이벤트 핸들러: 봇 멘션 (@봇이름 질문) 되었을 때 ───────────────────────────
@app.event('app_mention')
def on_mention(event, say, context):
    bot_id = context['bot_user_id']
    question = re.sub(rf"<@{bot_id}>", "", event['text']).strip()

    if not question:
        return

    print(f"\n============================================================")
    print("📥 [통합 슬랙 백엔드 수신] 앱 멘션 질문:", question)

    final_payload = process_inquiry(question)
    say(text=final_payload, thread_ts=event.get('thread_ts', event['ts']))
    print(f"============================================================")


# ── [5] 슬래시 커맨드 핸들러: /ask 질문 ──────────────────────────────────────────
@app.command('/ask')
def on_ask(ack, respond, command):
    ack("💡 고객센터 AI 상담원이 문의 사항을 분석하여 최적의 답변을 준비하고 있습니다. 잠시만 기다려 주세요...")

    question = command.get("text", "").strip()
    if not question:
        respond("질문 내용을 입력해 주세요.", response_type='ephemeral')
        return

    print(f"\n============================================================")
    print("📥 [통합 슬랙 백엔드 수신] 슬래시 커맨드 /ask 유입:", question)

    final_payload = process_inquiry(question)
    respond(final_payload, response_type='in_channel')
    print(f"============================================================")


# ── [6] 메인 인프라 가동 엔진 ───────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        print("⚡ [인프라 가동] CS·운영 자동화 통합 AI 슬랙봇 소켓 모드 모니터링을 시작합니다...")
        handler = SocketModeHandler(app, app_token)
        handler.start()
    except Exception as e:
        print("🚨 Socket Mode 연결 중 오류 발생:", e)

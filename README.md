# 🤖 CS·운영 자동화 통합 AI 슬랙봇 (RAG + Multi-Intent)

로컬 LLM(Ollama)과 다국어 임베딩(`bge-m3`)을 결합하여, 단일 문의는 물론 2중·3중 복합 고객 문의를 실시간으로 분류하고 맞춤형 CS 답변을 생성하는 슬랙봇 파이프라인입니다.

## 📊 핵심 성능 지표 (270건 통합 벤치마크 기준)
- **답변 적합률 (QA):** 97.4% (263/270건)
- **평균 F1 점수:** 82.5점 (정밀도 85.5% / 재현율 80.8%)
- **과잉탐지 억제율:** 0.7% (270건 중 2건)

---

## 🛠️ 1. 사전 준비 (Ollama 및 로컬 모델 설치)

본 프로젝트는 `requests`를 통해 로컬 Ollama 서버(`http://localhost:11434`)와 통신합니다.
먼저 [Ollama 공식 사이트](https://ollama.com)에서 Ollama를 설치한 뒤, 터미널에서 아래 3개 모델을 다운로드하세요.

```bash
ollama pull bge-m3         # 다국어 벡터 임베딩 모델
ollama pull qwen2.5:1.5b   # 인텐트 정밀 필터링 및 평가용 모델
ollama pull gemma2:2b      # CS 한국어 답변 생성 및 데이터 정제 모델
```

---

## 📦 2. 파이썬 패키지 설치

```bash
pip install -r requirements.txt
```

---

## 🔑 3. 환경 변수 설정 (`.env`)

프로젝트 루트 폴더(`slack_bot_workspace/.env`)에 아래 내용을 작성하세요.

```env
SLACK_BOT_TOKEN=xoxb-your-bot-token
SLACK_APP_TOKEN=xapp-your-app-token
DEEPL_API_KEY=your-deepl-api-key   # (초기 매뉴얼 재구축 시에만 필요)
```

---

## 🚀 4. 실행 순서

### ① 실전 슬랙봇 가동
```bash
python slack_bot.py
```
- **지원 방식:** 일반 채널 메시지, `@봇이름` 멘션, `/ask 질문` 슬래시 커맨드
- *(최초 실행 시 `jira_clean.csv`를 임베딩하여 `jira_bge_m3_embeddings.npy` 캐시를 자동 생성합니다.)*

### ② 성능 검증 (선택 실행)
```bash
# 영어 단일 문의 1,000건 분류기 단독 평가
python _models/jira_m/jira_classfier_validaton_eng.py

# 한국어 단일 + 2중/3중 복합 문의 270건 통합 파이프라인 평가
python benchmark_270_integration.py
```

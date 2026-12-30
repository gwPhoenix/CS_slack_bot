# 파일 위치: _models/jira_m/jira_classifier.py
from pathlib import Path
from collections import defaultdict
import requests
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

# ── [1] 경로 및 Ollama 엔진 설정 ──────────────────────────────────────────
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
MASTER_DATA_PATH = root_path / "_data" / "processing_03_after" / "jira_a" / "jira_clean.csv"
EMBED_CACHE_PATH = root_path / "_models" / "jira_m" / "jira_bge_m3_embeddings.npy"

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
LLM_MODEL_NAME = "qwen2.5:1.5b"
EMBED_MODEL_NAME = "bge-m3"

session = requests.Session()

def get_embeddings_batch(texts: list) -> np.ndarray:
    safe_texts = [str(t).strip()[:1000] if str(t).strip() else "empty" for t in texts]
    res = session.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL_NAME, "input": safe_texts}, timeout=60)

    if res.status_code == 400:
        vecs_list = []
        for single_t in safe_texts:
            r = session.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL_NAME, "input": single_t}, timeout=30)
            if r.status_code == 200:
                vecs_list.append(r.json()["embeddings"][0])
            else:
                r2 = session.post(OLLAMA_EMBED_URL, json={"model": EMBED_MODEL_NAME, "input": single_t[:200]}, timeout=30)
                r2.raise_for_status()
                vecs_list.append(r2.json()["embeddings"][0])
        vecs = np.array(vecs_list, dtype=np.float32)
    else:
        res.raise_for_status()
        vecs = np.array(res.json()["embeddings"], dtype=np.float32)

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return vecs / norms

# ── [2] 마스터 데이터셋 로드 및 벡터 DB 자동 구축/캐싱 ─────────────────────
try:
    master_df = pd.read_csv(MASTER_DATA_PATH, encoding="utf-8-sig").dropna(subset=["text", "intent"]).reset_index(drop=True)
    ALLOWED_INTENTS = master_df["intent"].dropna().unique().tolist()
    print(f"✅ [인프라 엔진] 마스터 데이터셋에서 {len(ALLOWED_INTENTS)}개의 고유 인텐트를 동적 빌드했습니다.")
except Exception as e:
    print(f"⚠️ [엔진 경고] 마스터 데이터셋 로드 실패 ({e}).")
    ALLOWED_INTENTS = ["cancel_order", "change_shipping_address", "recover_password", "registration_problems", "change_order", "payment_issue", "delete_account", "place_order", "check_invoice", "get_refund", "edit_account"]
    master_df = pd.DataFrame(columns=["text", "intent"])

JIRA_CORPUS = master_df["text"].astype(str).tolist()
JIRA_INTENTS_ARR = master_df["intent"].astype(str).to_numpy()

if EMBED_CACHE_PATH.exists():
    CORPUS_EMBEDDINGS = np.load(EMBED_CACHE_PATH)
    if len(CORPUS_EMBEDDINGS) != len(JIRA_CORPUS):
        CORPUS_EMBEDDINGS = None
else:
    CORPUS_EMBEDDINGS = None

if CORPUS_EMBEDDINGS is None and len(JIRA_CORPUS) > 0:
    print(f"🔄 [최초 1회 초기화] {len(JIRA_CORPUS)}건의 지식 DB를 bge-m3 다국어 벡터로 변환 중입니다...")
    all_vecs = []
    batch_size = 64
    for i in tqdm(range(0, len(JIRA_CORPUS), batch_size), desc="🧠 벡터 DB 생성중"):
        batch_texts = JIRA_CORPUS[i:i + batch_size]
        all_vecs.append(get_embeddings_batch(batch_texts))
    CORPUS_EMBEDDINGS = np.vstack(all_vecs)
    np.save(EMBED_CACHE_PATH, CORPUS_EMBEDDINGS)
    print(f"💾 [캐시 완료] 벡터 DB가 '{EMBED_CACHE_PATH.name}'에 저장되었습니다.")

# 🌟 [핵심 자동화] 인텐트별 중심 벡터(Centroid) 사전 계산
INTENT_CENTROIDS = {}
if CORPUS_EMBEDDINGS is not None and len(CORPUS_EMBEDDINGS) > 0:
    for intent_name in ALLOWED_INTENTS:
        mask = (JIRA_INTENTS_ARR == intent_name)
        if np.any(mask):
            c_vec = CORPUS_EMBEDDINGS[mask].mean(axis=0)
            c_norm = np.linalg.norm(c_vec)
            INTENT_CENTROIDS[intent_name] = c_vec / (c_norm if c_norm > 0 else 1e-10)

# ── [3] 벡터 중심화(Centroid) + Z-Score + LLM 정밀 검증 멀티 인텐트 분류 ──
def predict_korean_intent(user_text: str) -> list:
    if not user_text or not user_text.strip():
        return ["unknown"]

    try:
        # 1. 과잉 분리를 막기 위해 명시적 복합 접속사 및 문장 종결 부호(. ? !) 기준으로만 절 분리
        # (단순 쉼표 ','나 '~는데'로 쪼개지 않아 단일 문장의 과잉탐지 방지)
        raw_clauses = re.split(r"[.?!]+|\s+(?:그리고|또한|아울러|추가로)\s+", user_text.strip())
        clauses = [c.strip() for c in raw_clauses if len(c.strip()) >= 5]
        if not clauses:
            clauses = [user_text.strip()]

        query_vecs = get_embeddings_batch(clauses)

        centroid_names = list(INTENT_CENTROIDS.keys())
        centroid_matrix = np.vstack([INTENT_CENTROIDS[k] for k in centroid_names])  # (27, 1024)

        detected_intents = []
        few_shot_examples = []
        seen_idx = set()
        all_z_scores_list = []  # ✅ [버그 수정] NameError 방지를 위한 Z-score 누적 리스트 초기화

        for q_vec in query_vecs:
            c_scores = centroid_matrix @ q_vec
            mean_s = float(np.mean(c_scores))
            std_s = float(np.std(c_scores)) + 1e-8
            z_scores = (c_scores - mean_s) / std_s
            all_z_scores_list.append(z_scores)

            best_c_idx = int(np.argmax(z_scores))
            best_z = float(z_scores[best_c_idx])
            best_intent = centroid_names[best_c_idx]

            # Z-score 기준을 2.1 -> 2.3으로 소폭 상향하여 애매한 추측성 의도(과잉탐지) 억제
            if best_z >= 2.3 and best_intent not in detected_intents:
                detected_intents.append(best_intent)

            intent_mask = np.where(JIRA_INTENTS_ARR == best_intent)[0]
            sub_scores = CORPUS_EMBEDDINGS[intent_mask] @ q_vec
            best_doc_idx = int(intent_mask[int(np.argmax(sub_scores))])
            if best_doc_idx not in seen_idx:
                seen_idx.add(best_doc_idx)
                few_shot_examples.append(f"Text: \"{JIRA_CORPUS[best_doc_idx]}\" -> Intent: \"{best_intent}\"")

        # 2. 후보군 구성 (NameError 해결 및 상위 후보 정제)
        all_z_scores = np.vstack(all_z_scores_list)
        max_z_per_intent = np.max(all_z_scores, axis=0)

        if detected_intents:
            candidate_pool = list(detected_intents)
        else:
            # 임계값을 넘은 의도가 없으면 전체 절 중 최고 Z-score 상위 2개만 후보로 제시
            top2_idx = max_z_per_intent.argsort()[-2:][::-1]
            # 단, 1등과 2등의 Z-score 격차가 0.8 이상 벌어지면 1등만 후보로 올려 과잉탐지 차단
            if len(top2_idx) >= 2 and (max_z_per_intent[top2_idx[0]] - max_z_per_intent[top2_idx[1]]) >= 0.8:
                candidate_pool = [centroid_names[top2_idx[0]]]
            else:
                candidate_pool = [centroid_names[i] for i in top2_idx]

        DYNAMIC_FEW_SHOT = "\n".join(few_shot_examples[:6])

        # 3. LLM 정밀 검증 프롬프트 (단순 인사말/도움 요청으로 인한 과잉탐지 억제)
        prompt = f"""You are a strict CS intent classifier.
Analyze the user's text and select ONLY the explicitly requested intent ID(s) from the Candidate List.

[Strict Rules]
- Do NOT select "contact_human_agent" just because the user says "help me" (도와주세요) or "I don't know how" (모르겠어요). Select it ONLY when they explicitly ask to talk to a human, agent, or call by phone.
- Do NOT select "place_order" unless they explicitly want to buy/purchase items.
- Do NOT output more than {len(clauses)} intent(s).
- Output ONLY a JSON array of intent strings (e.g., ["cancel_order"]).

[Reference Examples]
{DYNAMIC_FEW_SHOT}

[Candidate List]
{str(candidate_pool)}

Text: "{user_text}"
Output JSON array:"""

        payload = {
            "model": LLM_MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "1m",
            "options": {
                "temperature": 0.0,
                "num_predict": 60
            }
        }

        response = session.post(OLLAMA_GENERATE_URL, json=payload, timeout=60)
        llm_detected = []
        if response.status_code == 200:
            raw_output = response.json().get("response", "").strip().lower()
            clean_tokens = re.findall(r"[a-z_]+", raw_output)
            llm_detected = [intent for intent in candidate_pool if intent.lower() in clean_tokens]

        # ✅ [과잉탐지 해결] LLM이 명확히 걸러낸 결과를 최우선으로 신뢰하고, LLM이 빈 리스트를 냈을 때만 임베딩 결과 폴백
        if llm_detected:
            final_intents = llm_detected
        elif detected_intents:
            final_intents = detected_intents
        else:
            final_intents = [candidate_pool[0]] if candidate_pool else ["unknown"]

        max_allowed = max(1, len(clauses))
        return final_intents[:max_allowed]

    except Exception as e:
        print(f"🚨 분류기 내부 파이프라인 예외 발생: {e}")
        return ["unknown"]

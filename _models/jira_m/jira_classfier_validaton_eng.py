# 파일 위치: _models/jira_m/jira_classfier_validaton_eng.py
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ── [프로젝트 전역 패키지 경로 자동 바인딩] ──────────────────────────────────
import sys
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

import _models.jira_m.jira_classifier as classifier_module
from _models.jira_m.jira_classifier import predict_korean_intent, ALLOWED_INTENTS, get_embeddings_batch

# -------------------------------------------------------------------------
# [1] 데이터 로드 및 실전형 대표 지식 DB(405행) vs 시험지(1,000행) 완전 분리
# -------------------------------------------------------------------------
MASTER_DATA_PATH = root_path / "_data" / "processing_03_after" / "jira_a" / "jira_clean.csv"

if not MASTER_DATA_PATH.exists():
    raise FileNotFoundError(f"⚠️ JIRA 마스터 파일 경로를 찾을 수 없습니다: {MASTER_DATA_PATH}")

master_df = pd.read_csv(MASTER_DATA_PATH, encoding="utf-8-sig").dropna(subset=["text", "intent"])
print(f"📊 로드된 총 고유 인텐트 수: {len(ALLOWED_INTENTS)}개")

# 1. 텍스트 중복 제거
unique_df = master_df.drop_duplicates(subset=["text"]).reset_index(drop=True)

# 2. 인텐트당 대표 샘플 15개씩만 추출하여 '실전 검색 DB(Golden Corpus)' 구축
SAMPLES_PER_INTENT = 15
train_corpus_df = (
    unique_df.groupby("intent", group_keys=False)
    .sample(n=SAMPLES_PER_INTENT, random_state=42)
)

# 3. 검색 DB에 들어간 행들을 완전히 제외한 나머지 데이터에서만 시험지 추출 (Data Leakage 0%)
remaining_df = unique_df.drop(index=train_corpus_df.index).reset_index(drop=True)
train_corpus_df = train_corpus_df.reset_index(drop=True)

# 4. 최신 bge-m3 벡터 및 인텐트 중심 벡터(Centroid)를 대표 지식 DB(405행) 기준으로 재구축
print(f"🔄 대표 검색 DB({len(train_corpus_df)}행)의 bge-m3 벡터 및 중심점을 격리 재계산 중...")
classifier_module.master_df = train_corpus_df
classifier_module.JIRA_CORPUS = train_corpus_df["text"].astype(str).tolist()
classifier_module.JIRA_INTENTS_ARR = train_corpus_df["intent"].astype(str).to_numpy()

all_vecs = []
batch_size = 64
for i in range(0, len(classifier_module.JIRA_CORPUS), batch_size):
    batch_texts = classifier_module.JIRA_CORPUS[i:i + batch_size]
    all_vecs.append(get_embeddings_batch(batch_texts))
classifier_module.CORPUS_EMBEDDINGS = np.vstack(all_vecs)

new_centroids = {}
for intent_name in ALLOWED_INTENTS:
    mask = (classifier_module.JIRA_INTENTS_ARR == intent_name)
    if np.any(mask):
        c_vec = classifier_module.CORPUS_EMBEDDINGS[mask].mean(axis=0)
        c_norm = np.linalg.norm(c_vec)
        new_centroids[intent_name] = c_vec / (c_norm if c_norm > 0 else 1e-10)
classifier_module.INTENT_CENTROIDS = new_centroids

# 5. 시험지 1,000행 무작위 추출
eval_shuffled = remaining_df.sample(frac=1, random_state=42).reset_index(drop=True)
TOTAL_TARGET_SAMPLES = min(1000, len(eval_shuffled))
eval_dataset = eval_shuffled.head(TOTAL_TARGET_SAMPLES).reset_index(drop=True)

print(f"📊 대표 검색 DB 규모: {len(train_corpus_df)}행 (인텐트당 {SAMPLES_PER_INTENT}개) ➡️ 시험지 규모: {len(eval_dataset)}행 완전 격리")

# -------------------------------------------------------------------------
# [2] 실시간 채점 루프 영역
# -------------------------------------------------------------------------
results_buffer = []
print(f"\n🚀 ===== [실전형 소수 퓨샷 RAG 엔진 정밀 성능평가 시작] =====")

# Ollama 모델 메모리 예열
_ = predict_korean_intent("hello")

with tqdm(total=len(eval_dataset), desc="🤖 자율 추론 진행중", unit="행", ncols=95) as pbar:
    for idx, row in eval_dataset.iterrows():
        start_time = time.perf_counter()
        final_filtered = ["unknown"]
        is_hit = 0
        
        try:
            final_filtered = predict_korean_intent(row["text"])
            latency = time.perf_counter() - start_time
            
            if row["intent"] in final_filtered:
                is_hit = 1
                
        except Exception as e:
            latency = time.perf_counter() - start_time
            final_filtered = ["unknown"]
            is_hit = 0

        results_buffer.append({
            "text": row["text"],
            "ground_truth": row["intent"],
            "predictions": final_filtered,
            "is_hit": is_hit,
            "latency_sec": latency
        })
        
        current_hits = sum(r["is_hit"] for r in results_buffer)
        current_acc = (current_hits / len(results_buffer)) * 100
        
        pbar.set_postfix(진짜정확도=f"{current_acc:.1f}%", 속도=f"{latency:.2f}초")
        pbar.update(1)

# -------------------------------------------------------------------------
# [3] 종합 대시보드 출력 및 요약본 가공 보관 영역
# -------------------------------------------------------------------------
report_df = pd.DataFrame(results_buffer)

final_accuracy = report_df["is_hit"].mean() * 100
total_latency = report_df["latency_sec"].sum()
average_latency = report_df["latency_sec"].mean()

print("\n" + "="*60)
print("🎯 [최종 인프라 LLM 실전 모듈 진짜 성능평가 결과]")
print("="*60)
print(f"📊 총 검증 테스트 세트수 : {len(report_df)}회 전체 검증 완료")
print(f"✅ 모델 최종 분류 정확도 : {final_accuracy:.2f} % (대표 샘플 {SAMPLES_PER_INTENT}개 기준 실전 스코어)")
print(f"⏱️ 전체 연산 비용 시간   : {total_latency:.2f} 초")
print(f"⚡ 건별 평균 실시간 속도 : {average_latency:.3f} 초 / 문장")
print("="*60)

report_df.to_csv("llm_performance_report.csv", index=False, encoding="utf-8-sig")
print("💾 상세 리포트가 'llm_performance_report.csv' 파일로 성공적으로 보관되었습니다.")

print("\n% ===== [인텐트 유형별 상세 벤치마크 성적표] =====")
group_summary = report_df.groupby("ground_truth").agg(
    총테스트횟수=("is_hit", "count"),
    분류정확도_백분율=("is_hit", lambda x: x.mean() * 100),
    평균속도_초=("latency_sec", "mean")
).reset_index()

print(group_summary.to_markdown(index=False))
group_summary.to_csv("intent_summary_report.csv", index=False, encoding="utf-8-sig")
print("\n💾 유형별 성적표 요약본이 'intent_summary_report.csv'로 추가 저장되었습니다.")

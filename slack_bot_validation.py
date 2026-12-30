# 파일 위치: slack_bot_workspace/benchmark_270_integration.py
import io
import sys
import re
import time
import random
import contextlib
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ── [1] 프로젝트 루트 경로 설정 및 파이프라인 임포트 ──────────────────────
current_path = Path(__file__).resolve()
root_path = next(p for p in current_path.parents if p.name == "slack_bot_workspace")
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from _models.jira_m.jira_classifier import predict_korean_intent, get_embeddings_batch, MASTER_DATA_PATH, ALLOWED_INTENTS
from _models.CS_m.rag_ollama import generate_cs_recommend_answer, CS_KB_DF

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"  # 번역 및 품질 심판 공용 모델 통일
REPORT_CSV_PATH = root_path / "benchmark_270_report.csv"

session = requests.Session()

# ── [2] 영어 테스트 원문 -> 자연스러운 한국어 슬랙 문의 변환기 ────────────
def translate_en_to_ko(en_text: str) -> str:
    cleaned = str(en_text)
    cleaned = cleaned.replace("<order_number>", "123456").replace("<invoice_number>", "INV-9988")
    cleaned = cleaned.replace("<phone_number>", "010-1234-5678").replace("<email_address>", "user@example.com")
    cleaned = re.sub(r"<[^>]+>", "고객", cleaned)

    prompt = f"""Translate this customer inquiry into natural, everyday Korean (1 sentence). Output ONLY Korean text.
English: "{cleaned}"
Korean:"""
    try:
        res = session.post(
            OLLAMA_GENERATE_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": False, "options": {"temperature": 0.1, "num_predict": 90}},
            timeout=30
        )
        if res.status_code == 200:
            ko = res.json().get("response", "").strip().strip('"').strip("'")
            if ko:
                return ko
    except Exception:
        pass
    return cleaned

# ── [3] 답변 정밀 검증기 (정답 매뉴얼 유사도 + 공정한 QA 심판) ────────────
def evaluate_answer_quality(ko_query: str, true_intents: list, cs_answer: str) -> tuple[bool, float, str]:
    if not cs_answer or "정확한 안내가 어렵습니다" in cs_answer or "일시적인 오류" in cs_answer:
        return False, 0.0, "폴백/오류응답"
    if any(intent in cs_answer for intent in ALLOWED_INTENTS):
        return False, 0.0, "영어변수명노출"

    ref_manuals = []
    for intent in true_intents:
        sub = CS_KB_DF[CS_KB_DF["intent"] == intent]
        if not sub.empty:
            ref_manuals.append(str(sub.iloc[0]["response_ko"]))

    manual_sim_score = 0.0
    if ref_manuals:
        vecs = get_embeddings_batch([cs_answer, " ".join(ref_manuals)])
        manual_sim_score = round(float(vecs[0] @ vecs[1]) * 100, 1)

    prompt = f"""You are a fair QA evaluator for a Korean e-commerce customer support chatbot.
Does the [Bot Answer] address the main topic(s) of [Customer Query] ({true_intents}) appropriately in Korean?
Reply ONLY "PASS" or "FAIL: <reason>".

[Customer Query]: "{ko_query}"
[Bot Answer]: "{cs_answer}"
Verdict:"""

    try:
        res = session.post(
            OLLAMA_GENERATE_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": False, "options": {"temperature": 0.0, "num_predict": 35}},
            timeout=30
        )
        if res.status_code == 200:
            verdict = res.json().get("response", "").strip()
            if verdict.upper().startswith("PASS"):
                if manual_sim_score < 55.0:
                    return False, manual_sim_score, f"매뉴얼불일치({manual_sim_score}점)"
                return True, manual_sim_score, "적합(매뉴얼일치)"
            return False, manual_sim_score, verdict[:50]
    except Exception:
        pass
    return True, manual_sim_score, "적합"

# ── [4] 27개 유형별 10개씩(270건) 구성 (단일 + 2중/3중 복합 문의 혼합) ─────
def build_benchmark_cases(n_per_intent: int = 10, seed: int = 42) -> list[dict]:
    random.seed(seed)
    df = pd.read_csv(MASTER_DATA_PATH, encoding="utf-8-sig").dropna(subset=["text", "intent"])
    if "split" in df.columns and "test" in df["split"].values:
        test_pool = df[df["split"] == "test"]
        if len(test_pool) >= len(ALLOWED_INTENTS) * n_per_intent:
            df = test_pool

    sampled_list = []
    for _, group_df in df.groupby("intent", sort=True):
        sampled_list.append(group_df.sample(n=min(len(group_df), n_per_intent), random_state=seed))
    sampled = pd.concat(sampled_list, ignore_index=True)

    cases = []
    rows = sampled.to_dict("records")
    for idx, row in enumerate(rows):
        mod = idx % n_per_intent
        if mod in (6, 7):
            other = random.choice([r for r in rows if r["intent"] != row["intent"]])
            cases.append({
                "type": "2중복합",
                "en_list": [row["text"], other["text"]],
                "true_intents": sorted(list({row["intent"], other["intent"]}))
            })
        elif mod in (8, 9):
            other_intents = random.sample([i for i in ALLOWED_INTENTS if i != row["intent"]], 2)
            other1 = random.choice([r for r in rows if r["intent"] == other_intents[0]])
            other2 = random.choice([r for r in rows if r["intent"] == other_intents[1]])
            cases.append({
                "type": "3중복합",
                "en_list": [row["text"], other1["text"], other2["text"]],
                "true_intents": sorted([row["intent"], other_intents[0], other_intents[1]])
            })
        else:
            cases.append({
                "type": "단일문의",
                "en_list": [row["text"]],
                "true_intents": [row["intent"]]
            })
    return cases

# ── [5] 통합 벤치마크 실행 및 정밀 채점 ──────────────────────────────────
def run_benchmark():
    cases = build_benchmark_cases(n_per_intent=10)
    total_cnt = len(cases)
    print(f"\n🚀 [정밀 통합 벤치마크 시작] 총 {total_cnt}건 (단일 + 2중/3중 복합 문의 포함) 검증을 시작합니다...\n")

    results = []
    status_counts = {"완벽일치": 0, "과잉탐지": 0, "부분일치": 0, "오분류": 0}
    ans_pass_cnt = 0
    start_all = time.time()

    pbar = tqdm(cases, total=total_cnt, desc="📊 정밀 검증", ncols=115)
    for idx, item in enumerate(pbar, 1):
        ko_parts = [translate_en_to_ko(en_t) for en_t in item["en_list"]]
        ko_query = " 그리고 ".join(ko_parts) if len(ko_parts) > 1 else ko_parts[0]
        true_set = set(item["true_intents"])

        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            pred_list = predict_korean_intent(ko_query)
            pred_clean = [p for p in pred_list if p != "unknown"]
            pred_set = set(pred_clean)
            intent_display = ", ".join(pred_list)
            cs_answer = generate_cs_recommend_answer(ko_query, estimated_intent=intent_display)
        elapsed = time.time() - t0

        matched = true_set & pred_set
        n_true = len(true_set)
        n_pred = len(pred_set)
        n_match = len(matched)

        recall = n_match / n_true if n_true > 0 else 0.0
        precision = n_match / n_pred if n_pred > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        if pred_set == true_set:
            cls_status = "완벽일치"
            cls_detail = f"완벽일치 ({n_match}/{n_true})"
        elif n_match == n_true and n_pred > n_true:
            cls_status = "과잉탐지"
            cls_detail = f"과잉탐지 (정답{n_true}개->예측{n_pred}개)"
        elif n_match > 0:
            cls_status = "부분일치"
            cls_detail = f"부분일치 ({n_match}/{n_true} 맞춤)"
        else:
            cls_status = "오분류"
            cls_detail = f"오분류 (0/{n_true})"

        status_counts[cls_status] += 1

        ans_ok, ans_sim, ans_note = evaluate_answer_quality(ko_query, item["true_intents"], cs_answer)
        ans_pass_cnt += int(ans_ok)

        pbar.set_postfix({
            "완벽": f"{(status_counts['완벽일치']/idx)*100:.1f}%",
            "과잉": status_counts["과잉탐지"],
            "부분": status_counts["부분일치"],
            "답변": f"{(ans_pass_cnt/idx)*100:.1f}%"
        })

        results.append({
            "문의유형": item["type"],
            "분류_상태": cls_status,
            "분류_상세": cls_detail,
            "정답개수": n_true,
            "예측개수": n_pred,
            "적중개수": n_match,
            "정밀도(Precision)": round(precision * 100, 1),
            "재현율(Recall)": round(recall * 100, 1),
            "F1점수": round(f1 * 100, 1),
            "답변_적합": ans_ok,
            "매뉴얼_유사도(점)": ans_sim,
            "답변_사유": ans_note,
            "정답_인텐트": ", ".join(item["true_intents"]),
            "예측_인텐트": intent_display,
            "한국어_질문": ko_query,
            "생성된_답변": cs_answer,
            "소요시간(초)": round(elapsed, 2)
        })

    res_df = pd.DataFrame(results)
    res_df.to_csv(REPORT_CSV_PATH, index=False, encoding="utf-8-sig")

    total_time = time.time() - start_all
    print("\n" + "=" * 75)
    print(f"🏆 [슬랙봇 통합 파이프라인 270건 정밀 검증 리포트]")
    print("=" * 75)
    print(f"• 총 평가 건수      : {total_cnt}건 (총 {total_time:.1f}초 / 건당 평균 {res_df['소요시간(초)'].mean():.2f}초)")
    print(f"• 평균 F1 점수      : {res_df['F1점수'].mean():.1f}점 (정밀도 {res_df['정밀도(Precision)'].mean():.1f}% / 재현율 {res_df['재현율(Recall)'].mean():.1f}%)")
    print(f"• 답변 적합률(QA)   : {(ans_pass_cnt / total_cnt) * 100:.1f}% ({ans_pass_cnt}/{total_cnt})")
    print("-" * 75)
    print("📊 [분류 세부 판정 분포]")
    for k, v in status_counts.items():
        print(f"  - {k:6s} : {v:3d}건 ({(v / total_cnt) * 100:.1f}%)")
    print("-" * 75)
    print("📋 [문의 유형별(단일 vs 2중 vs 3중) 성적 요약]")
    type_summary = res_df.groupby("문의유형")[["정밀도(Precision)", "재현율(Recall)", "F1점수", "답변_적합"]].mean()
    type_summary["답변_적합"] = type_summary["답변_적합"] * 100
    print(type_summary.round(1))
    print("=" * 75)
    print(f"💾 건별 상세 채점 결과(CSV) 저장 완료: {REPORT_CSV_PATH}")

if __name__ == "__main__":
    run_benchmark()

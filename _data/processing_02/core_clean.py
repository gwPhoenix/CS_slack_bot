import pandas as pd

def remove_raw(df: pd.DataFrame, text_col: str, intent_col: str) -> pd.DataFrame:
    """
    [1단계] 정규화 전(Pre-normalization) 공통 처리 함수
    
    배경 및 목적:
    - 데이터셋에 유입된 '순수 원본 상태'의 단순 중복 데이터와 인간(라벨러)의 실수로 발생한 모순 노이즈를 청소합니다.
    - 정규화 함수(플레이스홀더/주문번호 제거 등)를 거치기 전에 수행하므로, 텍스트가 축약되어 정상 데이터가 
      억울하게 날아가는 현상을 100% 방지할 수 있습니다.
      
    매개변수(Parameters):
    - df: 전처리 대상 판다스 데이터프레임
    - text_col: 정규화 전 문의 내용이 담긴 원본 텍스트 컬럼명 (예: 'instruction')
    - intent_col: 데이터의 정답 라벨이 담긴 인텐트 컬럼명 (예: 'intent')
    
    반환값(Returns):
    - 단순 중복 및 라벨 충돌 데이터가 완벽히 정제된 안전한 데이터프레임
    """
    
    df = df.copy()
    # 원본 데이터의 훼손을 방지하기 위해 복사본을 생성합니다.
    
    # -------------------------------------------------------------------------
    # 1. 원본 기준 단순 중복 제거 (Exact Row Duplicates)
    # -------------------------------------------------------------------------
    # 텍스트 내용과 정답 라벨이 완전히 일치하는 행은 시스템상 무의미한 반복(or 크롤링 로그)입니다.
    # 연산 효율성과 데이터 불균형을 막기 위해 딱 1행만 남기고 압축합니다.
    before_dup_count = len(df)  ### 전체 행의 갯수
    df = df.drop_duplicates(subset=[text_col, intent_col])
    ### 두 열을 비교하여, 중복된 행 삭제
    removed_dup = before_dup_count - len(df) ### 삭제된 행 계산
    print(f"[Core-Pre] 원본 기준 단순 중복 제거: {removed_dup}행 제거")


    
    # -------------------------------------------------------------------------
    # 2. 원본 문장 기준 라벨 충돌 데이터 제거 (Label Multi-mapping Conflicts)
    # -------------------------------------------------------------------------
    # 토시 하나 안 틀리고 '완벽히 똑같은 원본 문장'인데 서로 다른 인텐트가 매핑되어 있는 케이스입니다.
    # (예: "주문 변경해줘" -> 어떤 행은 cancel_order, 어떤 행은 change_order로 분류된 경우)
    # 이는 명백한 오라벨링 노이즈이므로 모델에게 혼란을 주지 않기 위해 관련 행들을 통째로 격리(제거)합니다.
    
    n_raw_intent = df.groupby(text_col)[intent_col].transform("nunique")
    ### text_col 기준으로 그룹핑 후 intent_col의 고유값 기준으로 행의 갯수 계산하여 숫자로 행마다 채움
    ### 인텐트 종류가 2개 이상(> 1)인 행이 바로 충돌 행입니다.
    conflict_mask = n_raw_intent > 1
    df = df[~conflict_mask] # 충돌하지 않는(정상인) 데이터만 살립니다. ~표시가 해당 데이터의 반대 데이터(True/False 데이터열만 해당)
    
    print(f"[Core-Pre] 원본 기준 라벨 충돌 데이터 제거: {int(conflict_mask.sum())}행 제거")
    
    return df





def remove_post_normalized_duplicates(df: pd.DataFrame, norm_text_col: str, intent_col: str) -> pd.DataFrame:
    """
    [3단계] 정규화 후(Post-normalization) 공통 처리 함수
    
    배경 및 목적:
    - 2단계 정규화 과정(특수문자/숫자 압축 등)을 거치면서 문장들이 대거 축약(Shortening)됩니다.
    - 이때 문장이 똑같아졌으면서 '라벨까지 완벽히 일치'하는 최종 잉여 행들을 제거하여 데이터셋을 최적화합니다.
    
    ★주의사항 (핵심 논리):
    - 정규화로 인해 문장은 같아졌으나, 원본이 달라서 '라벨이 서로 다르게 남은 행'은 절대로 지우면 안 됩니다.
    - (예: "change purchase {{Order Number}}" -> change_order)와 ("cancel purchase {{Order Number}}" -> cancel_order)는 
      정규화 후 둘 다 변수가 빠지며 문장이 겹칠 수 있으나, 둘 다 시스템상 필요한 정상 데이터이므로 그대로 보존합니다.
      
    매개변수(Parameters):
    - df: 1, 2단계를 모두 거치고 정규화가 완료된 데이터프레임
    - norm_text_col: 정규화가 완료된 가공 텍스트 컬럼명 (예: 'text')
    - intent_col: 정답 라벨이 담긴 인텐트 컬럼명 (예: 'intent')
    """
    df = df.copy()
    # 원본 데이터의 훼손을 방지하기 위해 복사본을 생성합니다.
    
    # -------------------------------------------------------------------------
    # 3. 정규화 후 최종 축약 중복 압축 (Post-normalization Duplicates)
    # -------------------------------------------------------------------------
    # 정규화된 문장 형태(norm_text_col)와 인텐트(intent_col)가 둘 다 똑같은 행만 골라내어 1개만 남깁니다.
    # 문장은 똑같지만 인텐트 라벨이 다르게 살아남은 행들은 안전하게 통과됩니다.
    before_clean_count = len(df) ### 전체 행의 갯수
    df = df.drop_duplicates(subset=[norm_text_col, intent_col]).reset_index(drop=True)
    ### 두 열을 비교하여, 중복된 행 삭제 후 인덱스 리셋 / drop=True를 해야 완전히 초기화
    compressed_rows = before_clean_count - len(df) ### 삭제된 행 계산    
    print(f"[Core-Post] 정규화 후 최종 축약 중복 압축: {compressed_rows}행 정제 완료")
    
    return df

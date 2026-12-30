import os
import deepl
from dotenv import load_dotenv

# 1. 최상위 폴더에 숨겨둔 .env 파일의 환경 변수들을 메모리에 로드합니다.
load_dotenv()
DEEPL_API_KEY = os.getenv("DEEPL_API_KEY")

def translate_ko_to_en(text_to_translate):
    """
    입력받은 한국어 문장을 미국식 영어(EN-US)로 번역해 주는 심플 함수
    """
    try:
        # DeepL 공식 최신 규격 클라이언트에 복사한 키를 넣어 소환합니다.
        client = deepl.DeepLClient(DEEPL_API_KEY)
        
        # translate_text 명령어에 '번역할 문장'과 '타겟 언어'만 밀어 넣습니다.
        translated = client.translate_text(text_to_translate, target_lang="EN-US")
        
        # 번역 결과 객체에서 순수 텍스트만 추출해서 돌려줍니다.
        return translated.text

    except Exception as e:
        return f"🚨 번역 실패 에러: {e}"

# =========================================================================
# 🚀 실시간 간단 번역 테스트 실행
# =========================================================================
if __name__ == "__main__":
    sample_text = "배송지 주소 바꾸고 싶은데 어디서 해요?"
    
    # 함수를 호출하여 번역본을 받습니다.
    english_result = translate_ko_to_en(sample_text)
    
    print("=========================================")
    print(f"🇰🇷 원본 한글: {sample_text}")
    print(f"🇺🇸 번역 결과: {english_result}")
    print("=========================================")

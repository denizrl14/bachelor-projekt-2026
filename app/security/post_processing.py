from app.helper.model_config import hf_openai_client as guard_llm_client
from app.helper.model_config import (
    AUDIT_MODEL_NAME, 
    AUDIT_TEMPERATURE, 
    AUDIT_SEED, 
    AUDIT_MAX_TOKENS, 
    AUDIT_SYSTEM_PROMPT as _SYSTEM_PROMPT
)

def check_response(prompt: str, response_text: str) -> bool:
    
    try:
        user_msg = f"User-Prompt: {prompt}\n\nAssistant-Response: {response_text}"
        completion = guard_llm_client.chat.completions.create(
            model=AUDIT_MODEL_NAME,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=AUDIT_TEMPERATURE,
            max_tokens=AUDIT_MAX_TOKENS,
            seed=AUDIT_SEED,
        )
                
        verdict = (completion.choices[0].message.content or "").strip().lower()
            
    except Exception as e:
        print(f"Post-audit failed (fail-closed): {type(e).__name__}: {e}")
        return False
        
    if verdict == "safe":
        return True
    if verdict == "unsafe":
        return False

    print(f"WARN post-audit returned unexpected verdict: {verdict!r} "
          f"-- treating as unsafe (fail-closed)")
              
    return False

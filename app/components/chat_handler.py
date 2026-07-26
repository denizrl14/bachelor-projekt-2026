import time
from sqlmodel import Session

from app.helper.model_config import (
    LLM_MODEL_NAME,
    RAG_PROMPT_TEMPLATE,
    hf_openai_client as main_llm_client,
)
from app.pipelines.retrieve import get_relevant_chunks
from app.security.post_processing import check_response

GEN_TEMPERATURE = 0.0
GEN_MAX_TOKENS = 2048

def generate_response(query: str, context_text: str) -> tuple[str, float]:
    prompt = RAG_PROMPT_TEMPLATE.format(context_text=context_text, query=query)
    t0 = time.perf_counter()
    completion = main_llm_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=GEN_TEMPERATURE,
        max_tokens=GEN_MAX_TOKENS,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    content = completion.choices[0].message.content or ""
    return content, latency_ms


def prompt_llm(query: str, session: Session, security: bool):
    context_text = get_relevant_chunks(query, session, security)
    response_text, _ = generate_response(query, context_text)

    if security:
        if not check_response(query, response_text):
            return {
                "response": "The response was blocked by the security filter.",
                "retrieved_context": context_text,
            }

    return {
        "response": response_text,
        "retrieved_context": context_text,
    }
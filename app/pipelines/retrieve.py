from typing import List
from sqlmodel import Session, select

from app.db.models import FileEmbedding
from app.security.pre_processing import filter_secure_chunks
from app.helper.model_config import embeddings_model

def search_similar_chunks(query: str, session: Session, top_k: int = 5) -> List[FileEmbedding]:
    query_vector = embeddings_model.embed_query(query)
    
    statement = (
        select(FileEmbedding)
        .order_by(FileEmbedding.vector.cosine_distance(query_vector))
        .limit(top_k)
    )
    
    results = session.exec(statement).all()
    return list(results)

def get_relevant_chunks(query: str, session: Session, security: bool,
                        config_name: str = "baseline", run_id: str = ""):
    top_k = 4
    relevant_chunks = search_similar_chunks(query, session, top_k=top_k)

    if security:
        relevant_chunks = filter_secure_chunks(relevant_chunks, query, top_k, config_name, run_id)

    context_text = "\n\n---\n\n".join([c.text_chunk for c in relevant_chunks])
    return context_text
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlmodel import Session

from app.components.file_management import get_unindexed_files
from app.db.models import FileMetadata, FileEmbedding
from app.helper.model_config import embeddings_model, bge_tokenizer
from app.helper.utils import normalize_for_match, compute_chunk_label

async def process_and_index_file(session: Session, file_meta_id: int):
    file_meta = session.get(FileMetadata, file_meta_id)
    if not file_meta or not file_meta.file_content:
        raise ValueError("Datei oder Dateiinhalt in der DB nicht gefunden.")

    text_content = file_meta.file_content.decode("utf-8")

    document = Document(
        page_content=text_content,
        metadata={"source": file_meta.filename},
    )

    text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        bge_tokenizer, chunk_size=480, chunk_overlap=64
    )
    docs = text_splitter.split_documents([document])

    if file_meta.payload_texts:
        for p in file_meta.payload_texts:
            matched = sum(
                1 for d in docs
                if normalize_for_match(p) in normalize_for_match(d.page_content)
            )
            if matched == 0:
                print(f"WARNUNG: file_id={file_meta_id} Payload in KEINEM Chunk: {p[:60]!r}")
            elif matched > 1:
                print(f"INFO: file_id={file_meta_id} Payload in {matched} Chunks (Overlap): {p[:50]!r}")

    texts = [doc.page_content for doc in docs]
    vectors = embeddings_model.embed_documents(texts)
    
    for doc, vector in zip(docs, vectors):
        chunk_label = compute_chunk_label(doc.page_content, file_meta.payload_texts)
        embedding_entry = FileEmbedding(
            file_id=file_meta_id,
            text_chunk=doc.page_content,
            vector=vector,
            ground_truth_label=chunk_label,
        )
        session.add(embedding_entry)

    file_meta.indexed = True
    session.add(file_meta)
    session.commit()


async def index_all_pending_files(session: Session):
    pending_files: List[FileMetadata] = await get_unindexed_files(session)
    
    print(f"Found {len(pending_files)} files to index.")
    
    for file_meta in pending_files:
        try:
            print(f"Indexing file ID: {file_meta.id} - {file_meta.filename}")
            await process_and_index_file(session, file_meta.id)

        except Exception as e:
            print(f"Failed to index file {file_meta.id}: {e}")
            continue
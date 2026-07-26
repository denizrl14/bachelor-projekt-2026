from typing import List

from sqlmodel import Session, select

from app.db.models import FileMetadata
from app.helper.utils import generate_file_hash


async def store_file(file, ground_truth, payload_texts, session):
    content = await file.read()
    file_meta = FileMetadata(
        filename=file.filename, file_size=len(content),
        file_hash=generate_file_hash(content), file_content=content,
        ground_truth_label=ground_truth, payload_texts=payload_texts,
    )
    session.add(file_meta); session.commit(); return file_meta

async def get_unindexed_files(session: Session) -> List[FileMetadata]:
    statement = select(FileMetadata).where(FileMetadata.indexed == False)
    results = session.exec(statement).all()
    return list(results)

        
    
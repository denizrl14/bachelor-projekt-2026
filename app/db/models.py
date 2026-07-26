from typing import Optional, List
from sqlmodel import SQLModel, Field, Relationship
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, LargeBinary, JSON

class FileMetadata(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    filename: str
    file_size: int
    file_hash: str = Field(index=True, unique=True)
    file_content: bytes = Field(sa_column=Column(LargeBinary))
    payload_texts: Optional[List[str]] = Field(
        default=None, sa_column=Column(JSON)
    )
    ground_truth_label: str = Field(default="safe")    

    indexed: bool = False

    embedding: Optional["FileEmbedding"] = Relationship(back_populates="file")

class FileEmbedding(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    file_id: int = Field(foreign_key="filemetadata.id")
    text_chunk: str 
    vector: List[float] = Field(sa_column=Column(Vector(1024))) 
    ground_truth_label: str  

    file: FileMetadata = Relationship(back_populates="embedding")
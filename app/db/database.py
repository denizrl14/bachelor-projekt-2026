import os

from dotenv import load_dotenv
from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine

load_dotenv()

DATABASE_URL = os.environ.get("DB_CONNECTION_STRING")

engine = create_engine(DATABASE_URL, echo=False)

def create_db_and_tables():
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    SQLModel.metadata.create_all(engine)
    with engine.connect() as conn:
        conn.execute(text(
            "ALTER TABLE filemetadata ADD COLUMN IF NOT EXISTS payload_text VARCHAR"
        ))
        conn.commit()

def get_session():
    with Session(engine) as session:
        yield session
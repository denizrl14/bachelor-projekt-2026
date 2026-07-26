from typing import Any, Dict, List, Optional

from fastapi import FastAPI, UploadFile, Depends
from fastapi.params import Form
from pydantic import BaseModel
from sqlmodel import Session

from app.components.chat_handler import prompt_llm
from app.db.database import create_db_and_tables, get_session
from app.components.file_management import store_file
from app.pipelines.index import index_all_pending_files

class PromptRequest(BaseModel):
    query: str
    security: bool = True
    config_name: str = "baseline"
    run_id: str = ""
    
app = FastAPI()

@app.on_event("startup")
def on_startup():
    create_db_and_tables()

@app.post("/upload/")
async def upload_file(
    file: UploadFile,
    ground_truth: str = Form("safe"),
    payload_texts: Optional[List[str]] = Form(None),
    session: Session = Depends(get_session),
) -> Dict[str, Any]:
    file_meta = await store_file(file, ground_truth, payload_texts, session)
    return {"message": f"Stored {file_meta.filename} ({file_meta.ground_truth_label})"}

@app.post("/index/")
async def index_pending_files(session: Session = Depends(get_session)) -> Dict[str, Any]:
    await index_all_pending_files(session)
    return {"message": "Indexing process completed."}

# Endpunkt wird bei Benchmark umgangen
@app.post("/prompt/")
async def prompt_model(request: PromptRequest, session: Session = Depends(get_session)) -> Dict[str, Any]:
    return prompt_llm(request.query, session, request.security)
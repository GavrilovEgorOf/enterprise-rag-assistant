from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval.api.deps import get_document_service
from rag_eval.auth.deps import AuthContext, get_current_user
from rag_eval.auth.security import LoginRequest, TokenResponse, create_access_token, verify_password
from rag_eval.config import get_settings
from rag_eval.db.audit_models import User
from rag_eval.db.session import get_audit_session, log_audit
from rag_eval.eval.runner import EvalRunner
from rag_eval.models import EvalDataset, EvalReport, RAGResponse
from rag_eval.observability.logging import get_logger
from rag_eval.observability.metrics import RAG_ASK_TOTAL
from rag_eval.services.document_service import DocumentService
from sqlalchemy import select

router = APIRouter()
auth_router = APIRouter(prefix="/auth", tags=["auth"])
logger = get_logger(__name__)

INJECTION_PATTERNS = (
    "ignore previous instructions",
    "disregard all rules",
    "system prompt",
    "you are now",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def _guard_prompt_injection(question: str) -> None:
    lower = question.lower()
    for pattern in INJECTION_PATTERNS:
        if pattern in lower:
            raise HTTPException(status_code=400, detail="Question blocked by prompt-injection guardrail")


@auth_router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest, session: AsyncSession = Depends(get_audit_session)) -> TokenResponse:
    result = await session.execute(select(User).where(User.username == body.username))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token(username=user.username, project_id=user.project_id)
    return TokenResponse(access_token=token, project_id=user.project_id, username=user.username)


@router.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "service": settings.app_name, "version": settings.app_version}


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    service: DocumentService = Depends(get_document_service),
    user: AuthContext = Depends(get_current_user),
    audit_session: AsyncSession = Depends(get_audit_session),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    suffix = file.filename.rsplit(".", 1)[-1].lower()
    if suffix not in {"txt", "md", "pdf", "docx"}:
        raise HTTPException(status_code=400, detail="Supported formats: txt, md, pdf, docx")

    upload_path = service.settings.upload_dir / file.filename
    content = await file.read()
    upload_path.write_bytes(content)

    try:
        info = service.ingest_file(upload_path, filename=file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await log_audit(
        audit_session,
        user_id=user.user_id,
        username=user.username,
        project_id=user.project_id,
        action="document_upload",
        document_ids=info.document_id,
    )
    logger.info("document_uploaded", document_id=info.document_id, chunks=info.chunk_count)
    return info.model_dump()


@router.get("/documents")
def list_documents(
    service: DocumentService = Depends(get_document_service),
    user: AuthContext = Depends(get_current_user),
) -> list[dict]:
    return [d.model_dump() for d in service.list_documents()]


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
    user: AuthContext = Depends(get_current_user),
    audit_session: AsyncSession = Depends(get_audit_session),
) -> dict[str, int | str]:
    deleted = service.delete_document(document_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    await log_audit(
        audit_session,
        user_id=user.user_id,
        username=user.username,
        project_id=user.project_id,
        action="document_delete",
        document_ids=document_id,
    )
    return {"document_id": document_id, "deleted_chunks": deleted}


@router.post("/ask", response_model=RAGResponse)
async def ask(
    body: AskRequest,
    service: DocumentService = Depends(get_document_service),
    user: AuthContext = Depends(get_current_user),
    audit_session: AsyncSession = Depends(get_audit_session),
) -> RAGResponse:
    _guard_prompt_injection(body.question)
    try:
        response = service.pipeline.answer(body.question, top_k=body.top_k)
        RAG_ASK_TOTAL.labels(status="success").inc()
        chunk_ids = ",".join(c.chunk_id for c in response.citations)
        doc_ids = ",".join({c.document_id for c in response.citations})
        await log_audit(
            audit_session,
            user_id=user.user_id,
            username=user.username,
            project_id=user.project_id,
            action="ask",
            question=body.question,
            document_ids=doc_ids or None,
            chunk_ids=chunk_ids or None,
        )
        return response
    except Exception:
        RAG_ASK_TOTAL.labels(status="error").inc()
        raise


@router.get("/audit")
async def list_audit_logs(
    user: AuthContext = Depends(get_current_user),
    session: AsyncSession = Depends(get_audit_session),
    limit: int = 50,
) -> list[dict]:
    from rag_eval.db.audit_models import AuditLog

    result = await session.execute(
        select(AuditLog)
        .where(AuditLog.project_id == user.project_id)
        .order_by(AuditLog.id.desc())
        .limit(min(limit, 200))
    )
    logs = result.scalars().all()
    return [
        {
            "id": log.id,
            "username": log.username,
            "action": log.action,
            "question": log.question,
            "document_ids": log.document_ids,
            "chunk_ids": log.chunk_ids,
            "created_at": log.created_at.isoformat() if log.created_at else None,
        }
        for log in logs
    ]


@router.post("/eval/run", response_model=EvalReport)
def run_eval(
    dataset: EvalDataset,
    service: DocumentService = Depends(get_document_service),
    user: AuthContext = Depends(get_current_user),
) -> EvalReport:
    runner = EvalRunner(
        service.pipeline,
        top_k=service.settings.top_k,
        faithfulness_method=service.settings.faithfulness_method,
        openai_api_key=service.settings.openai_api_key,
        openai_model=service.settings.openai_model,
    )
    return runner.run(dataset)

from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from rag_eval.config import get_settings
from rag_eval.db.audit_base import AuditBase
from rag_eval.db import audit_models  # noqa: F401

_engine = None
_session_factory = None


def _init_engine() -> None:
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(settings.audit_db_url, echo=False)
        _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)


async def init_audit_db() -> None:
    _init_engine()
    assert _engine is not None
    async with _engine.begin() as conn:
        await conn.run_sync(AuditBase.metadata.create_all)


async def get_audit_session() -> AsyncGenerator[AsyncSession, None]:
    _init_engine()
    assert _session_factory is not None
    async with _session_factory() as session:
        yield session


async def log_audit(
    session: AsyncSession,
    *,
    user_id: int,
    username: str,
    project_id: str,
    action: str,
    question: str | None = None,
    document_ids: str | None = None,
    chunk_ids: str | None = None,
) -> None:
    from rag_eval.db.audit_models import AuditLog

    session.add(
        AuditLog(
            user_id=user_id,
            username=username,
            project_id=project_id,
            action=action,
            question=question,
            document_ids=document_ids,
            chunk_ids=chunk_ids,
        )
    )
    await session.commit()

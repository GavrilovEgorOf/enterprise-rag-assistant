from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app

from rag_eval.api.routes import auth_router, router
from rag_eval.config import get_settings
from rag_eval.db.seed import seed_default_user
from rag_eval.db.session import get_audit_session, init_audit_db
from rag_eval.observability.logging import setup_logging

FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    setup_logging(level=settings.log_level, json_logs=settings.log_json)
    await init_audit_db()
    async for session in get_audit_session():
        await seed_default_user(session)
        break
    yield


settings = get_settings()
app = FastAPI(
    title="Enterprise RAG Assistant",
    description=(
        "Production-oriented RAG knowledge base with document upload, vector search, "
        "citations, evals, authentication, and audit logs."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix="/api/v1")
app.include_router(router, prefix="/api/v1")
app.mount("/metrics", make_asgi_app())

if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

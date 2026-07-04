from functools import lru_cache

from rag_eval.config import get_settings
from rag_eval.services.document_service import DocumentService


@lru_cache
def get_document_service() -> DocumentService:
    return DocumentService(get_settings())

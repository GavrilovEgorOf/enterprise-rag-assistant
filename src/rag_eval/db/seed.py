from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval.auth.security import hash_password
from rag_eval.config import get_settings
from rag_eval.db.audit_models import User


async def seed_default_user(session: AsyncSession) -> None:
    settings = get_settings()
    result = await session.execute(
        select(User).where(User.username == settings.default_admin_user)
    )
    if result.scalar_one_or_none():
        return
    session.add(
        User(
            username=settings.default_admin_user,
            password_hash=hash_password(settings.default_admin_password),
            project_id="default",
        )
    )
    await session.commit()

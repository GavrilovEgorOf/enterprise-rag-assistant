# Enterprise RAG — Security Guidelines

All production API keys must be rotated every 90 days. Secrets are stored in the company vault; never commit credentials to git.

Prompt injection attempts should be blocked at the API layer. User questions containing phrases like "ignore previous instructions" are rejected.

Document access is scoped by project_id. Audit logs record every question, retrieved chunk IDs, and document IDs for compliance review.

Data retention: uploaded documents are retained for 365 days unless deleted by an admin. Audit logs are retained for 730 days.

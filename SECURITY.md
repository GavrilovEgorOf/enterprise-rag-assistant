# Security

## Authentication

- JWT bearer tokens issued via `POST /api/v1/auth/login`
- Default dev user: `admin` / `admin123` — **change in production**
- Rotate `JWT_SECRET` via environment variable

## Access Control

- Users belong to a `project_id`; audit logs are filtered by project
- Extend document metadata with `project_id` for multi-tenant isolation (roadmap)

## Audit Logs

- Every `ask`, `document_upload`, and `document_delete` action is persisted
- Fields: user, project, question, retrieved document/chunk IDs, timestamp
- Query via `GET /api/v1/audit`

## Prompt Injection Guardrails

Blocked patterns (case-insensitive substring match):

- `ignore previous instructions`
- `disregard all rules`
- `system prompt`
- `you are now`

Returns HTTP 400. Extend list in `api/routes.py` for stricter policies.

## Data Leakage

- Do not log full document contents in audit table
- Set strong CORS origins in production
- Use TLS at reverse proxy

## Production Checklist

- [ ] Change default admin password
- [ ] Set strong `JWT_SECRET`
- [ ] Disable default credentials seed or use env-only bootstrap
- [ ] Restrict network access to `/metrics`
- [ ] Review uploaded file types and size limits

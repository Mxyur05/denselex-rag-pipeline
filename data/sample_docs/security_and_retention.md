# Security and Data Retention Policy

## Secret Management and Key Rotation
API keys, database credentials, and webhook signing secrets must never be committed to Git repositories. Production API keys rotate every 90 days through the vault automation job, and emergency revocations must finish within 15 minutes of a confirmed leak.

## Encryption and Audit Logging
All customer and internal documents are encrypted in transit using TLS 1.3 and at rest using AES-256. Immutable audit logs for document ingestion, deletions, and query access are retained for 365 days before automated cold-storage archival.

## Access Reviews
Quarterly RBAC access reviews happen during the first full week of January, April, July, and October. Unapproved service accounts older than 30 days are automatically disabled.

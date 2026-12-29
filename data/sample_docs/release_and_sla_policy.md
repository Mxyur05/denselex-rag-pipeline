# Release and SLA Policy

## Service Level Targets
Tier-1 production APIs carry a 99.95% monthly uptime SLA measured excluding scheduled maintenance. Scheduled maintenance windows run on Sundays from 02:00 to 04:00 IST with at least 72 hours advance notice.

## Canary Rollback Thresholds
Every production release ships to 10% canary traffic for 20 minutes before full rollout. Automated rollback triggers immediately if HTTP 5xx error rate exceeds 1.5% or if p95 query latency rises above 1800 milliseconds for 5 consecutive minutes.

## Release Tagging
Stable releases use semantic versioning tags such as v0.1.0, accompanied by changelog entries summarizing retrieval quality, schema changes, and migration notes.

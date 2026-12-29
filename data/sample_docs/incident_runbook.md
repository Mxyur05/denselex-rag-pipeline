# Gateway Incident Runbook

## Budget Rate Limit Errors (ERR-429-BUDGET)
When downstream clients receive ERR-429-BUDGET, the per-team token bucket has exhausted its rolling minute allocation. Check the active Redis bucket quota, verify no batch loop is retrying unbuffered prompts, and confirm whether temporary burst approval is authorized by the Platform Lead. Temporary quota increases expire automatically after 60 minutes.

## Upstream Provider Failures (ERR-503-UPSTREAM)
Error code ERR-503-UPSTREAM signals that both the primary OpenAI route and the secondary Anthropic route failed health probes. The gateway opens the circuit breaker for a 30-second cooldown and fails over eligible low-risk requests to the local Ollama fallback cluster. Page the SRE on-call engineer if the cooldown triggers three times within 10 minutes.

## Escalation Ladder
P1 outages require acknowledgment within 5 minutes and a status update every 15 minutes until resolved. P2 degradations require acknowledgment within 30 minutes. Post-incident reviews must be completed within 48 hours of service restoration and archived in the engineering wiki.

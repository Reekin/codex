# Persisted Context Recovery

## Goal

Complete a Responses WebSocket turn when the service cannot replay its saved context.

## Non-Goals

No history filtering, model routing, HTTP changes or independent retry loop.

## Stable Contract

- **REQ-1**: Treat a WebSocket error with code `unsupported_persisted_item_context` and
  parameter `previous_response_id` like a missing previous response. Within the existing
  retry budget, send full input without the rejected ID and deliver the recovered answer.
- **REQ-2**: Preserve ordinary invalid-request handling for other parameters and codes.
  This transparent error fix needs no feature flag.

## Portability Constraints

MUST use structured error fields and the native missing-response recovery path, preserving
server retry hints and the normal request preparation pipeline.

## Adapter Seams

WebSocket error classification, connection invalidation and full-input reconstruction.

## P0 Acceptance

- REQ-1: In the packaged app-server smoke case `persisted_context_recovery`, reject a
  continuation after a successful response. Capture the full retry with both prompts and
  the prior answer and verify a single completed answer.
- REQ-2: Exercise the production error mapper with a different parameter and an unrelated
  code. Both remain HTTP bad requests.

## Integration Contract

Run the smoke case alongside final-answer recovery. Respect stream retry limits and leave
compaction and request preparation in charge of input. Packaging belongs to integration.

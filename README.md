# gemini-web2api (Pure Claude / Anthropic Messages API Edition v8)

Lightweight, zero-bloat single-binary Go gateway that exposes the official **Anthropic Messages API** (`/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/v1/models/{id}`) backed by **Gemini Web** (Google AI Pro multi-account rotation) and **Google AI Studio** (official Gemini Developer API with smart cooldowns and bidirectional Anthropic <-> Gemini translation).

## Key Features (v1.4.1-claude-v8)

- **Pure Claude / Anthropic Only**: No OpenAI/Antigravity bloat; ultra-light single Windows `.exe` with low idle RAM.
- **v8 Efficiency & Resilience Optimizations**:
  - **Smart Tool Bypass (`smart_tool_bypass: true`)**: Skips sending tool definitions on plain informational/Q&A turns (`tool_choice: auto`, no `tool_use`/`tool_result` history, no file/code/command/tool intent), cutting payload size while keeping tools intact for any action prompt.
  - **Ultra-Compact Tool Index & System Prompt Compaction**: Formats active tool lists as tight `name(param:type*) - desc` signatures and strips redundant `<system-reminder>` boilerplate and extra blank lines.
  - **Key-Level 429 Cooldown & Fast-Fail Timeouts**: Two `429` responses across distinct models within 15s places that AI Studio key in a 60s cooldown and immediately falls back to Gemini Web Pro when all keys are exhausted (`ai_studio_fallback_to_web: true`); configurable first-byte header timeouts (`ai_studio_attempt_timeout_sec: 12`, `ai_studio_gemma_timeout_sec: 8`) prevent 503 hangs without interrupting active streams.
  - **Startup Cookie Auto-Refresh & Re-Discovery**: Automatically refreshes cookies and re-runs `otAQ7b` discovery once at startup if `capacity <= 1` or `has_xsrf == false`.
  - **Clean Live Model Roster & CMD Request Logs**: Removes deprecated models, updates default `ai_studio_haiku_models`, and suppresses noisy `< 400` logs for `POST /v1/messages/count_tokens` and `HEAD /api/hello`.
- **Bidirectional Anthropic <-> Gemini Spec Engine (`internal/aistudio`)**:
  - Strict JSON Schema Sanitizer (`$schema`, `additionalProperties`, `exclusiveMinimum`, `const -> enum`, `oneOf -> anyOf`, nullable unions).
  - Native Gemini Tool Calling (`functionDeclarations`, `toolConfig`, `functionCall` -> `tool_use` SSE blocks, batched `functionResponse`, and `thoughtSignature` caching) when `"ai_studio_strip_tools": false`.
  - Accurate `finishReason -> stop_reason` (`end_turn`, `max_tokens`, `refusal`, `tool_use`) and `maxOutputTokens` / `stopSequences` forwarding.
  - Multimodal `image` and `document` (PDF) `inlineData` support with automatic Gemma skip on PDFs and automatic Gemini Web -> AI Studio multimodal fallback.
- **Multi-Account & Multi-Key Resilience**:
  - Multiple Google AI Pro cookie files (`cookie_files`) with automatic 9-minute cookie refresh and `temporary_chats: true`.
  - Multiple Google AI Studio API keys (`ai_studio_api_keys`) with round-robin rotation, key-level and per-(key, model) smart cooldowns (`429`/`503`/`404`), and session auto-disable on `401`/`402`.

## Quick Start

1. Copy `config.example.json` to `config.json` and add your local cookie paths and/or AI Studio API keys.
2. Build or run:
   ```bash
   go test ./...
   GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X main.Version=v1.4.1-claude-v8" -o gemini-web2api.exe .
   ```
3. Point Claude Desktop (Gateway mode) or Claude Code to `http://127.0.0.1:8081`.
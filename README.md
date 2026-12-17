# gemini-web2api (Pure Claude / Anthropic Messages API Edition v7)

Lightweight, zero-bloat single-binary Go gateway that exposes the official **Anthropic Messages API** (`/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/v1/models/{id}`) backed by **Gemini Web** (Google AI Pro multi-account rotation) and **Google AI Studio** (official Gemini Developer API with smart cooldowns and bidirectional Anthropic <-> Gemini translation).

## Key Features (v1.4.1-claude-v7)

- **Pure Claude / Anthropic Only**: No OpenAI/Antigravity bloat; ultra-light (~12.7 MB Windows `.exe`, ~18.5 MB idle RAM).
- **Bidirectional Anthropic <-> Gemini Spec Engine (`internal/aistudio`)**:
  - Strict JSON Schema Sanitizer (`$schema`, `additionalProperties`, `exclusiveMinimum`, `const -> enum`, `oneOf -> anyOf`, nullable unions).
  - Native Gemini Tool Calling (`functionDeclarations`, `toolConfig`, `functionCall` -> `tool_use` SSE blocks, batched `functionResponse`, and `thoughtSignature` caching) when `"ai_studio_strip_tools": false`.
  - Accurate `finishReason -> stop_reason` (`end_turn`, `max_tokens`, `refusal`, `tool_use`) and `maxOutputTokens` / `stopSequences` forwarding.
  - Multimodal `image` and `document` (PDF) `inlineData` support with automatic Gemma skip on PDFs and automatic Gemini Web -> AI Studio multimodal fallback.
- **Multi-Account & Multi-Key Resilience**:
  - Multiple Google AI Pro cookie files (`cookie_files`) with automatic 9-minute cookie refresh and `temporary_chats: true`.
  - Multiple Google AI Studio API keys (`ai_studio_api_keys`) with round-robin rotation, per-(key, model) smart cooldowns (`429`/`503`/`404`), and session auto-disable on `401`/`402`.

## Quick Start

1. Copy `config.example.json` to `config.json` and add your local cookie paths and/or AI Studio API keys.
2. Build or run:
   ```bash
   go test ./internal/aistudio/... ./internal/format/...
   GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X main.Version=v1.4.1-claude-v7" -o gemini-web2api.exe .
   ```
3. Point Claude Desktop (Gateway mode) or Claude Code to `http://127.0.0.1:8081`.

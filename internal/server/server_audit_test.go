package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/gemini"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) Do(req *http.Request) (*http.Response, error) {
	return f(req)
}

func newTestApp(cfg config.Config) *App {
	cfg.LogRequests = false
	cfg.RetryAttempts = 1
	cfg.RetryDelaySec = 0
	return New(cfg, "test-audit")
}

func TestAuthAndHeaders(t *testing.T) {
	cfg := config.Default()
	cfg.APIKeys = []string{"sk-secret-1", ""}

	app := newTestApp(cfg)
	h := app.Handler()

	// Missing API key -> 401 with exact Anthropic error JSON shape
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401, got %d: %s", rec.Code, rec.Body.String())
	}
	var errResp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("invalid 401 json: %v", err)
	}
	if errResp["type"] != "error" {
		t.Fatalf("expected top-level type=error, got %v", errResp)
	}
	errObj, _ := errResp["error"].(map[string]any)
	if errObj["type"] != "authentication_error" || errObj["message"] != "invalid api key" {
		t.Fatalf("unexpected error object: %v", errObj)
	}

	// Empty Bearer token must NOT match empty string in APIKeys
	reqEmpty := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	reqEmpty.Header.Set("Authorization", "Bearer ")
	recEmpty := httptest.NewRecorder()
	h.ServeHTTP(recEmpty, reqEmpty)
	if recEmpty.Code != http.StatusUnauthorized {
		t.Fatalf("expected empty bearer to fail with 401, got %d", recEmpty.Code)
	}

	// Valid x-api-key + anthropic-version + anthropic-beta -> 200
	reqKey := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	reqKey.Header.Set("x-api-key", "sk-secret-1")
	reqKey.Header.Set("anthropic-version", "2023-06-01")
	reqKey.Header.Set("anthropic-beta", "pdfs-2024-09-25,interleaved-thinking-2025-05-14")
	recKey := httptest.NewRecorder()
	h.ServeHTTP(recKey, reqKey)
	if recKey.Code != http.StatusOK {
		t.Fatalf("expected 200 with x-api-key, got %d: %s", recKey.Code, recKey.Body.String())
	}

	// Valid Authorization: bearer (case-insensitive) -> 200
	reqBearer := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	reqBearer.Header.Set("Authorization", "bearer sk-secret-1")
	recBearer := httptest.NewRecorder()
	h.ServeHTTP(recBearer, reqBearer)
	if recBearer.Code != http.StatusOK {
		t.Fatalf("expected 200 with bearer token, got %d: %s", recBearer.Code, recBearer.Body.String())
	}

	// /api/hello GET and HEAD bypass auth
	reqHello := httptest.NewRequest(http.MethodGet, "/api/hello", nil)
	recHello := httptest.NewRecorder()
	h.ServeHTTP(recHello, reqHello)
	if recHello.Code != http.StatusOK || !strings.Contains(recHello.Body.String(), `"hello"`) {
		t.Fatalf("unexpected /api/hello GET: %d %s", recHello.Code, recHello.Body.String())
	}

	reqHead := httptest.NewRequest(http.MethodHead, "/api/hello", nil)
	recHead := httptest.NewRecorder()
	h.ServeHTTP(recHead, reqHead)
	if recHead.Code != http.StatusOK || recHead.Body.Len() != 0 {
		t.Fatalf("unexpected /api/hello HEAD: %d %q", recHead.Code, recHead.Body.String())
	}

	// CORS preflight
	reqOpt := httptest.NewRequest(http.MethodOptions, "/v1/messages", nil)
	recOpt := httptest.NewRecorder()
	h.ServeHTTP(recOpt, reqOpt)
	if recOpt.Code != http.StatusNoContent {
		t.Fatalf("expected 204 OPTIONS, got %d", recOpt.Code)
	}
}

func TestModelsRoutesAndShapes(t *testing.T) {
	app := newTestApp(config.Default())
	h := app.Handler()

	// GET /v1/models
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}

	var listResp struct {
		Data    []map[string]any `json:"data"`
		HasMore bool             `json:"has_more"`
		FirstID string           `json:"first_id"`
		LastID  string           `json:"last_id"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("invalid models json: %v", err)
	}
	if len(listResp.Data) == 0 || listResp.HasMore || listResp.FirstID == "" || listResp.LastID == "" {
		t.Fatalf("unexpected models list shape: %+v", listResp)
	}
	first := listResp.Data[0]
	if first["type"] != "model" || first["display_name"] == nil || first["created_at"] == nil {
		t.Fatalf("model entry missing Anthropic fields: %+v", first)
	}

	// GET /v1/models/{id} known mapped model
	reqOne := httptest.NewRequest(http.MethodGet, "/v1/models/claude-sonnet-4-5", nil)
	recOne := httptest.NewRecorder()
	h.ServeHTTP(recOne, reqOne)
	if recOne.Code != http.StatusOK {
		t.Fatalf("expected 200 for claude-sonnet-4-5, got %d: %s", recOne.Code, recOne.Body.String())
	}

	// GET /v1/models/{id} unknown model -> 404 not_found_error
	reqMissing := httptest.NewRequest(http.MethodGet, "/v1/models/nonexistent-xyz", nil)
	recMissing := httptest.NewRecorder()
	h.ServeHTTP(recMissing, reqMissing)
	if recMissing.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for unknown model, got %d: %s", recMissing.Code, recMissing.Body.String())
	}
	var errResp map[string]any
	_ = json.Unmarshal(recMissing.Body.Bytes(), &errResp)
	if errResp["type"] != "error" || errResp["error"].(map[string]any)["type"] != "not_found_error" {
		t.Fatalf("expected Anthropic 404 not_found_error, got %v", errResp)
	}
}

func TestRequestValidationAndBodyLimit(t *testing.T) {
	app := newTestApp(config.Default())
	h := app.Handler()

	cases := []struct {
		name       string
		path       string
		body       string
		wantStatus int
		wantType   string
	}{
		{
			name:       "malformed json",
			path:       "/v1/messages",
			body:       "{bad",
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "null json",
			path:       "/v1/messages",
			body:       "null",
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "missing max_tokens on messages",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "non-positive max_tokens",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":0,"messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "empty messages array",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":100,"messages":[]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "system role inside messages",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":100,"messages":[{"role":"system","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "thinking budget below 1024",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":512},"messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "max_tokens not greater than thinking budget",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":2048,"thinking":{"type":"enabled","budget_tokens":2048},"messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "thinking with temperature != 1",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":4096,"temperature":0.5,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "thinking with forced tool_choice",
			path:       "/v1/messages",
			body:       `{"model":"claude-sonnet-4-6","max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1024},"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]}`,
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "count_tokens allows omitted max_tokens",
			path:       "/v1/messages/count_tokens",
			body:       `{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hello world"}]}`,
			wantStatus: http.StatusOK,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewBufferString(tc.body))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("expected %d, got %d: %s", tc.wantStatus, rec.Code, rec.Body.String())
			}
			if tc.wantType != "" {
				var errResp map[string]any
				_ = json.Unmarshal(rec.Body.Bytes(), &errResp)
				if errResp["type"] != "error" || errResp["error"].(map[string]any)["type"] != tc.wantType {
					t.Fatalf("expected error type %s, got %v", tc.wantType, errResp)
				}
			}
		})
	}

	// 43 MB JSON payload (simulating a 32 MB raw attachment in base64) must NOT return 413
	bigB64 := strings.Repeat("A", 43*1024*1024)
	payload := `{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":[{"type":"text","text":"` + bigB64 + `"}]}]}`
	req43 := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", strings.NewReader(payload))
	rec43 := httptest.NewRecorder()
	h.ServeHTTP(rec43, req43)
	if rec43.Code != http.StatusOK {
		t.Fatalf("expected 43MB payload to pass count_tokens with 200, got %d: %s", rec43.Code, rec43.Body.String())
	}

	// > 64 MB payload must return 413 request_too_large
	tooBig := strings.Repeat("A", (64<<20)+1024)
	req65 := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", strings.NewReader(tooBig))
	rec65 := httptest.NewRecorder()
	h.ServeHTTP(rec65, req65)
	if rec65.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for >64MB body, got %d: %s", rec65.Code, rec65.Body.String())
	}
	var err413 map[string]any
	_ = json.Unmarshal(rec65.Body.Bytes(), &err413)
	if err413["type"] != "error" || err413["error"].(map[string]any)["type"] != "request_too_large" {
		t.Fatalf("expected request_too_large error shape, got %v", err413)
	}
}

func TestMultimodalFallbackStreamAndNonStreamAndPDFSkipGemma(t *testing.T) {
	var seenModels []string
	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Record model path segment
		parts := strings.Split(r.URL.Path, "/models/")
		if len(parts) == 2 {
			modelPart := strings.Split(parts[1], ":")[0]
			seenModels = append(seenModels, modelPart)
		}
		if strings.Contains(r.URL.RawQuery, "alt=sse") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"PDF stream ok\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":20,\"candidatesTokenCount\":5}}\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"PDF non-stream ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":5}}`))
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaTestKey"}
	cfg.AIStudioHaikuModels = []string{"gemma-4-31b-it", "gemini-2.5-flash"}
	cfg.AIStudioFallbackToWeb = false

	app := newTestApp(cfg)
	// Mock Gemini Web returning HTTP 502 (failure on upload/generate)
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusBadGateway,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader("bad gateway")),
		}, nil
	})
	h := app.Handler()

	pdfB64 := base64.StdEncoding.EncodeToString([]byte("%PDF-1.4\n%test"))
	makePDFBody := func(stream bool, withTool bool) string {
		toolsJSON := ""
		if withTool {
			toolsJSON = `,"tools":[{"name":"Lookup","description":"Lookup","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]`
		}
		streamStr := "false"
		if stream {
			streamStr = "true"
		}
		return `{"model":"claude-sonnet-4-6","max_tokens":128,"stream":` + streamStr + toolsJSON + `,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"` + pdfB64 + `"}},{"type":"text","text":"Summarize"}]}]}`
	}

	// 1. Non-streaming Sonnet + PDF falls back to AI Studio and skips Gemma
	seenModels = nil
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(makePDFBody(false, false))))
	if rec1.Code != http.StatusOK || !strings.Contains(rec1.Body.String(), "PDF non-stream ok") {
		t.Fatalf("non-stream multimodal fallback failed: %d %s", rec1.Code, rec1.Body.String())
	}
	for _, m := range seenModels {
		if strings.HasPrefix(m, "gemma") {
			t.Fatalf("PDF request must skip gemma model, saw %v", seenModels)
		}
	}

	// 2. Streaming Sonnet + PDF WITHOUT tools (streamAnthropicLive path!) falls back to AI Studio
	seenModels = nil
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(makePDFBody(true, false))))
	if rec2.Code != http.StatusOK {
		t.Fatalf("stream (no tools) multimodal fallback failed: %d %s", rec2.Code, rec2.Body.String())
	}
	sse2 := rec2.Body.String()
	if !strings.Contains(sse2, "event: message_start") || !strings.Contains(sse2, "PDF stream ok") || !strings.Contains(sse2, "event: message_stop") {
		t.Fatalf("unexpected SSE output on stream fallback: %s", sse2)
	}
	for _, m := range seenModels {
		if strings.HasPrefix(m, "gemma") {
			t.Fatalf("PDF stream must skip gemma model, saw %v", seenModels)
		}
	}

	// 3. Streaming Sonnet + PDF WITH tools (sseStarted=true path) falls back to AI Studio cleanly
	seenModels = nil
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(makePDFBody(true, true))))
	if rec3.Code != http.StatusOK {
		t.Fatalf("stream (with tools) multimodal fallback failed: %d %s", rec3.Code, rec3.Body.String())
	}
	sse3 := rec3.Body.String()
	if !strings.Contains(sse3, "event: message_start") || !strings.Contains(sse3, "PDF stream ok") || !strings.Contains(sse3, "event: message_stop") {
		t.Fatalf("unexpected SSE output on stream+tools fallback: %s", sse3)
	}

	// 4. Empty Gemini Web stream (200 OK with no text deltas) also triggers AI Studio multimodal fallback!
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if strings.Contains(req.URL.Host, "content-push") {
			if req.Header.Get("X-Goog-Upload-Command") == "start" {
				hdr := make(http.Header)
				hdr.Set("X-Goog-Upload-URL", "https://content-push.googleapis.com/upload/part")
				return &http.Response{StatusCode: http.StatusOK, Header: hdr, Body: io.NopCloser(strings.NewReader(""))}, nil
			}
			return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader("/contrib_service/testref"))}, nil
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n")),
		}, nil
	})
	rec4 := httptest.NewRecorder()
	h.ServeHTTP(rec4, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(makePDFBody(true, false))))
	if rec4.Code != http.StatusOK || !strings.Contains(rec4.Body.String(), "PDF stream ok") {
		t.Fatalf("empty Gemini Web stream should fall back to AI Studio, got %d %s", rec4.Code, rec4.Body.String())
	}
}

func TestUpstreamErrorMappingAndThoughtSigIDPreserved(t *testing.T) {
	statusIdx := 0
	statuses := []struct {
		code       int
		retryAfter string
		wantHTTP   int
		wantType   string
	}{
		{http.StatusTooManyRequests, "7", http.StatusTooManyRequests, "rate_limit_error"},
		{http.StatusServiceUnavailable, "", 529, "overloaded_error"},
		{http.StatusForbidden, "", http.StatusForbidden, "permission_error"},
		{http.StatusUnauthorized, "", http.StatusUnauthorized, "authentication_error"},
	}

	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if statusIdx < len(statuses) {
			cur := statuses[statusIdx]
			if cur.retryAfter != "" {
				w.Header().Set("Retry-After", cur.retryAfter)
			}
			w.WriteHeader(cur.code)
			_, _ = w.Write([]byte(`{"error":{"message":"upstream fail"}}`))
			return
		}
		// Non-stream tool call with thoughtSignature on second turn verification
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"functionCall":{"name":"Bash","args":{"cmd":"ls"}},"thoughtSignature":"sig_abc123"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":4}}`))
	}))
	defer aiStudioSrv.Close()

	for i, tc := range statuses {
		statusIdx = i
		cfg := config.Default()
		cfg.AIStudioBaseURL = aiStudioSrv.URL
		cfg.AIStudioAPIKeys = []string{"AIzaKey1"}
		cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
		cfg.AIStudioFallbackToWeb = false
		app := newTestApp(cfg)
		h := app.Handler()

		body := `{"model":"claude-haiku-4-5","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body)))
		if rec.Code != tc.wantHTTP {
			t.Fatalf("case %d: expected HTTP %d, got %d: %s", i, tc.wantHTTP, rec.Code, rec.Body.String())
		}
		var errResp map[string]any
		_ = json.Unmarshal(rec.Body.Bytes(), &errResp)
		if errResp["type"] != "error" || errResp["error"].(map[string]any)["type"] != tc.wantType {
			t.Fatalf("case %d: expected error type %s, got %v", i, tc.wantType, errResp)
		}
		if tc.retryAfter != "" && rec.Header().Get("Retry-After") != tc.retryAfter {
			t.Fatalf("case %d: expected Retry-After=%s, got %q", i, tc.retryAfter, rec.Header().Get("Retry-After"))
		}
	}

	// Verify non-streaming tool_use ID is preserved so thoughtSignature round-trip hits AIStudio cache
	statusIdx = len(statuses)
	var seenSecondTurnSig string
	aiStudioRoundTripSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), "functionResponse") {
			if strings.Contains(string(b), `"thoughtSignature":"sig_abc123"`) {
				seenSecondTurnSig = "sig_abc123"
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Done"}]},"finishReason":"STOP"}]}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"functionCall":{"name":"Bash","args":{"cmd":"ls"}},"thoughtSignature":"sig_abc123"}]},"finishReason":"STOP"}]}`))
	}))
	defer aiStudioRoundTripSrv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = aiStudioRoundTripSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaKey1"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioStripTools = false
	app := newTestApp(cfg)
	h := app.Handler()

	turn1 := `{"model":"claude-haiku-4-5","max_tokens":128,"tools":[{"name":"Bash","input_schema":{"type":"object","properties":{"cmd":{"type":"string"}}}}],"messages":[{"role":"user","content":"run ls"}]}`
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(turn1)))
	if rec1.Code != http.StatusOK {
		t.Fatalf("turn1 failed: %d %s", rec1.Code, rec1.Body.String())
	}
	var resp1 struct {
		Content []struct {
			Type string `json:"type"`
			ID   string `json:"id"`
		} `json:"content"`
	}
	_ = json.Unmarshal(rec1.Body.Bytes(), &resp1)
	if len(resp1.Content) == 0 || resp1.Content[0].Type != "tool_use" || !strings.HasPrefix(resp1.Content[0].ID, "toolu_") {
		t.Fatalf("unexpected turn1 tool_use content: %+v", resp1.Content)
	}

	turn2 := `{"model":"claude-haiku-4-5","max_tokens":128,"tools":[{"name":"Bash","input_schema":{"type":"object","properties":{"cmd":{"type":"string"}}}}],"messages":[{"role":"user","content":"run ls"},{"role":"assistant","content":[{"type":"tool_use","id":"` + resp1.Content[0].ID + `","name":"Bash","input":{"cmd":"ls"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"` + resp1.Content[0].ID + `","content":"file.txt"}]}]}`
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(turn2)))
	if rec2.Code != http.StatusOK {
		t.Fatalf("turn2 failed: %d %s", rec2.Code, rec2.Body.String())
	}
	if seenSecondTurnSig != "sig_abc123" {
		t.Fatalf("expected thoughtSignature sig_abc123 to be preserved on turn 2, got %q", seenSecondTurnSig)
	}
}

func TestSSEPingKeepAliveAndMidStreamError(t *testing.T) {
	origInterval := sseKeepAliveInterval
	sseKeepAliveInterval = 15 * time.Millisecond
	defer func() { sseKeepAliveInterval = origInterval }()

	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"part1\"}]}}]}\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
		time.Sleep(55 * time.Millisecond)
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"part2\"}]},\"finishReason\":\"STOP\"}]}\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaKey1"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	app := newTestApp(cfg)
	h := app.Handler()

	body := `{"model":"claude-haiku-4-5","stream":true,"max_tokens":128,"messages":[{"role":"user","content":"slow stream"}]}`
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	sse := rec.Body.String()
	if !strings.Contains(sse, "event: ping") {
		t.Fatalf("expected periodic event: ping in slow SSE stream, got:\n%s", sse)
	}
	if !strings.Contains(sse, "part1") || !strings.Contains(sse, "part2") || !strings.Contains(sse, "event: message_stop") {
		t.Fatalf("expected complete streamed output, got:\n%s", sse)
	}

	// Mid-stream error mapping check on tool SSE path (starts SSE early, then upstream 503 -> overloaded_error)
	app2 := newTestApp(config.Default())
	app2.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusServiceUnavailable,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader("overloaded")),
		}, nil
	})
	h2 := app2.Handler()
	toolBody := `{"model":"claude-sonnet-4-6","stream":true,"max_tokens":128,"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"run ls"}]}`
	recErr := httptest.NewRecorder()
	h2.ServeHTTP(recErr, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(toolBody)))
	if recErr.Code != http.StatusOK {
		t.Fatalf("expected 200 SSE start, got %d", recErr.Code)
	}
	sseErr := recErr.Body.String()
	if !strings.Contains(sseErr, "event: error") || !strings.Contains(sseErr, `"overloaded_error"`) {
		t.Fatalf("expected mid-stream event: error with overloaded_error, got:\n%s", sseErr)
	}
}

func TestResolveModelFallbackSafety(t *testing.T) {
	// Unknown default_model must fall back safely to DefaultModelName instead of zero-Mode Model{}
	res, err := models.Resolve("totally-unknown", "typo-default-model")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Name != models.DefaultModelName || res.Mode == 0 || !res.Fallback {
		t.Fatalf("expected safe fallback to %s, got %+v", models.DefaultModelName, res)
	}
}

func TestSessionMultiTurnAndLiveTagFilter(t *testing.T) {
	// 1. SessionManager multi-turn delta skips prior assistant turn and isolates callers
	cfg := config.Default()
	sm := NewSessionManager(cfg)

	reqA := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	reqA.Header.Set("x-api-key", "caller-A")
	reqB := httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	reqB.Header.Set("x-api-key", "caller-B")

	turn1Req := models.OpenAIChatRequest{
		Model: "gemini-4-hydrogen",
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "Hello"},
		},
		Tools: []models.OpenAITool{
			{Type: "function", Function: models.OpenAIFunction{Name: "Bash"}},
		},
	}
	plan1, err := sm.Prepare(reqA, "gemini-4-hydrogen", turn1Req, true)
	if err != nil {
		t.Fatalf("plan1 error: %v", err)
	}
	sm.Commit(plan1, gemini.SessionMeta{CID: "c_1", RID: "r_1", RCID: "rc_1"}, "Calling Bash")

	turn2Req := models.OpenAIChatRequest{
		Model: "gemini-4-hydrogen",
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "Hello"},
			{Role: "assistant", Content: "Calling Bash", ToolCalls: []models.OpenAIToolCall{{ID: "toolu_1", Type: "function", Function: models.OpenAIToolCallFunction{Name: "Bash", Arguments: `{"cmd":"pwd"}`}}}},
			{Role: "tool", Name: "Bash", ToolCallID: "toolu_1", Content: []any{map[string]any{"type": "text", "text": "/tmp"}, map[string]any{"type": "image", "media_type": "image/png", "data": "iVBORw0KGgo="}}},
		},
		Tools: turn1Req.Tools,
	}
	plan2A, err := sm.Prepare(reqA, "gemini-4-hydrogen", turn2Req, true)
	if err != nil {
		t.Fatalf("plan2A error: %v", err)
	}
	if plan2A.Meta.IsZero() {
		t.Fatalf("expected caller A turn 2 to continue session meta")
	}
	if len(plan2A.DeltaMsgs) != 1 || plan2A.DeltaMsgs[0].Role != "tool" {
		t.Fatalf("expected delta to skip assistant and keep tool result, got %+v", plan2A.DeltaMsgs)
	}
	if len(plan2A.Images) != 1 {
		t.Fatalf("expected image in tool_result delta to be preserved, got %d", len(plan2A.Images))
	}

	// Caller B with identical messages must NOT reuse Caller A's session
	plan2B, err := sm.Prepare(reqB, "gemini-4-hydrogen", turn2Req, true)
	if err != nil {
		t.Fatalf("plan2B error: %v", err)
	}
	if !plan2B.Meta.IsZero() {
		t.Fatalf("expected caller B to be isolated from caller A's session, got %+v", plan2B.Meta)
	}

	// 2. streamAnthropicLive strips <FollowUp> tags across chunk boundaries
	app := newTestApp(cfg)
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		f1 := `[["wrb.fr",null,"[null,[\"c_1\",\"r_1\"],null,null,[[\"rc_1\",[\"Clean reply.<Fol\"]]]]"]]`
		f2 := `[["wrb.fr",null,"[null,[\"c_1\",\"r_1\"],null,null,[[\"rc_1\",[\"Clean reply.<FollowUp>Next?</FollowUp>\"]]]]"]]`
		body := ")]}'\n\n" + f1 + "\n" + f2 + "\n"
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(body)),
		}, nil
	})
	h := app.Handler()
	rec := httptest.NewRecorder()
	liveBody := `{"model":"claude-sonnet-4-6","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(liveBody)))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 live stream, got %d: %s", rec.Code, rec.Body.String())
	}
	sse := rec.Body.String()
	if !strings.Contains(sse, "Clean reply.") || strings.Contains(sse, "<FollowUp>") || strings.Contains(sse, "Next?") {
		t.Fatalf("expected <FollowUp> tag stripped from live SSE stream, got:\n%s", sse)
	}
}

func TestV8ConfigDefaultsAndRoster(t *testing.T) {
	def := config.Default()
	if !def.SmartToolBypass {
		t.Fatalf("expected default SmartToolBypass=true")
	}
	if !def.AIStudioFallbackToWeb {
		t.Fatalf("expected default AIStudioFallbackToWeb=true")
	}
	if def.AIStudioAttemptTimeoutSec != 12 {
		t.Fatalf("expected default AIStudioAttemptTimeoutSec=12, got %d", def.AIStudioAttemptTimeoutSec)
	}
	if def.AIStudioGemmaTimeoutSec != 8 {
		t.Fatalf("expected default AIStudioGemmaTimeoutSec=8, got %d", def.AIStudioGemmaTimeoutSec)
	}
	wantHaikuModels := []string{
		"gemini-3.5-flash-lite",
		"gemini-4-hydrogen",
		"gemini-3.8-flash",
		"gemini-3.6-flash",
		"gemini-3.1-flash-lite",
	}
	if !reflect.DeepEqual(def.AIStudioHaikuModels, wantHaikuModels) {
		t.Fatalf("unexpected default AIStudioHaikuModels: got %v, want %v", def.AIStudioHaikuModels, wantHaikuModels)
	}

	// Load partial JSON preserves v8 defaults and ignores non-positive timeouts.
	tmpDir := t.TempDir()
	partialPath := filepath.Join(tmpDir, "partial.json")
	if err := os.WriteFile(partialPath, []byte(`{"port":9090,"ai_studio_attempt_timeout_sec":0,"ai_studio_gemma_timeout_sec":-1}`), 0600); err != nil {
		t.Fatalf("write partial config: %v", err)
	}
	partialCfg, err := config.Load(partialPath)
	if err != nil {
		t.Fatalf("load partial config: %v", err)
	}
	if partialCfg.Port != 9090 || !partialCfg.SmartToolBypass || !partialCfg.AIStudioFallbackToWeb ||
		partialCfg.AIStudioAttemptTimeoutSec != 12 || partialCfg.AIStudioGemmaTimeoutSec != 8 {
		t.Fatalf("unexpected partial config values: %+v", partialCfg)
	}

	// Load explicit overrides updates pointer-backed fields.
	overridePath := filepath.Join(tmpDir, "override.json")
	if err := os.WriteFile(overridePath, []byte(`{"smart_tool_bypass":false,"ai_studio_fallback_to_web":false,"ai_studio_attempt_timeout_sec":20,"ai_studio_gemma_timeout_sec":5}`), 0600); err != nil {
		t.Fatalf("write override config: %v", err)
	}
	overrideCfg, err := config.Load(overridePath)
	if err != nil {
		t.Fatalf("load override config: %v", err)
	}
	if overrideCfg.SmartToolBypass || overrideCfg.AIStudioFallbackToWeb ||
		overrideCfg.AIStudioAttemptTimeoutSec != 20 || overrideCfg.AIStudioGemmaTimeoutSec != 5 {
		t.Fatalf("unexpected override config values: %+v", overrideCfg)
	}

	// config.example.json must parse cleanly and match v8 defaults.
	exampleCfg, err := config.Load(filepath.Join("..", "..", "config.example.json"))
	if err != nil {
		t.Fatalf("load config.example.json: %v", err)
	}
	if !exampleCfg.SmartToolBypass || !exampleCfg.AIStudioFallbackToWeb ||
		exampleCfg.AIStudioAttemptTimeoutSec != 12 || exampleCfg.AIStudioGemmaTimeoutSec != 8 ||
		!reflect.DeepEqual(exampleCfg.AIStudioHaikuModels, wantHaikuModels) {
		t.Fatalf("config.example.json mismatch with v8 defaults: %+v", exampleCfg)
	}

	// Deprecated models must not appear in models.MODELS, while working models remain intact.
	for _, deprecated := range []string{"gemini-4-argon", "argon", "gemini-4", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"} {
		if _, ok := models.MODELS[deprecated]; ok {
			t.Fatalf("deprecated model %q should not exist in models.MODELS", deprecated)
		}
	}
	for _, active := range []string{"gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-flash-lite"} {
		if _, ok := models.MODELS[active]; !ok {
			t.Fatalf("expected active model %q to remain in models.MODELS", active)
		}
	}
}

func TestCleanCMDRequestLogs(t *testing.T) {
	cfg := config.Default()
	cfg.LogRequests = true
	app := New(cfg, "test-logs")

	var logs []string
	app.Logf = func(format string, args ...any) {
		logs = append(logs, fmt.Sprintf(format, args...))
	}
	h := app.Handler()

	// 1. HEAD /api/hello -> 200 must NOT be logged.
	recHead := httptest.NewRecorder()
	h.ServeHTTP(recHead, httptest.NewRequest(http.MethodHead, "/api/hello", nil))
	if recHead.Code != http.StatusOK {
		t.Fatalf("expected 200 on HEAD /api/hello, got %d", recHead.Code)
	}
	if len(logs) != 0 {
		t.Fatalf("expected HEAD /api/hello 200 not to be logged, got %v", logs)
	}

	// 2. POST /v1/messages/count_tokens -> 200 must NOT be logged.
	recCT := httptest.NewRecorder()
	h.ServeHTTP(recCT, httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", bytes.NewBufferString(`{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hi"}]}`)))
	if recCT.Code != http.StatusOK {
		t.Fatalf("expected 200 on count_tokens, got %d: %s", recCT.Code, recCT.Body.String())
	}
	if len(logs) != 0 {
		t.Fatalf("expected POST /v1/messages/count_tokens 200 not to be logged, got %v", logs)
	}

	// 3. POST /v1/messages/count_tokens -> 400 MUST be logged.
	recCTBad := httptest.NewRecorder()
	h.ServeHTTP(recCTBad, httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", bytes.NewBufferString(`{bad`)))
	if recCTBad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on bad count_tokens, got %d", recCTBad.Code)
	}
	if len(logs) != 1 || !strings.Contains(logs[0], "POST /v1/messages/count_tokens -> 400") {
		t.Fatalf("expected POST /v1/messages/count_tokens 400 to be logged, got %v", logs)
	}

	// 4. HEAD /api/hello -> >=400 MUST be logged.
	logs = nil
	errHeadHandler := app.withAuthAndLogging(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	recHeadErr := httptest.NewRecorder()
	errHeadHandler.ServeHTTP(recHeadErr, httptest.NewRequest(http.MethodHead, "/api/hello", nil))
	if len(logs) != 1 || !strings.Contains(logs[0], "HEAD /api/hello -> 503") {
		t.Fatalf("expected HEAD /api/hello 503 to be logged, got %v", logs)
	}

	// 5. Other endpoints (GET /api/hello, GET /v1/models, POST /v1/messages) remain logged.
	logs = nil
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/api/hello", nil))
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(`{bad`)))
	if len(logs) != 3 {
		t.Fatalf("expected 3 logs for GET /api/hello, GET /v1/models, POST /v1/messages, got %v", logs)
	}
}

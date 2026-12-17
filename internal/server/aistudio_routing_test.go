package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

func TestHaikuRoutesToAIStudioOnly(t *testing.T) {
	aiStudioCalled := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		aiStudioCalled = true
		if r.Header.Get("x-goog-api-key") != "AIzaTestKey1" {
			t.Errorf("unexpected api key header: %q", r.Header.Get("x-goog-api-key"))
		}
		if strings.Contains(r.URL.RawQuery, "alt=sse") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Fast Haiku reply\"}]}}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":3}}\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"JSON Haiku reply"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3}}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaTestKey1"}
	cfg.AIStudioHaikuModels = []string{"gemini-3.5-flash-lite"}
	cfg.AIStudioFallbackToWeb = false

	app := New(cfg, "test-v4")
	h := app.Handler()

	// 1. Non-streaming Haiku
	body := `{"model":"claude-haiku-4-5","max_tokens":128,"messages":[{"role":"user","content":"Hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if !aiStudioCalled {
		t.Fatalf("expected AI Studio backend to be called for Haiku")
	}
	var resp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	if resp["model"] != "claude-haiku-4-5" {
		t.Fatalf("expected echoed model claude-haiku-4-5, got %v", resp["model"])
	}

	// 2. Streaming Haiku
	sBody := `{"model":"claude-haiku-4-5","stream":true,"max_tokens":128,"messages":[{"role":"user","content":"Live news"}]}`
	sReq := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(sBody))
	sRec := httptest.NewRecorder()
	h.ServeHTTP(sRec, sReq)

	if sRec.Code != http.StatusOK {
		t.Fatalf("expected 200 stream, got %d: %s", sRec.Code, sRec.Body.String())
	}
	sse := sRec.Body.String()
	if !strings.Contains(sse, `"model":"claude-haiku-4-5"`) || !strings.Contains(sse, "Fast Haiku reply") || !strings.Contains(sse, "event: message_stop") {
		t.Fatalf("unexpected SSE output: %s", sse)
	}
}

func TestMaybeInjectMermaidHint(t *testing.T) {
	req := models.OpenAIChatRequest{
		Messages: []models.OpenAIMessage{{Role: "user", Content: "MCP का डायग्राम बनाओ"}},
	}
	maybeInjectMermaidHint(&req)
	got, _ := req.Messages[0].Content.(string)
	if !strings.Contains(got, "```mermaid") {
		t.Fatalf("expected mermaid hint to be injected, got: %s", got)
	}

	req2 := models.OpenAIChatRequest{
		Messages: []models.OpenAIMessage{{Role: "user", Content: "Draw a mermaid diagram"}},
	}
	maybeInjectMermaidHint(&req2)
	got2, _ := req2.Messages[0].Content.(string)
	if got2 != "Draw a mermaid diagram" {
		t.Fatalf("should not double-inject when mermaid already mentioned, got: %s", got2)
	}
}

func TestHaikuKeyCooldownImmediateWebFallback(t *testing.T) {
	var aiStudioHits atomic.Int32
	aiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		aiStudioHits.Add(1)
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"Resource exhausted"}}`))
	}))
	defer aiSrv.Close()

	var webHits atomic.Int32
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.RetryAttempts = 1
	cfg.RetryDelaySec = 0
	cfg.XSRFToken = "test-xsrf"
	cfg.AIStudioBaseURL = aiSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaKey1", "AIzaKey2"}
	cfg.AIStudioHaikuModels = []string{
		"gemini-3.5-flash-lite",
		"gemini-4-hydrogen",
		"gemini-3.8-flash",
		"gemini-3.6-flash",
		"gemini-3.1-flash-lite",
	}
	cfg.AIStudioFallbackToWeb = true

	app := New(cfg, "test-v8")
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		webHits.Add(1)
		frame := `[["wrb.fr",null,"[null,[\"c_1\",\"r_1\"],null,null,[[\"rc_1\",[\"Gemini Web fallback OK\"]]]]"]]`
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + frame + "\n")),
		}, nil
	})
	h := app.Handler()

	// Request 1 (non-streaming): 2 keys x 2 models = 4 AI Studio calls, aborts remaining 3 models, falls back to Web.
	body1 := `{"model":"claude-haiku-4-5","max_tokens":64,"messages":[{"role":"user","content":"Hello"}]}`
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body1)))
	if rec1.Code != http.StatusOK || !strings.Contains(rec1.Body.String(), "Gemini Web fallback OK") {
		t.Fatalf("expected immediate Web fallback response, got %d: %s", rec1.Code, rec1.Body.String())
	}
	if aiStudioHits.Load() != 4 {
		t.Fatalf("expected exactly 4 AI Studio hits before key cooldown abort, got %d", aiStudioHits.Load())
	}
	if webHits.Load() != 1 {
		t.Fatalf("expected 1 Web fallback hit, got %d", webHits.Load())
	}
	if !app.AIStudio.AllKeysUnavailable() {
		t.Fatalf("expected AllKeysUnavailable()=true after 429 on 2 models for all keys")
	}

	// Request 2 (streaming): all keys already in cooldown -> 0 AI Studio calls, immediate Web SSE fallback.
	body2 := `{"model":"claude-haiku-4-5","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Hello again"}]}`
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body2)))
	if rec2.Code != http.StatusOK {
		t.Fatalf("expected 200 SSE from Web fallback, got %d: %s", rec2.Code, rec2.Body.String())
	}
	if aiStudioHits.Load() != 4 {
		t.Fatalf("expected 0 extra AI Studio hits while keys in cooldown (still 4), got %d", aiStudioHits.Load())
	}
	if webHits.Load() != 2 {
		t.Fatalf("expected 2 Web hits, got %d", webHits.Load())
	}
	sse := rec2.Body.String()
	if !strings.Contains(sse, "Gemini Web fallback OK") || !strings.Contains(sse, "event: message_stop") {
		t.Fatalf("unexpected Web fallback SSE: %s", sse)
	}
}

func TestHaikuSlowGemmaFastFailAndWebFallback(t *testing.T) {
	var hangAll atomic.Bool
	stopHandlers := make(chan struct{})
	aiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if hangAll.Load() || strings.Contains(r.URL.Path, "gemma-4-31b-it") {
			select {
			case <-r.Context().Done():
			case <-stopHandlers:
			case <-time.After(5 * time.Second):
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Recovered from slow Gemma"}]}}]}`))
	}))
	defer aiSrv.Close()
	defer close(stopHandlers)

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.RetryAttempts = 1
	cfg.RetryDelaySec = 0
	cfg.XSRFToken = "test-xsrf"
	cfg.AIStudioBaseURL = aiSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaKey1"}
	cfg.AIStudioHaikuModels = []string{"gemma-4-31b-it", "gemini-3.5-flash-lite"}
	cfg.AIStudioFallbackToWeb = true

	app := New(cfg, "test-v8")
	app.AIStudio.SetAttemptTimeouts(45*time.Millisecond, 25*time.Millisecond)
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		frame := `[["wrb.fr",null,"[null,[\"c_1\",\"r_1\"],null,null,[[\"rc_1\",[\"Web Pro after fast-fail\"]]]]"]]`
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + frame + "\n")),
		}, nil
	})
	h := app.Handler()

	// 1. Slow Gemma fails fast and hands off to gemini-3.5-flash-lite in milliseconds.
	start := time.Now()
	body := `{"model":"claude-haiku-4-5","max_tokens":64,"messages":[{"role":"user","content":"Hi"}]}`
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body)))
	if time.Since(start) > 1*time.Second {
		t.Fatalf("expected fast-fail handoff in <1s, took %v", time.Since(start))
	}
	if rec1.Code != http.StatusOK || !strings.Contains(rec1.Body.String(), "Recovered from slow Gemma") {
		t.Fatalf("expected recovery from slow Gemma, got %d: %s", rec1.Code, rec1.Body.String())
	}

	// 2. When all AI Studio models hang on headers, fast-fail hands off to Gemini Web Pro.
	hangAll.Store(true)
	app2 := New(cfg, "test-v8")
	app2.AIStudio.SetAttemptTimeouts(35*time.Millisecond, 25*time.Millisecond)
	app2.Gem.HTTP = app.Gem.HTTP
	start2 := time.Now()
	rec2 := httptest.NewRecorder()
	app2.Handler().ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body)))
	if time.Since(start2) > 1*time.Second {
		t.Fatalf("expected fast-fail Web fallback in <1s, took %v", time.Since(start2))
	}
	if rec2.Code != http.StatusOK || !strings.Contains(rec2.Body.String(), "Web Pro after fast-fail") {
		t.Fatalf("expected Web Pro fallback after AI Studio fast-fail, got %d: %s", rec2.Code, rec2.Body.String())
	}
}
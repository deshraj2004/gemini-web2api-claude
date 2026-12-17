package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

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

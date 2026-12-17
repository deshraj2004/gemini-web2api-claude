package aistudio

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

func TestCascadeFailoverAndGemmaSearchExclusion(t *testing.T) {
	type callRecord struct {
		path    string
		key     string
		payload map[string]any
	}
	var calls []callRecord

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		calls = append(calls, callRecord{
			path:    r.URL.Path,
			key:     r.Header.Get("x-goog-api-key"),
			payload: body,
		})

		// Fail model 1 on both keys with 429, then succeed on gemma-4-31b-it key #1.
		if strings.Contains(r.URL.Path, "gemini-3.5-flash-lite") {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"Quota exceeded"}}`))
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"candidates":[{"content":{"parts":[{"text":"internal thought","thought":true},{"text":"Hello from Gemma!"}]}}],
			"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":5}
		}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1", "key-2"}
	cfg.AIStudioHaikuModels = []string{"gemini-3.5-flash-lite", "gemma-4-31b-it"}
	cfg.AIStudioGoogleSearch = true
	cfg.AIStudioCompactSystem = true
	cfg.AIStudioStripTools = true

	client := NewClient(cfg, nil)
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model: "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{
			{Role: "system", Content: strings.Repeat("Long Claude Desktop system prompt. ", 40)},
			{Role: "user", Content: "What is 2+2?"},
		},
		Tools: []models.OpenAITool{{Type: "function", Function: models.OpenAIFunction{Name: "big_mcp_tool"}}},
	}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if res.Text != "Hello from Gemma!" {
		t.Fatalf("expected 'Hello from Gemma!', got %q", res.Text)
	}
	if res.ModelUsed != "gemma-4-31b-it" || res.KeyIndex != 0 {
		t.Fatalf("unexpected model/key used: %s / %d", res.ModelUsed, res.KeyIndex)
	}
	if len(calls) != 3 {
		t.Fatalf("expected 3 attempts (model1 key1, model1 key2, model2 key1), got %d", len(calls))
	}

	// Verify model 1 (Gemini) received google_search tool and compacted systemInstruction.
	if _, hasTools := calls[0].payload["tools"]; !hasTools {
		t.Fatalf("expected google_search tools on Gemini model")
	}
	if _, hasSys := calls[0].payload["systemInstruction"]; !hasSys {
		t.Fatalf("expected compact systemInstruction on Gemini model")
	}

	// Verify model 2 (Gemma) did NOT receive google_search tools or systemInstruction.
	if _, hasTools := calls[2].payload["tools"]; hasTools {
		t.Fatalf("expected no tools on Gemma model")
	}
	if _, hasSys := calls[2].payload["systemInstruction"]; hasSys {
		t.Fatalf("expected no systemInstruction field on Gemma model")
	}
}

func TestStreamingSSEAndHistoryCap(t *testing.T) {
	var seenContents int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if c, ok := body["contents"].([]any); ok {
			seenContents = len(c)
		}

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hidden\",\"thought\":true}]}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Live \"}]}}]}\n\n"))
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"answer!\"}]}}],\"usageMetadata\":{\"promptTokenCount\":20,\"candidatesTokenCount\":4}}\n\n"))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"gemini-3.5-flash-lite"}
	cfg.AIStudioMaxHistory = 4

	var msgs []models.OpenAIMessage
	for i := 0; i < 6; i++ {
		msgs = append(msgs,
			models.OpenAIMessage{Role: "user", Content: "q"},
			models.OpenAIMessage{Role: "assistant", Content: "a"},
		)
	}
	msgs = append(msgs, models.OpenAIMessage{Role: "user", Content: "latest"})

	client := NewClient(cfg, nil)
	var streamed strings.Builder
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Messages: msgs,
		Stream:   true,
	}, func(delta string) error {
		streamed.WriteString(delta)
		return nil
	})
	if err != nil {
		t.Fatalf("stream error: %v", err)
	}
	if streamed.String() != "Live answer!" || res.Text != "Live answer!" {
		t.Fatalf("unexpected streamed text: %q / %q", streamed.String(), res.Text)
	}
	if seenContents > 4 {
		t.Fatalf("expected history capped at <=4, got %d", seenContents)
	}
	if res.InputTokens != 20 || res.OutputTokens != 4 {
		t.Fatalf("unexpected token counts: in=%d out=%d", res.InputTokens, res.OutputTokens)
	}
}

func TestSmartCooldownDisable402AndRoundRobin(t *testing.T) {
	var hitLog []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-goog-api-key")
		hitLog = append(hitLog, key+":"+r.URL.Path)

		// key-1 is depleted prepay (402) -> should be disabled for the session.
		if key == "key-1" {
			w.WriteHeader(http.StatusPaymentRequired)
			_, _ = w.Write([]byte(`{"error":{"message":"Prepayment credits depleted"}}`))
			return
		}
		// key-2 on model-1 hits 429 -> should enter cooldown.
		if key == "key-2" && strings.Contains(r.URL.Path, "gemini-2.5-flash-lite") {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"Quota exceeded"}}`))
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"OK"}]}}]}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1", "key-2", "key-3"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash-lite", "gemini-2.5-flash"}

	fakeNow := time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)
	client := NewClient(cfg, nil)
	client.nowFn = func() time.Time { return fakeNow }

	req := models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{{Role: "user", Content: "hi"}},
	}

	// Call 1: key-1 (402 -> disabled), key-2 (429 -> cooldown), key-3 (200 OK).
	res1, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("call 1 error: %v", err)
	}
	if res1.KeyIndex != 2 || res1.ModelUsed != "gemini-2.5-flash-lite" {
		t.Fatalf("expected key #3 on model 1, got key=#%d model=%s", res1.KeyIndex+1, res1.ModelUsed)
	}

	// Call 2 (10s later): key-1 is disabled, key-2 is in cooldown -> should go STRAIGHT to key-3 in 1 call!
	hitLog = nil
	fakeNow = fakeNow.Add(10 * time.Second)
	res2, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("call 2 error: %v", err)
	}
	if len(hitLog) != 1 || !strings.HasPrefix(hitLog[0], "key-3:") {
		t.Fatalf("expected 1 direct hit on key-3 (skipping disabled key-1 and cooled-down key-2), got %v", hitLog)
	}
	if res2.KeyIndex != 2 {
		t.Fatalf("expected key #3, got #%d", res2.KeyIndex+1)
	}
}

func TestEmptyResponseAnd400CascadeFailover(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.Path, "model-bad-400") {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"Request contains an invalid argument"}}`))
			return
		}
		if strings.Contains(r.URL.Path, "model-empty") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"only thought","thought":true}]}}]}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Recovered!"}]}}]}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"model-bad-400", "model-empty", "gemma-4-26b-a4b-it"}

	client := NewClient(cfg, nil)
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{{Role: "user", Content: "ping"}},
	}, nil)
	if err != nil {
		t.Fatalf("expected failover recovery, got error: %v", err)
	}
	if res.Text != "Recovered!" || res.ModelUsed != "gemma-4-26b-a4b-it" {
		t.Fatalf("unexpected recovery result: %+v", res)
	}
}

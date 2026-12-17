package aistudio

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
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

func TestAuth401_403_400InvalidKeyDisableAndCooldowns(t *testing.T) {
	var hitLog []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-goog-api-key")
		hitLog = append(hitLog, key+":"+r.URL.Path)

		switch key {
		case "key-403":
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(`{"error":{"code":403,"message":"PERMISSION_DENIED","status":"PERMISSION_DENIED"}}`))
			return
		case "key-400-bad":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}`))
			return
		case "key-good":
			if strings.Contains(r.URL.Path, "model-404") {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"error":{"message":"Model not found"}}`))
				return
			}
			if strings.Contains(r.URL.Path, "model-503") {
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"message":"Service unavailable"}}`))
				return
			}
			if strings.Contains(r.URL.Path, "model-400") {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"error":{"message":"Unsupported parameter"}}`))
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"OK"}]}}]}`))
		}
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-403", "key-400-bad", "key-good"}
	cfg.AIStudioHaikuModels = []string{"model-404", "model-503", "model-400", "gemini-2.5-flash"}

	fakeNow := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)
	client := NewClient(cfg, nil)
	client.nowFn = func() time.Time { return fakeNow }

	req := models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{{Role: "user", Content: "hello"}},
	}

	res, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("expected recovery on key-good, got %v", err)
	}
	if res.ModelUsed != "gemini-2.5-flash" || res.KeyIndex != 2 {
		t.Fatalf("unexpected model/key: %+v", res)
	}

	// Verify key-400-bad was NOT retried in minimalMode (only 1 hit on model-404).
	badKeyHits := 0
	for _, h := range hitLog {
		if strings.HasPrefix(h, "key-400-bad:") {
			badKeyHits++
		}
	}
	if badKeyHits != 1 {
		t.Fatalf("expected invalid-key 400 to skip minimalMode retry (1 hit), got %d hits (%v)", badKeyHits, hitLog)
	}

	// Second call 5s later: key-403 & key-400-bad are disabled, model-404/503/400 on key-good are cooled down.
	// Should go straight to key-good on gemini-2.5-flash in 1 request!
	hitLog = nil
	fakeNow = fakeNow.Add(5 * time.Second)
	res2, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("call 2 failed: %v", err)
	}
	if len(hitLog) != 1 || hitLog[0] != "key-good:/v1beta/models/gemini-2.5-flash:generateContent" {
		t.Fatalf("expected 1 direct hit on gemini-2.5-flash, got %v", hitLog)
	}
	if res2.Text != "OK" {
		t.Fatalf("expected OK, got %q", res2.Text)
	}
}

func TestSSEErrorChunkAndArrayErrorMessage(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.Path, "model-arr-err") {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`[{"error":{"code":503,"message":"Backend overloaded","status":"UNAVAILABLE"}}]`))
			return
		}
		if strings.Contains(r.URL.Path, "model-sse-err") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"error\":{\"code\":429,\"message\":\"Mid-stream rate limit\",\"status\":\"RESOURCE_EXHAUSTED\"}}\n\n"))
			return
		}
		// Return a huge (>4MB) SSE chunk to verify no bufio.ErrTooLong failure.
		w.Header().Set("Content-Type", "text/event-stream")
		bigPad := strings.Repeat("a", 4*1024*1024+1024)
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"" + bigPad + "\"}]}}]}\n\n"))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"model-arr-err", "model-sse-err", "gemini-2.5-flash"}

	client := NewClient(cfg, nil)

	// Verify single-model 503 array error extracts clean message and preserves status 503.
	cfgSingle := cfg
	cfgSingle.AIStudioHaikuModels = []string{"model-arr-err"}
	singleClient := NewClient(cfgSingle, nil)
	_, err := singleClient.Generate(context.Background(), models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Stream:   true,
		Messages: []models.OpenAIMessage{{Role: "user", Content: "hi"}},
	}, func(string) error { return nil })
	if err == nil || !strings.Contains(err.Error(), "Backend overloaded") {
		t.Fatalf("expected extracted array error message, got %v", err)
	}

	// Verify cascade through array-error + SSE error-chunk + >4MB SSE line.
	var streamedLen int
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Stream:   true,
		Messages: []models.OpenAIMessage{{Role: "user", Content: "hi"}},
	}, func(d string) error {
		streamedLen += len(d)
		return nil
	})
	if err != nil {
		t.Fatalf("expected cascade recovery, got %v", err)
	}
	if streamedLen != 4*1024*1024+1024 || len(res.Text) != streamedLen {
		t.Fatalf("unexpected large stream length: got %d / %d", streamedLen, len(res.Text))
	}
}

func TestThinkingConfigGuards(t *testing.T) {
	nonThinking := []string{"gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemini-1.5-pro", "gemini-2.0-flash", "gemini-2.0-flash-lite"}
	for _, m := range nonThinking {
		if SupportsThinking(m) {
			t.Fatalf("expected SupportsThinking(%s)=false", m)
		}
		if tc := BuildThinkingConfig(m, "high", 8192, false); tc != nil {
			t.Fatalf("expected nil thinkingConfig for non-thinking model %s, got %#v", m, tc)
		}
		genCfg := sanitizeGenerationConfig(m, map[string]any{
			"maxOutputTokens": 256,
			"thinkingConfig":  map[string]any{"thinkingBudget": 1024},
		})
		if _, hasTC := genCfg["thinkingConfig"]; hasTC {
			t.Fatalf("expected thinkingConfig stripped on non-thinking model %s", m)
		}
	}

	// Gemini 2.5 uses thinkingBudget only.
	tc25 := BuildThinkingConfig("gemini-2.5-flash", "medium", 0, false)
	if tc25 == nil || tc25["thinkingBudget"] != 4096 {
		t.Fatalf("unexpected gemini-2.5-flash thinkingConfig: %#v", tc25)
	}
	if _, hasLevel := tc25["thinkingLevel"]; hasLevel {
		t.Fatalf("gemini-2.5-flash must never receive thinkingLevel")
	}
	tc25ProDisabled := BuildThinkingConfig("gemini-2.5-pro", "none", 0, true)
	if tc25ProDisabled["thinkingBudget"] != 128 {
		t.Fatalf("expected gemini-2.5-pro minimum budget 128, got %#v", tc25ProDisabled)
	}

	// Gemini 3+ uses thinkingLevel only.
	tc3 := BuildThinkingConfig("gemini-3.5-flash-lite", "high", 16000, false)
	if tc3 == nil || tc3["thinkingLevel"] != "HIGH" {
		t.Fatalf("unexpected gemini-3.5-flash-lite thinkingConfig: %#v", tc3)
	}
	if _, hasBudget := tc3["thinkingBudget"]; hasBudget {
		t.Fatalf("gemini-3+ must never receive thinkingBudget")
	}
	tc3ProMin := BuildThinkingConfig("gemini-3-pro", "minimal", 0, true)
	if tc3ProMin["thinkingLevel"] != "LOW" {
		t.Fatalf("expected gemini-3-pro minimal clamped to LOW, got %#v", tc3ProMin)
	}

	// Conflict guard: never both thinkingBudget and thinkingLevel.
	g3 := sanitizeGenerationConfig("gemini-3-flash", map[string]any{
		"thinkingConfig": map[string]any{"thinkingBudget": 1024, "thinkingLevel": "LOW"},
	})
	tcSan3 := g3["thinkingConfig"].(map[string]any)
	if _, hasBudget := tcSan3["thinkingBudget"]; hasBudget {
		t.Fatalf("expected thinkingBudget stripped on gemini-3 when both set: %#v", tcSan3)
	}
	g25 := sanitizeGenerationConfig("gemini-2.5-flash", map[string]any{
		"thinkingConfig": map[string]any{"thinkingBudget": 1024, "thinkingLevel": "LOW"},
	})
	tcSan25 := g25["thinkingConfig"].(map[string]any)
	if _, hasLevel := tcSan25["thinkingLevel"]; hasLevel {
		t.Fatalf("expected thinkingLevel stripped on gemini-2.5 when both set: %#v", tcSan25)
	}
}

func TestKeyLevel429CooldownAcrossTwoModelsWithin15s(t *testing.T) {
	var hitLog []string
	var return429 atomic.Bool
	return429.Store(true)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-goog-api-key")
		hitLog = append(hitLog, key+":"+r.URL.Path)

		if return429.Load() {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"Quota exceeded"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Recovered after cooldown"}]}}]}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1", "key-2"}
	cfg.AIStudioHaikuModels = []string{
		"gemini-3.5-flash-lite",
		"gemini-4-hydrogen",
		"gemini-3.8-flash",
		"gemini-3.6-flash",
		"gemini-3.1-flash-lite",
	}

	fakeNow := time.Date(2026, 12, 17, 14, 0, 0, 0, time.UTC)
	client := NewClient(cfg, nil)
	client.nowFn = func() time.Time { return fakeNow }

	req := models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{{Role: "user", Content: "ping"}},
	}

	// Request 1: key-1 and key-2 each hit 429 on model 1 and model 2 (2 distinct models within 15s).
	// Both keys immediately enter 60s key-level cooldown -> models 3, 4, 5 must NOT be called (4 hits total, not 10).
	_, err := client.Generate(context.Background(), req, nil)
	if !errors.Is(err, ErrAllKeysExhausted) {
		t.Fatalf("expected ErrAllKeysExhausted, got %v", err)
	}
	if len(hitLog) != 4 {
		t.Fatalf("expected exactly 4 upstream calls (2 models x 2 keys, zero on remaining 3 models), got %d: %v", len(hitLog), hitLog)
	}
	for _, hit := range hitLog {
		if strings.Contains(hit, "gemini-3.8-flash") || strings.Contains(hit, "gemini-3.6-flash") || strings.Contains(hit, "gemini-3.1-flash-lite") {
			t.Fatalf("unexpected call to remaining model after key-level 429 cooldown: %s", hit)
		}
	}
	if !client.AllKeysUnavailable() {
		t.Fatalf("expected AllKeysUnavailable()=true when all keys are in 60s cooldown")
	}

	// Request 2 (10s later, still within 60s cooldown): MUST make 0 upstream calls and abort immediately.
	hitLog = nil
	fakeNow = fakeNow.Add(10 * time.Second)
	_, err = client.Generate(context.Background(), req, nil)
	if !errors.Is(err, ErrAllKeysExhausted) {
		t.Fatalf("expected immediate ErrAllKeysExhausted during cooldown, got %v", err)
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusTooManyRequests || apiErr.RetryAfter <= 0 {
		t.Fatalf("expected 429 APIError with RetryAfter>0, got %#v", err)
	}
	if len(hitLog) != 0 {
		t.Fatalf("expected 0 upstream calls while all keys in cooldown, got %d: %v", len(hitLog), hitLog)
	}

	// Request 3 (at +61s, after 60s key-level cooldown expires): keys recover and succeed on next available model.
	hitLog = nil
	return429.Store(false)
	fakeNow = fakeNow.Add(51 * time.Second) // 10s + 51s = 61s total
	if client.AllKeysUnavailable() {
		t.Fatalf("expected AllKeysUnavailable()=false after 60s cooldown expiry")
	}
	res, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("expected recovery after 60s cooldown, got %v", err)
	}
	if res.Text != "Recovered after cooldown" || len(hitLog) != 1 {
		t.Fatalf("unexpected recovery result=%+v hits=%v", res, hitLog)
	}
}

func TestKeyLevel429WindowAndDistinctModelGuards(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"Quota exceeded"}}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"model-a", "model-b", "model-c"}

	fakeNow := time.Date(2026, 12, 17, 14, 0, 0, 0, time.UTC)
	client := NewClient(cfg, nil)
	client.nowFn = func() time.Time { return fakeNow }

	// Two 429s on the SAME model must NOT trigger key-level cooldown.
	client.recordFailure(0, "model-a", &APIError{StatusCode: http.StatusTooManyRequests, Message: "429"})
	fakeNow = fakeNow.Add(2 * time.Second)
	client.recordFailure(0, "model-a", &APIError{StatusCode: http.StatusTooManyRequests, Message: "429"})
	if client.AllKeysUnavailable() {
		t.Fatalf("429 on same model twice must not trigger key-level cooldown")
	}

	// A 429 on a second distinct model AFTER the 15s window expires must NOT trigger key-level cooldown.
	fakeNow = fakeNow.Add(16 * time.Second)
	client.recordFailure(0, "model-b", &APIError{StatusCode: http.StatusTooManyRequests, Message: "429"})
	if client.AllKeysUnavailable() {
		t.Fatalf("429 on second model outside 15s window must not trigger key-level cooldown")
	}

	// A 429 on a third distinct model WITHIN 15s of model-b DOES trigger 60s key-level cooldown.
	fakeNow = fakeNow.Add(5 * time.Second)
	client.recordFailure(0, "model-c", &APIError{StatusCode: http.StatusTooManyRequests, Message: "429"})
	if !client.AllKeysUnavailable() {
		t.Fatalf("expected key-level cooldown after 429 on 2 distinct models within 15s")
	}
}

func TestFastFailAttemptTimeoutGemmaAndStreamingSafety(t *testing.T) {
	// 1. Verify default and configured timeout mapping (12s default, 8s gemma).
	defClient := NewClient(config.Default(), nil)
	if got := defClient.attemptTimeoutForModel("gemini-3.5-flash-lite"); got != 12*time.Second {
		t.Fatalf("expected 12s default attempt timeout, got %v", got)
	}
	if got := defClient.attemptTimeoutForModel("gemma-4-31b-it"); got != 8*time.Second {
		t.Fatalf("expected 8s gemma timeout, got %v", got)
	}

	customCfg := config.Default()
	customCfg.AIStudioAttemptTimeoutSec = 15
	customCfg.AIStudioGemmaTimeoutSec = 6
	customClient := NewClient(customCfg, nil)
	if got := customClient.attemptTimeoutForModel("gemini-4-hydrogen"); got != 15*time.Second {
		t.Fatalf("expected 15s custom attempt timeout, got %v", got)
	}
	if got := customClient.attemptTimeoutForModel("gemma-4-26b-a4b-it"); got != 6*time.Second {
		t.Fatalf("expected 6s custom gemma timeout, got %v", got)
	}

	// 2. Slow-header Gemma model fails fast and immediately hands off to next Gemini model,
	//    while a streaming response that already sent first bytes is NOT killed mid-stream.
	var hitModels []string
	stopHandlers := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.Contains(r.URL.Path, "gemma-4-31b-it"):
			hitModels = append(hitModels, "gemma-4-31b-it")
			// Simulate hung Gemma 503 queue before headers.
			select {
			case <-r.Context().Done():
			case <-stopHandlers:
			case <-time.After(5 * time.Second):
			}
			return
		case strings.Contains(r.URL.Path, "gemini-3.5-flash-lite"):
			hitModels = append(hitModels, "gemini-3.5-flash-lite")
			// Simulate 200 OK headers followed by hung first body byte.
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			select {
			case <-r.Context().Done():
			case <-stopHandlers:
			case <-time.After(5 * time.Second):
			}
			return
		default:
			hitModels = append(hitModels, "gemini-3.8-flash")
			if strings.Contains(r.URL.RawQuery, "alt=sse") {
				w.Header().Set("Content-Type", "text/event-stream")
				flusher, _ := w.(http.Flusher)
				// First chunk arrives immediately (< attemptTimeout).
				_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello \"}]}}]}\n\n"))
				if flusher != nil {
					flusher.Flush()
				}
				// Pause longer than attemptTimeout (110ms > 45ms) before sending second chunk.
				time.Sleep(110 * time.Millisecond)
				_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"stream!\"}]},\"finishReason\":\"STOP\"}]}\n\n"))
				if flusher != nil {
					flusher.Flush()
				}
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Fast fallback!"}]}}]}`))
		}
	}))
	defer srv.Close()
	defer close(stopHandlers)

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"gemma-4-31b-it", "gemini-3.5-flash-lite", "gemini-3.8-flash"}

	client := NewClient(cfg, nil)
	client.SetAttemptTimeouts(45*time.Millisecond, 25*time.Millisecond)

	start := time.Now()
	var streamed strings.Builder
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model:    "claude-haiku-4-5",
		Stream:   true,
		Messages: []models.OpenAIMessage{{Role: "user", Content: "hi"}},
	}, func(delta string) error {
		streamed.WriteString(delta)
		return nil
	})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("expected fast-fail cascade to streaming model, got %v", err)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("expected fast-fail + stream to complete quickly, took %v", elapsed)
	}
	if streamed.String() != "Hello stream!" || res.Text != "Hello stream!" {
		t.Fatalf("expected uninterrupted stream 'Hello stream!', got %q / %q", streamed.String(), res.Text)
	}
	if res.ModelUsed != "gemini-3.8-flash" {
		t.Fatalf("expected gemini-3.8-flash after fast-fails, got %s", res.ModelUsed)
	}
	if len(hitModels) != 3 {
		t.Fatalf("expected 3 attempts (gemma timeout, flash-lite first-byte timeout, flash success), got %v", hitModels)
	}
}
package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

func make119AnthropicTools() []map[string]any {
	tools := make([]map[string]any, 0, 119)
	core := []string{"Bash", "Read", "Edit", "Write", "Grep", "Glob"}
	for _, name := range core {
		tools = append(tools, map[string]any{
			"name":        name,
			"description": fmt.Sprintf("Core tool %s for local workspace operations and file manipulation.", name),
			"input_schema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path":    map[string]any{"type": "string"},
					"command": map[string]any{"type": "string"},
				},
				"required": []string{"path"},
			},
		})
	}
	for i := len(tools); i < 119; i++ {
		tools = append(tools, map[string]any{
			"name":        fmt.Sprintf("mcp__server__tool_%03d", i),
			"description": fmt.Sprintf("Execute remote MCP action %03d with verbose schema examples and boilerplate documentation.", i),
			"input_schema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"target_id": map[string]any{"type": "string"},
					"dry_run":   map[string]any{"type": "boolean"},
				},
				"required": []string{"target_id"},
			},
		})
	}
	return tools
}

func TestShouldBypassToolsClassifier(t *testing.T) {
	cfg := config.Default()
	if !cfg.SmartToolBypass {
		t.Fatalf("expected cfg.SmartToolBypass default to be true")
	}

	sampleTools := []models.OpenAITool{{
		Type: "function",
		Function: models.OpenAIFunction{
			Name:        "Read",
			Description: "Read file",
		},
	}}

	plainCases := []struct {
		name string
		req  models.OpenAIChatRequest
	}{
		{
			name: "plain question with auto",
			req: models.OpenAIChatRequest{
				Tools:      sampleTools,
				ToolChoice: "auto",
				Messages:   []models.OpenAIMessage{{Role: "user", Content: "What is the difference between TCP and UDP?"}},
			},
		},
		{
			name: "plain chat with empty tool_choice",
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Hello! How are you today?"}},
			},
		},
		{
			name: "plain question with system-reminder boilerplate attached",
			req: models.OpenAIChatRequest{
				Tools:      sampleTools,
				ToolChoice: map[string]any{"type": "auto"},
				Messages: []models.OpenAIMessage{{
					Role:    "user",
					Content: "<system-reminder>CLAUDE.md has bash, read, write, edit, grep, mcp tools.</system-reminder>\n\nSummarize the CAP theorem in 3 bullet points.",
				}},
			},
		},
	}

	for _, tc := range plainCases {
		t.Run("bypass/"+tc.name, func(t *testing.T) {
			if !shouldBypassTools(cfg, tc.req) {
				t.Fatalf("expected tools to be bypassed for %s", tc.name)
			}
		})
	}

	retainCases := []struct {
		name string
		cfg  config.Config
		req  models.OpenAIChatRequest
	}{
		{
			name: "smart_tool_bypass disabled",
			cfg:  func() config.Config { c := cfg; c.SmartToolBypass = false; return c }(),
			req: models.OpenAIChatRequest{
				Tools:      sampleTools,
				ToolChoice: "auto",
				Messages:   []models.OpenAIMessage{{Role: "user", Content: "What is 2+2?"}},
			},
		},
		{
			name: "tool_choice any",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:      sampleTools,
				ToolChoice: "any",
				Messages:   []models.OpenAIMessage{{Role: "user", Content: "What is 2+2?"}},
			},
		},
		{
			name: "tool_choice required",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:      sampleTools,
				ToolChoice: "required",
				Messages:   []models.OpenAIMessage{{Role: "user", Content: "What is 2+2?"}},
			},
		},
		{
			name: "tool_choice specific tool",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:      sampleTools,
				ToolChoice: map[string]any{"type": "tool", "name": "Read"},
				Messages:   []models.OpenAIMessage{{Role: "user", Content: "Hello"}},
			},
		},
		{
			name: "prior tool_use in messages",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools: sampleTools,
				Messages: []models.OpenAIMessage{
					{Role: "user", Content: "Check status"},
					{Role: "assistant", ToolCalls: []models.OpenAIToolCall{{ID: "call_1", Type: "function", Function: models.OpenAIToolCallFunction{Name: "Read"}}}},
					{Role: "user", Content: "What does that mean?"},
				},
			},
		},
		{
			name: "prior tool_result in messages",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools: sampleTools,
				Messages: []models.OpenAIMessage{
					{Role: "tool", ToolCallID: "toolu_1", Name: "Read", Content: "ok"},
					{Role: "user", Content: "Thanks!"},
				},
			},
		},
		{
			name: "read file action",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Read internal/server/messages.go"}},
			},
		},
		{
			name: "write file action",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Write a hello.py script"}},
			},
		},
		{
			name: "edit action",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Edit config.json to enable logging"}},
			},
		},
		{
			name: "run command action",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Run go test ./..."}},
			},
		},
		{
			name: "search action",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Search for SmartToolBypass in the codebase"}},
			},
		},
		{
			name: "create and delete actions",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Create a backup and delete temp.log"}},
			},
		},
		{
			name: "inspect path action",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Inspect /tmp/x.txt"}},
			},
		},
		{
			name: "mcp tool mention",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "Use the MCP github tool to list open PRs"}},
			},
		},
		{
			name: "bare continuation imperative",
			cfg:  cfg,
			req: models.OpenAIChatRequest{
				Tools:    sampleTools,
				Messages: []models.OpenAIMessage{{Role: "user", Content: "go ahead"}},
			},
		},
	}

	for _, tc := range retainCases {
		t.Run("retain/"+tc.name, func(t *testing.T) {
			if shouldBypassTools(tc.cfg, tc.req) {
				t.Fatalf("expected tools to be RETAINED for %s", tc.name)
			}
		})
	}
}

func TestSmartToolBypassEndToEndPayloadShrink(t *testing.T) {
	var lastPrompt string
	cfg := config.Default()
	cfg.LogRequests = false

	app := newTestApp(cfg)
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		raw, _ := io.ReadAll(req.Body)
		vals, _ := url.ParseQuery(string(raw))
		fReq := vals.Get("f.req")
		var outer []any
		if err := json.Unmarshal([]byte(fReq), &outer); err == nil && len(outer) >= 2 {
			if innerStr, ok := outer[1].(string); ok {
				var inner []any
				if err := json.Unmarshal([]byte(innerStr), &inner); err == nil && len(inner) >= 1 {
					if msgArr, ok := inner[0].([]any); ok && len(msgArr) >= 1 {
						lastPrompt, _ = msgArr[0].(string)
					}
				}
			}
		}

		reply := "TCP is connection-oriented while UDP is connectionless."
		if strings.Contains(lastPrompt, "Available tools") {
			reply = "```tool_call\n{\"name\":\"Read\",\"arguments\":{\"path\":\"main.go\"}}\n```"
		}
		frame := fmt.Sprintf(`[["wrb.fr",null,%q]]`, mustJSONString([]any{nil, []string{"c_1", "r_1"}, nil, nil, [][]any{{"rc_1", []string{reply}}}}))
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + frame + "\n")),
		}, nil
	})
	h := app.Handler()
	tools := make119AnthropicTools()

	// 1. Plain Q&A streaming with 119 tools -> bypassed (<1 KB prompt) and live SSE.
	plainPayload, _ := json.Marshal(map[string]any{
		"model":       "claude-sonnet-4-6",
		"max_tokens":  256,
		"stream":      true,
		"tool_choice": map[string]any{"type": "auto"},
		"tools":       tools,
		"messages": []any{
			map[string]any{"role": "user", "content": "What is the difference between TCP and UDP?"},
		},
	})
	req1 := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(plainPayload))
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("plain Q&A failed: %d %s", rec1.Code, rec1.Body.String())
	}
	if len(lastPrompt) >= 1024 {
		t.Fatalf("expected bypassed prompt < 1 KB (1024 bytes), got %d bytes", len(lastPrompt))
	}
	if strings.Contains(lastPrompt, "Available tools") || strings.Contains(lastPrompt, "mcp__server__tool_") {
		t.Fatalf("tools leaked into bypassed prompt: %s", lastPrompt)
	}
	if !strings.Contains(rec1.Body.String(), "TCP is connection-oriented") {
		t.Fatalf("expected plain reply in SSE output, got: %s", rec1.Body.String())
	}

	// 2. Action prompt with 119 tools -> retained (compacted) and parsed as tool_use.
	actionPayload, _ := json.Marshal(map[string]any{
		"model":       "claude-sonnet-4-6",
		"max_tokens":  256,
		"stream":      false,
		"tool_choice": map[string]any{"type": "auto"},
		"tools":       tools,
		"messages": []any{
			map[string]any{"role": "user", "content": "Read main.go and summarize it."},
		},
	})
	req2 := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(actionPayload))
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("action prompt failed: %d %s", rec2.Code, rec2.Body.String())
	}
	if !strings.Contains(lastPrompt, "Available tools (* = required):") || !strings.Contains(lastPrompt, "mcp__server__tool_118") {
		t.Fatalf("expected compact 119-tool index on action prompt, got len=%d", len(lastPrompt))
	}
	if len(lastPrompt) > 9500 {
		t.Fatalf("expected compacted 119-tool prompt <= 9.5 KB, got %d bytes", len(lastPrompt))
	}
	var msg2 map[string]any
	if err := json.Unmarshal(rec2.Body.Bytes(), &msg2); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	if msg2["stop_reason"] != "tool_use" {
		t.Fatalf("expected stop_reason=tool_use, got %v", msg2["stop_reason"])
	}

	// 3. Forced tool_choice={"type":"any"} on plain question -> tools retained.
	anyPayload, _ := json.Marshal(map[string]any{
		"model":       "claude-sonnet-4-6",
		"max_tokens":  256,
		"stream":      false,
		"tool_choice": map[string]any{"type": "any"},
		"tools":       tools,
		"messages": []any{
			map[string]any{"role": "user", "content": "What is 2+2?"},
		},
	})
	req3 := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewReader(anyPayload))
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK {
		t.Fatalf("tool_choice=any failed: %d %s", rec3.Code, rec3.Body.String())
	}
	if !strings.Contains(lastPrompt, "Available tools") {
		t.Fatalf("expected tools retained for tool_choice=any")
	}
}

func TestAIStudioAllKeysCooldownImmediateWebFallback(t *testing.T) {
	var aiStudioCalls atomic.Int32
	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		aiStudioCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"code":429,"message":"quota exceeded"}}`))
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaKeyCooldownTest"}
	cfg.AIStudioHaikuModels = []string{"gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"}
	cfg.AIStudioFallbackToWeb = true

	app := newTestApp(cfg)
	var webCalls atomic.Int32
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		webCalls.Add(1)
		frame := `[["wrb.fr",null,"[null,[\"c_fb\",\"r_fb\"],null,null,[[\"rc_fb\",[\"Gemini Web immediate fallback ok\"]]]]"]]`
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + frame + "\n")),
		}, nil
	})

	h := app.Handler()
	body := `{"model":"claude-haiku-4-5","max_tokens":128,"stream":false,"messages":[{"role":"user","content":"Say hi"}]}`

	// Request 1: hits 429 on 2 distinct models -> triggers 60s key-level cooldown, falls back to Web.
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec1.Code != http.StatusOK || !strings.Contains(rec1.Body.String(), "Gemini Web immediate fallback ok") {
		t.Fatalf("req1 fallback failed: %d %s", rec1.Code, rec1.Body.String())
	}
	callsAfterReq1 := aiStudioCalls.Load()
	if callsAfterReq1 != 2 {
		t.Fatalf("expected 2 AI Studio calls (key cooldown after 2nd 429), got %d", callsAfterReq1)
	}
	if !app.AIStudio.AllKeysUnavailable() {
		t.Fatalf("expected AllKeysUnavailable() to be true after key cooldown")
	}

	// Request 2: AllKeysUnavailable() is true -> zero AI Studio calls, immediate Gemini Web fallback.
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec2.Code != http.StatusOK || !strings.Contains(rec2.Body.String(), "Gemini Web immediate fallback ok") {
		t.Fatalf("req2 immediate fallback failed: %d %s", rec2.Code, rec2.Body.String())
	}
	if aiStudioCalls.Load() != callsAfterReq1 {
		t.Fatalf("expected 0 extra AI Studio calls when all keys in cooldown, got %d -> %d", callsAfterReq1, aiStudioCalls.Load())
	}
	if webCalls.Load() != 2 {
		t.Fatalf("expected 2 Gemini Web calls, got %d", webCalls.Load())
	}
}

func mustJSONString(v any) string {
	b, _ := json.Marshal(v)
	return string(b)
}
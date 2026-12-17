package aistudio

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

func TestSanitizeJSONSchema(t *testing.T) {
	raw := map[string]any{
		"$schema":              "http://json-schema.org/draft-07/schema#",
		"type":                 "object",
		"additionalProperties": false,
		"properties": map[string]any{
			"city": map[string]any{
				"type":        "string",
				"description": "City name",
			},
			"unit": map[string]any{
				"const": "celsius",
			},
			"limit": map[string]any{
				"type":             []any{"integer", "null"},
				"exclusiveMinimum": 0,
			},
			"tag": map[string]any{
				"anyOf": []any{
					map[string]any{"type": "string"},
					map[string]any{"type": "null"},
				},
			},
			"choice": map[string]any{
				"oneOf": []any{
					map[string]any{"type": "string"},
					map[string]any{"type": "number"},
				},
			},
		},
		"required": []any{"city", "non_existent_field"},
	}

	got := SanitizeJSONSchema(raw)

	if got["type"] != "OBJECT" {
		t.Fatalf("expected root type OBJECT, got %v", got["type"])
	}
	for _, forbidden := range []string{"$schema", "additionalProperties"} {
		if _, exists := got[forbidden]; exists {
			t.Fatalf("expected %s to be stripped", forbidden)
		}
	}

	reqSlice, ok := got["required"].([]string)
	if !ok || len(reqSlice) != 1 || reqSlice[0] != "city" {
		t.Fatalf("expected required=[city], got %#v", got["required"])
	}

	props := got["properties"].(map[string]any)

	unit := props["unit"].(map[string]any)
	if unit["type"] != "STRING" {
		t.Fatalf("expected unit type STRING, got %v", unit["type"])
	}
	if enumSlice, ok := unit["enum"].([]any); !ok || len(enumSlice) != 1 || enumSlice[0] != "celsius" {
		t.Fatalf("expected const->enum [celsius], got %#v", unit["enum"])
	}

	limit := props["limit"].(map[string]any)
	if limit["type"] != "INTEGER" || limit["nullable"] != true {
		t.Fatalf("expected limit INTEGER nullable=true, got %#v", limit)
	}
	if _, exists := limit["exclusiveMinimum"]; exists {
		t.Fatalf("expected exclusiveMinimum to be stripped")
	}

	tag := props["tag"].(map[string]any)
	if tag["type"] != "STRING" || tag["nullable"] != true {
		t.Fatalf("expected nullable union collapsed to STRING nullable=true, got %#v", tag)
	}

	choice := props["choice"].(map[string]any)
	if anyOf, ok := choice["anyOf"].([]any); !ok || len(anyOf) != 2 {
		t.Fatalf("expected oneOf->anyOf with 2 branches, got %#v", choice)
	}
}

func TestBuildToolConfig(t *testing.T) {
	cases := []struct {
		name     string
		input    any
		wantMode string
		wantFn   string
	}{
		{"auto", map[string]any{"type": "auto"}, "AUTO", ""},
		{"any", map[string]any{"type": "any"}, "ANY", ""},
		{"none", map[string]any{"type": "none"}, "NONE", ""},
		{"specific tool", map[string]any{"type": "tool", "name": "get_weather"}, "ANY", "get_weather"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := BuildToolConfig(tc.input)
			if got == nil {
				t.Fatalf("expected non-nil toolConfig")
			}
			fcc := got["functionCallingConfig"].(map[string]any)
			if fcc["mode"] != tc.wantMode {
				t.Fatalf("expected mode=%s, got %v", tc.wantMode, fcc["mode"])
			}
			if tc.wantFn != "" {
				names, ok := fcc["allowedFunctionNames"].([]string)
				if !ok || len(names) != 1 || names[0] != tc.wantFn {
					t.Fatalf("expected allowedFunctionNames=[%s], got %#v", tc.wantFn, fcc["allowedFunctionNames"])
				}
			}
		})
	}
}

func TestFinishReasonMapping(t *testing.T) {
	if got := mapFinishReason("STOP", false); got != "end_turn" {
		t.Fatalf("STOP -> expected end_turn, got %s", got)
	}
	if got := mapFinishReason("MAX_TOKENS", false); got != "max_tokens" {
		t.Fatalf("MAX_TOKENS -> expected max_tokens, got %s", got)
	}
	if got := mapFinishReason("SAFETY", false); got != "refusal" {
		t.Fatalf("SAFETY -> expected refusal, got %s", got)
	}
	if got := mapFinishReason("STOP", true); got != "tool_use" {
		t.Fatalf("tool calls -> expected tool_use, got %s", got)
	}
}

func TestNativeToolCallingAndThoughtSignature(t *testing.T) {
	var capturedPayloads []map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload map[string]any
		_ = json.Unmarshal(body, &payload)
		capturedPayloads = append(capturedPayloads, payload)

		if len(capturedPayloads) == 1 {
			// Turn 1: return SSE with functionCall + thoughtSignature
			w.Header().Set("Content-Type", "text/event-stream")
			chunk := map[string]any{
				"candidates": []any{
					map[string]any{
						"content": map[string]any{
							"role": "model",
							"parts": []any{
								map[string]any{
									"functionCall": map[string]any{
										"name": "get_weather",
										"args": map[string]any{"city": "Jaipur"},
									},
									"thoughtSignature": "sig_abc_123",
								},
							},
						},
						"finishReason": "STOP",
					},
				},
				"usageMetadata": map[string]any{
					"promptTokenCount":     42,
					"candidatesTokenCount": 12,
				},
			}
			b, _ := json.Marshal(chunk)
			_, _ = w.Write([]byte("data: " + string(b) + "\n\n"))
			return
		}

		// Turn 2: return final text answer
		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"candidates": []any{
				map[string]any{
					"content": map[string]any{
						"role": "model",
						"parts": []any{
							map[string]any{"text": "Jaipur is 32C and sunny."},
						},
					},
					"finishReason": "STOP",
				},
			},
			"usageMetadata": map[string]any{
				"promptTokenCount":     60,
				"candidatesTokenCount": 8,
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"test-key-1"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioStripTools = false
	cfg.AIStudioGoogleSearch = false
	cfg.AIStudioCompactSystem = false

	client := NewClient(cfg, nil)

	// Turn 1 request with native tool + tool_choice + stopSequences + maxTokens
	req1 := models.OpenAIChatRequest{
		Model:         "claude-haiku-4-5",
		Stream:        true,
		MaxTokens:     512,
		StopSequences: []string{"DONE"},
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "What is the weather in Jaipur?"},
		},
		Tools: []models.OpenAITool{
			{
				Type: "function",
				Function: models.OpenAIFunction{
					Name:        "get_weather",
					Description: "Get weather for a city",
					Parameters: map[string]any{
						"$schema":              "http://json-schema.org/draft-07/schema#",
						"type":                 "object",
						"additionalProperties": false,
						"properties": map[string]any{
							"city": map[string]any{"type": "string"},
						},
						"required": []any{"city"},
					},
				},
			},
		},
		ToolChoice: map[string]any{"type": "tool", "name": "get_weather"},
	}

	res1, err := client.Generate(context.Background(), req1, func(string) error { return nil })
	if err != nil {
		t.Fatalf("Turn 1 failed: %v", err)
	}
	if res1.StopReason != "tool_use" {
		t.Fatalf("expected stop_reason=tool_use, got %s", res1.StopReason)
	}
	if len(res1.ToolCalls) != 1 || res1.ToolCalls[0].Function.Name != "get_weather" {
		t.Fatalf("expected 1 get_weather tool call, got %#v", res1.ToolCalls)
	}
	callID := res1.ToolCalls[0].ID

	// Verify Turn 1 payload carried functionDeclarations, toolConfig, and generationConfig
	p1 := capturedPayloads[0]
	if _, ok := p1["tools"]; !ok {
		t.Fatalf("expected tools in Turn 1 payload")
	}
	if _, ok := p1["toolConfig"]; !ok {
		t.Fatalf("expected toolConfig in Turn 1 payload")
	}
	genCfg := p1["generationConfig"].(map[string]any)
	if int(genCfg["maxOutputTokens"].(float64)) != 512 {
		t.Fatalf("expected maxOutputTokens=512, got %v", genCfg["maxOutputTokens"])
	}
	if stops, ok := genCfg["stopSequences"].([]any); !ok || len(stops) != 1 || stops[0] != "DONE" {
		t.Fatalf("expected stopSequences=[DONE], got %#v", genCfg["stopSequences"])
	}

	// Turn 2: send assistant tool_use + tool_result back
	req2 := models.OpenAIChatRequest{
		Model:  "claude-haiku-4-5",
		Stream: false,
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "What is the weather in Jaipur?"},
			{Role: "assistant", ToolCalls: res1.ToolCalls},
			{Role: "tool", ToolCallID: callID, Content: `{"temp":"32C"}`},
		},
		Tools: req1.Tools,
	}

	res2, err := client.Generate(context.Background(), req2, nil)
	if err != nil {
		t.Fatalf("Turn 2 failed: %v", err)
	}
	if res2.StopReason != "end_turn" || !strings.Contains(res2.Text, "32C") {
		t.Fatalf("unexpected Turn 2 result: %#v", res2)
	}

	// Verify Turn 2 replayed thoughtSignature and functionResponse
	p2Bytes, _ := json.Marshal(capturedPayloads[1])
	p2Str := string(p2Bytes)
	if !strings.Contains(p2Str, `"thoughtSignature":"sig_abc_123"`) {
		t.Fatalf("expected cached thoughtSignature in Turn 2 payload, got: %s", p2Str)
	}
	if !strings.Contains(p2Str, `"functionResponse"`) {
		t.Fatalf("expected functionResponse in Turn 2 payload, got: %s", p2Str)
	}
}

func TestMultimodalPDFSkipsGemmaAndUsesInlineData(t *testing.T) {
	var requestedPaths []string
	var capturedBody string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestedPaths = append(requestedPaths, r.URL.Path)
		b, _ := io.ReadAll(r.Body)
		capturedBody = string(b)

		w.Header().Set("Content-Type", "application/json")
		resp := map[string]any{
			"candidates": []any{
				map[string]any{
					"content": map[string]any{
						"role":  "model",
						"parts": []any{map[string]any{"text": "PDF extracted successfully."}},
					},
					"finishReason": "STOP",
				},
			},
		}
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"test-key-1"}
	// Put Gemma first to prove PDF skips Gemma and routes directly to Gemini!
	cfg.AIStudioHaikuModels = []string{"gemma-4-31b-it", "gemini-2.5-flash"}
	cfg.AIStudioStripTools = true
	cfg.AIStudioGoogleSearch = false

	client := NewClient(cfg, nil)

	req := models.OpenAIChatRequest{
		Model:  "claude-sonnet-4-6",
		Stream: false,
		Messages: []models.OpenAIMessage{
			{
				Role: "user",
				Content: []any{
					map[string]any{
						"type": "image_url",
						"image_url": map[string]any{
							"url": "data:application/pdf;base64,JVBERi0xLjQK",
						},
					},
					map[string]any{
						"type": "text",
						"text": "Extract text from this PDF",
					},
				},
			},
		},
	}

	res, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("PDF multimodal request failed: %v", err)
	}
	if res.ModelUsed != "gemini-2.5-flash" {
		t.Fatalf("expected Gemma to be skipped for PDF and gemini-2.5-flash used, got %s", res.ModelUsed)
	}
	if len(requestedPaths) != 1 || !strings.Contains(requestedPaths[0], "gemini-2.5-flash") {
		t.Fatalf("expected only gemini-2.5-flash to be called, got %v", requestedPaths)
	}
	if !strings.Contains(capturedBody, `"mimeType":"application/pdf"`) || !strings.Contains(capturedBody, `"data":"JVBERi0xLjQK"`) {
		t.Fatalf("expected inlineData PDF part in payload, got %s", capturedBody)
	}
}

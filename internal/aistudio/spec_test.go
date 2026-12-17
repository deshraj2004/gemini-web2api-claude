package aistudio

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/gif"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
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

func TestSanitizeJSONSchemaComplexMCP(t *testing.T) {
	raw := map[string]any{
		"$schema":               "https://json-schema.org/draft/2020-12/schema",
		"$id":                   "https://example.com/mcp-tool.json",
		"unevaluatedProperties": false,
		"$defs": map[string]any{
			"Address": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"street": map[string]any{"type": "string", "minLength": 1, "maxLength": 100, "pattern": "^[a-zA-Z0-9 ]+$"},
					"zip":    map[string]any{"type": "string", "format": "postal-code"},
				},
				"required": []any{"street"},
			},
			"TreeNode": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"label": map[string]any{"type": "string"},
					"next":  map[string]any{"$ref": "#/$defs/TreeNode"},
				},
				"required": []any{"label"},
			},
		},
		"type": "object",
		"properties": map[string]any{
			"home": map[string]any{
				"$ref":        "#/$defs/Address",
				"description": "Primary address",
			},
			"profile": map[string]any{
				"allOf": []any{
					map[string]any{"$ref": "#/$defs/Address"},
					map[string]any{
						"properties": map[string]any{
							"created_at": map[string]any{"type": "string", "format": "date-time", "default": "now"},
							"homepage":   map[string]any{"type": "string", "format": "uri"},
						},
						"required": []any{"created_at"},
					},
				},
			},
			"tree": map[string]any{
				"$ref": "#/$defs/TreeNode",
			},
			"tags": map[string]any{
				"type": "array", // missing items -> must default to STRING
			},
			"status": map[string]any{
				"type": "string",
				"oneOf": []any{
					map[string]any{"const": "open"},
					map[string]any{"const": "closed"},
				},
			},
			"numeric_enum": map[string]any{
				"enum": []any{1, 2, nil},
			},
			"metadata": map[string]any{
				"type":                 "object",
				"additionalProperties": map[string]any{"type": "string"},
			},
			"guarded": map[string]any{
				"type":              []string{"string", "null"},
				"propertyNames":     map[string]any{"pattern": "^[a-z]+$"},
				"patternProperties": map[string]any{"^x-": map[string]any{"type": "string"}},
				"not":               map[string]any{"type": "integer"},
				"if":                map[string]any{"properties": map[string]any{"a": map[string]any{"const": 1}}},
				"then":              map[string]any{"required": []any{"b"}},
				"else":              map[string]any{"required": []any{"c"}},
				"exclusiveMaximum":  99,
			},
		},
		"required": []any{"home", "tree"},
	}

	got := SanitizeJSONSchema(raw)
	b, _ := json.Marshal(got)
	jsonStr := string(b)

	forbiddenKeys := []string{
		`"$schema"`, `"$id"`, `"$defs"`, `"definitions"`, `"$ref"`,
		`"additionalProperties"`, `"unevaluatedProperties"`, `"default"`,
		`"exclusiveMinimum"`, `"exclusiveMaximum"`, `"minLength"`, `"maxLength"`,
		`"pattern"`, `"propertyNames"`, `"patternProperties"`, `"not"`,
		`"if"`, `"then"`, `"else"`, `"allOf"`, `"oneOf"`, `"const"`,
		`"postal-code"`, `"uri"`,
	}
	for _, k := range forbiddenKeys {
		if strings.Contains(jsonStr, k) {
			t.Fatalf("forbidden keyword %s remained in sanitized schema: %s", k, jsonStr)
		}
	}

	props := got["properties"].(map[string]any)

	// Verify $ref resolution + sibling description preservation.
	home := props["home"].(map[string]any)
	if home["type"] != "OBJECT" || home["description"] != "Primary address" {
		t.Fatalf("unexpected resolved home schema: %#v", home)
	}
	if _, ok := home["properties"].(map[string]any)["street"]; !ok {
		t.Fatalf("expected street property from $defs/Address, got %#v", home)
	}

	// Verify allOf merged properties & kept supported date-time format.
	profile := props["profile"].(map[string]any)
	pProps := profile["properties"].(map[string]any)
	if pProps["created_at"].(map[string]any)["format"] != "date-time" {
		t.Fatalf("expected supported date-time format preserved, got %#v", pProps["created_at"])
	}

	// Verify cycle guard terminated cleanly.
	tree := props["tree"].(map[string]any)
	if tree["type"] != "OBJECT" {
		t.Fatalf("expected TreeNode OBJECT, got %#v", tree)
	}

	// Verify array without items defaulted to STRING items.
	tags := props["tags"].(map[string]any)
	if tags["type"] != "ARRAY" || tags["items"].(map[string]any)["type"] != "STRING" {
		t.Fatalf("expected array items defaulted to STRING, got %#v", tags)
	}

	// Verify oneOf of consts collapsed into string enum without conflicting type/anyOf.
	status := props["status"].(map[string]any)
	if status["type"] != "STRING" || len(status["enum"].([]any)) != 2 {
		t.Fatalf("expected collapsed const enum, got %#v", status)
	}

	// Verify numeric+null enum normalized to string enum + nullable.
	numEnum := props["numeric_enum"].(map[string]any)
	if numEnum["type"] != "STRING" || numEnum["nullable"] != true || len(numEnum["enum"].([]any)) != 2 {
		t.Fatalf("expected stringified nullable enum, got %#v", numEnum)
	}

	// Verify nested empty object normalized to STRING (no empty OBJECT properties).
	meta := props["metadata"].(map[string]any)
	if meta["type"] != "STRING" {
		t.Fatalf("expected nested empty object normalized to STRING, got %#v", meta)
	}

	// Verify 35+ MCP tool declarations + zero-arg tool omits `parameters`.
	var tools []models.OpenAITool
	tools = append(tools, models.OpenAITool{
		Type: "function",
		Function: models.OpenAIFunction{
			Name:        "zero_arg_ping",
			Description: "Ping tool with empty properties",
			Parameters: map[string]any{
				"$schema":              "http://json-schema.org/draft-07/schema#",
				"type":                 "object",
				"properties":           map[string]any{},
				"additionalProperties": false,
			},
		},
	})
	for i := 0; i < 36; i++ {
		tools = append(tools, models.OpenAITool{
			Type: "function",
			Function: models.OpenAIFunction{
				Name:        "mcp_tool_" + strconv.Itoa(i),
				Description: "MCP tool",
				Parameters:  raw,
			},
		})
	}
	decls := BuildFunctionDeclarations(tools)
	if len(decls) != 37 {
		t.Fatalf("expected 37 tool declarations, got %d", len(decls))
	}
	if _, hasParams := decls[0]["parameters"]; hasParams {
		t.Fatalf("expected zero-arg tool to omit parameters, got %#v", decls[0])
	}
}

func TestToolRoundTripHistoryTrimIsErrorAndSkipSigFallback(t *testing.T) {
	var capturedPayload map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedPayload)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Handled error and screenshot."}]},"finishReason":"STOP"}]}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"test-key"}
	cfg.AIStudioHaikuModels = []string{"gemini-3.5-flash-lite"}
	cfg.AIStudioStripTools = false
	cfg.AIStudioCompactSystem = false
	// Choose MaxHistory=3 where naive slicing from tail of 5 messages would land on role="tool"!
	cfg.AIStudioMaxHistory = 3

	client := NewClient(cfg, nil)
	pngB64 := "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

	req := models.OpenAIChatRequest{
		Model: "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "older question"},
			{Role: "assistant", Content: "older answer"},
			{Role: "user", Content: "take a screenshot"},
			{
				Role: "assistant",
				ToolCalls: []models.OpenAIToolCall{
					{
						ID:   "toolu_uncached_999",
						Type: "function",
						Function: models.OpenAIToolCallFunction{
							Name:      "screenshot",
							Arguments: `{"tab":"main"}`,
						},
					},
				},
			},
			{
				Role:       "tool",
				ToolCallID: "toolu_uncached_999",
				// Intentionally omit Name to test lookup from prior ToolCalls; include [Error] + image.
				Content: []any{
					map[string]any{"type": "text", "text": "[Error] capture warning"},
					map[string]any{"type": "image", "media_type": "image/png", "data": pngB64},
				},
			},
		},
		Tools: []models.OpenAITool{
			{
				Type: "function",
				Function: models.OpenAIFunction{
					Name: "screenshot",
					Parameters: map[string]any{
						"type":       "object",
						"properties": map[string]any{"tab": map[string]any{"type": "string"}},
					},
				},
			},
		},
		// Also test unknown allowedFunctionNames fallback to AUTO.
		ToolChoice: map[string]any{"type": "tool", "name": "nonexistent_tool"},
	}

	res, err := client.Generate(context.Background(), req, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(res.Text, "Handled error") {
		t.Fatalf("unexpected response: %+v", res)
	}

	rawBytes, _ := json.Marshal(capturedPayload)
	rawStr := string(rawBytes)

	if !strings.Contains(rawStr, `"thoughtSignature":"skip_thought_signature_validator"`) {
		t.Fatalf("expected skip_thought_signature_validator fallback in payload: %s", rawStr)
	}
	if !strings.Contains(rawStr, `"name":"screenshot"`) {
		t.Fatalf("expected resolved functionResponse name=screenshot in payload: %s", rawStr)
	}
	if !strings.Contains(rawStr, `"is_error":true`) {
		t.Fatalf("expected is_error:true in functionResponse payload: %s", rawStr)
	}
	if !strings.Contains(rawStr, `"inlineData":{"data":"`+pngB64) {
		t.Fatalf("expected tool_result inlineData image preserved in payload: %s", rawStr)
	}
	tc := capturedPayload["toolConfig"].(map[string]any)["functionCallingConfig"].(map[string]any)
	if tc["mode"] != "AUTO" {
		t.Fatalf("expected unknown allowedFunctionNames to fall back to AUTO, got %#v", tc)
	}
}

func TestMultimodalGIFNormalizationURLAndLargePayload(t *testing.T) {
	// Create a valid 1x1 GIF89a image.
	var gifBuf bytes.Buffer
	img := image.NewPaletted(image.Rect(0, 0, 1, 1), color.Palette{color.Black, color.White})
	if err := gif.Encode(&gifBuf, img, nil); err != nil {
		t.Fatalf("failed to encode test gif: %v", err)
	}
	gifBytes := gifBuf.Bytes()
	gifB64 := base64.StdEncoding.EncodeToString(gifBytes)

	// Serve a remote PNG via HTTP for URL-based image attachment testing.
	mediaSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/gif")
		_, _ = w.Write(gifBytes)
	}))
	defer mediaSrv.Close()

	var capturedPayload string
	attempt := 0
	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempt++
		b, _ := io.ReadAll(r.Body)
		capturedPayload = string(b)

		// First attempt returns 400 (e.g., rejecting tools) -> verify minimalMode retry
		// still preserves images instead of silently dropping them!
		if attempt == 1 {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"Tools not allowed with this input"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Both images received as PNG."}]}}]}`))
	}))
	defer apiSrv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = apiSrv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioStripTools = false

	client := NewClient(cfg, nil)
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model: "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{
			{
				Role: "user",
				Content: []any{
					map[string]any{"type": "image", "media_type": "image/gif", "data": gifB64},
					map[string]any{"type": "image", "url": mediaSrv.URL + "/anim.gif"},
					map[string]any{"type": "text", "text": "Inspect both images"},
				},
			},
		},
		Tools: []models.OpenAITool{{Type: "function", Function: models.OpenAIFunction{Name: "noop"}}},
	}, nil)
	if err != nil {
		t.Fatalf("expected recovery with preserved images, got %v", err)
	}
	if res.Text != "Both images received as PNG." {
		t.Fatalf("unexpected response: %+v", res)
	}
	if strings.Contains(capturedPayload, "image/gif") {
		t.Fatalf("expected image/gif to be transcoded to image/png, got %s", capturedPayload)
	}
	if strings.Count(capturedPayload, `"mimeType":"image/png"`) != 2 {
		t.Fatalf("expected 2 image/png inlineData parts preserved across minimalMode retry, got %s", capturedPayload)
	}

	// Verify oversized (>32 MB) attachment fails cleanly with 400 APIError.
	oversizedB64 := strings.Repeat("A", 44*1024*1024)
	_, err = client.Generate(context.Background(), models.OpenAIChatRequest{
		Model: "claude-haiku-4-5",
		Messages: []models.OpenAIMessage{
			{
				Role: "user",
				Content: []any{
					map[string]any{"type": "document", "media_type": "application/pdf", "data": oversizedB64},
				},
			},
		},
	}, nil)
	if err == nil || !strings.Contains(err.Error(), "32 MB") {
		t.Fatalf("expected 32 MB limit error, got %v", err)
	}
}

func TestSamplingParamsAndDisableParallelToolUse(t *testing.T) {
	var capturedPayload map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&capturedPayload)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"candidates":[{
				"finishReason":"STOP",
				"content":{"parts":[
					{"functionCall":{"name":"fn_a","args":{"x":1}},"thoughtSignature":"sig_a"},
					{"functionCall":{"name":"fn_b","args":{"y":2}},"thoughtSignature":"sig_b"}
				]}
			}]
		}`))
	}))
	defer srv.Close()

	cfg := config.Default()
	cfg.AIStudioBaseURL = srv.URL
	cfg.AIStudioAPIKeys = []string{"key-1"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioStripTools = false

	temp := 0.25
	topP := 0.9
	topK := 40
	client := NewClient(cfg, nil)
	res, err := client.Generate(context.Background(), models.OpenAIChatRequest{
		Model:                  "claude-haiku-4-5",
		MaxTokens:              256,
		Temperature:            &temp,
		TopP:                   &topP,
		TopK:                   &topK,
		DisableParallelToolUse: true,
		Messages:               []models.OpenAIMessage{{Role: "user", Content: "run one tool"}},
		Tools: []models.OpenAITool{
			{Type: "function", Function: models.OpenAIFunction{Name: "fn_a", Parameters: map[string]any{"type": "object", "properties": map[string]any{"x": map[string]any{"type": "integer"}}}}},
			{Type: "function", Function: models.OpenAIFunction{Name: "fn_b", Parameters: map[string]any{"type": "object", "properties": map[string]any{"y": map[string]any{"type": "integer"}}}}},
		},
	}, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(res.ToolCalls) != 1 || res.ToolCalls[0].Function.Name != "fn_a" {
		t.Fatalf("expected DisableParallelToolUse to keep 1 tool call, got %#v", res.ToolCalls)
	}
	genCfg := capturedPayload["generationConfig"].(map[string]any)
	if genCfg["temperature"] != 0.25 || genCfg["topP"] != 0.9 || int(genCfg["topK"].(float64)) != 40 {
		t.Fatalf("unexpected sampling params in generationConfig: %#v", genCfg)
	}
}
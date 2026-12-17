package format

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

func TestAnthropicToChatRequest(t *testing.T) {
	req := map[string]any{
		"model":       "claude-sonnet-4-20250514",
		"max_tokens":  float64(2048),
		"temperature": float64(0.4),
		"top_p":       float64(0.9),
		"top_k":       float64(40),
		"metadata":    map[string]any{"user_id": "user_123"},
		"stop_sequences": []any{
			"STOP_HERE",
		},
		"system": []any{
			map[string]any{"type": "text", "text": "x-anthropic-billing-header: cc_version=1"},
			map[string]any{
				"type":          "text",
				"text":          "You are a coding assistant.",
				"cache_control": map[string]any{"type": "ephemeral"},
			},
			map[string]any{"type": "text", "text": "Be concise."},
		},
		"tools": []any{
			map[string]any{
				"name":        "Bash",
				"description": "Run shell commands",
				"input_schema": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"command": map[string]any{"type": "string"},
					},
				},
			},
		},
		"tool_choice": map[string]any{"type": "tool", "name": "Bash", "disable_parallel_tool_use": true},
		"messages": []any{
			map[string]any{
				"role":    "user",
				"content": "Check git status",
			},
			map[string]any{
				"role": "assistant",
				"content": []any{
					map[string]any{"type": "thinking", "thinking": "Let me reason internally..."},
					map[string]any{"type": "text", "text": "Let me check."},
					map[string]any{
						"type":  "tool_use",
						"id":    "toolu_01",
						"name":  "Bash",
						"input": map[string]any{"command": "git status"},
					},
				},
			},
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{
						"type":        "tool_result",
						"tool_use_id": "toolu_01",
						"content":     "nothing to commit",
					},
					map[string]any{
						"type": "image",
						"source": map[string]any{
							"type":       "base64",
							"media_type": "image/png",
							"data":       "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
						},
					},
				},
			},
		},
	}

	chatReq, err := AnthropicToChatRequest(req)
	if err != nil {
		t.Fatalf("AnthropicToChatRequest error: %v", err)
	}

	if chatReq.MaxTokens != 2048 || len(chatReq.StopSequences) != 1 || chatReq.StopSequences[0] != "STOP_HERE" {
		t.Fatalf("unexpected max_tokens/stop_sequences: %+v", chatReq)
	}
	if chatReq.Temperature == nil || *chatReq.Temperature != 0.4 {
		t.Fatalf("expected temperature=0.4, got %v", chatReq.Temperature)
	}
	if chatReq.TopP == nil || *chatReq.TopP != 0.9 {
		t.Fatalf("expected top_p=0.9, got %v", chatReq.TopP)
	}
	if chatReq.TopK == nil || *chatReq.TopK != 40 {
		t.Fatalf("expected top_k=40, got %v", chatReq.TopK)
	}
	if !chatReq.DisableParallelToolUse {
		t.Fatalf("expected DisableParallelToolUse=true")
	}

	prompt, images, err := MessagesToPrompt(chatReq)
	if err != nil {
		t.Fatalf("MessagesToPrompt error: %v", err)
	}

	for _, want := range []string{
		"[System instruction]: You are a coding assistant.\nBe concise.",
		`You MUST call the tool "Bash"`,
		"Call at most ONE tool per turn",
		`"name":"Bash"`,
		`{"command":"git status"}`,
		"[Tool result for Bash toolu_01]: nothing to commit",
		"[Image attached]",
	} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt missing %q\nprompt:\n%s", want, prompt)
		}
	}
	if strings.Contains(prompt, "x-anthropic-billing-header") || strings.Contains(prompt, "Let me reason internally") {
		t.Errorf("billing header or thinking leaked into prompt:\n%s", prompt)
	}

	if len(images) != 1 || images[0].MIME != "image/png" {
		t.Errorf("expected 1 image/png attachment, got %+v", images)
	}
}

func TestAnthropicToolChoiceVariants(t *testing.T) {
	if got := convertAnthropicToolChoice(map[string]any{"type": "any"}); got != "required" {
		t.Errorf("any -> %v, want required", got)
	}
	if got := convertAnthropicToolChoice(map[string]any{"type": "none"}); got != "none" {
		t.Errorf("none -> %v, want none", got)
	}
	if got := convertAnthropicToolChoice(nil); got != "auto" {
		t.Errorf("nil -> %v, want auto", got)
	}
}

func TestExtractAnthropicThinkOverride(t *testing.T) {
	cases := []struct {
		name      string
		req       map[string]any
		wantThink int
		wantEff   string
		wantOK    bool
	}{
		{"effort xhigh", map[string]any{"output_config": map[string]any{"effort": "xhigh"}}, 0, "xhigh", true},
		{"effort max", map[string]any{"output_config": map[string]any{"effort": "max"}}, 0, "max", true},
		{"effort medium", map[string]any{"output_config": map[string]any{"effort": "medium"}}, 2, "medium", true},
		{"effort low", map[string]any{"output_config": map[string]any{"effort": "low"}}, 4, "low", true},
		{"thinking disabled", map[string]any{"thinking": map[string]any{"type": "disabled"}}, 4, "low", true},
		{"thinking adaptive", map[string]any{"thinking": map[string]any{"type": "adaptive"}}, 2, "medium", true},
		{"thinking enabled 16k", map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": float64(16000)}}, 0, "high", true},
		{"thinking enabled 2k", map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 2048}}, 2, "medium", true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			th, eff, ok := ExtractAnthropicThinkOverride(tc.req)
			if ok != tc.wantOK || th != tc.wantThink || eff != tc.wantEff {
				t.Fatalf("got (%d, %q, %v), want (%d, %q, %v)", th, eff, ok, tc.wantThink, tc.wantEff, tc.wantOK)
			}
		})
	}
}

func TestAnthropicMultimodalMixedNoSilentDrops(t *testing.T) {
	req := map[string]any{
		"model":      "claude-sonnet-4-6",
		"max_tokens": 1024,
		"system":     "Analyze everything.",
		"tools": []any{
			map[string]any{"name": "Read", "input_schema": map[string]any{"type": "object"}},
		},
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": "Compare these files:"},
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ"}},
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/webp", "data": "UklGRg=="}},
					map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/gif", "data": "R0lGODlh"}},
					map[string]any{"type": "image", "source": map[string]any{"type": "url", "url": "https://example.com/photo.jpg"}},
					map[string]any{"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"}},
					map[string]any{"type": "document", "source": map[string]any{"type": "url", "url": "https://example.com/spec.pdf"}},
					map[string]any{"type": "document", "title": "notes.txt", "source": map[string]any{"type": "text", "media_type": "text/plain", "data": "Plain text body"}},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:application/pdf;base64,JVBERi0xLjcK"}},
				},
			},
			map[string]any{
				"role": "assistant",
				"content": []any{
					map[string]any{"type": "tool_use", "id": "toolu_pdf", "name": "Read", "input": map[string]any{"path": "a.pdf"}},
				},
			},
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{
						"type":        "tool_result",
						"tool_use_id": "toolu_pdf",
						"is_error":    true,
						"content": []any{
							map[string]any{"type": "text", "text": "Partial read"},
							map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
							map[string]any{"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"}},
						},
					},
				},
			},
		},
	}

	chatReq, err := AnthropicToChatRequest(req)
	if err != nil {
		t.Fatalf("AnthropicToChatRequest failed: %v", err)
	}
	prompt, images, err := MessagesToPrompt(chatReq)
	if err != nil {
		t.Fatalf("MessagesToPrompt failed: %v", err)
	}

	// 5 images + 3 PDFs in user turn + 1 image + 1 PDF in tool_result = 10 binary attachments
	if len(images) != 10 {
		t.Fatalf("expected 10 attachments (zero silent drops), got %d: %+v", len(images), images)
	}
	wantMimes := []string{
		"image/png", "image/jpeg", "image/webp", "image/gif", "image/jpeg",
		"application/pdf", "application/pdf", "application/pdf",
		"image/png", "application/pdf",
	}
	for i, want := range wantMimes {
		if images[i].MIME != want {
			t.Errorf("attachment[%d] mime = %q, want %q", i, images[i].MIME, want)
		}
	}
	if images[4].URL != "https://example.com/photo.jpg" || images[6].URL != "https://example.com/spec.pdf" {
		t.Errorf("URL passthrough mismatch: img4=%+v img6=%+v", images[4], images[6])
	}
	for _, want := range []string{
		"[Document: notes.txt]\nPlain text body",
		"[Tool result for Read toolu_pdf]: [Error] Partial read",
		"[Document attached]",
		"[Image attached]",
	} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt missing %q\nprompt:\n%s", want, prompt)
		}
	}
}

func TestParseToolCallsWithEmbeddedBackticksAndMultiObject(t *testing.T) {
	raw := "I will update the README.\n\n```tool_call\n" +
		`{"name": "Write", "arguments": {"file_path": "README.md", "content": "# Title\n\n` + "```bash\\ngo test ./...\\n```" + `\nDone"}}` +
		"\n```\n\nWait, let me also check."

	clean, calls := ParseToolCalls(raw)
	if len(calls) != 1 {
		t.Fatalf("expected 1 tool call despite embedded ``` inside JSON string, got %d (clean=%q)", len(calls), clean)
	}
	if calls[0].Function.Name != "Write" {
		t.Fatalf("expected Write, got %q", calls[0].Function.Name)
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("invalid arguments JSON: %v (%s)", err, calls[0].Function.Arguments)
	}
	if !strings.Contains(args["content"].(string), "go test ./...") {
		t.Fatalf("content truncated: %v", args["content"])
	}
	if clean != "I will update the README." {
		t.Fatalf("unexpected clean prose: %q", clean)
	}

	// Multiple JSON objects in one tool_call fence
	multi := "```tool_call\n{\"name\":\"Read\",\"arguments\":{\"path\":\"a.go\"}}\n{\"name\":\"Read\",\"arguments\":{\"path\":\"b.go\"}}\n```"
	_, multiCalls := ParseToolCalls(multi)
	if len(multiCalls) != 2 {
		t.Fatalf("expected 2 tool calls from multi-object fence, got %d", len(multiCalls))
	}
}

func TestCleanGeminiWebTagsAndStreamFilter(t *testing.T) {
	input := `Here is the answer.
<Image alt="a > b"
  src="image_agent_tag_123" />
<FollowUp>
  <Prompt>Tell me more</Prompt>
</FollowUp>
<ElicitationsGroup attr="1 > 0">
  <Elicitation>Pick one</Elicitation>
</ElicitationsGroup>
` + "```tsx\n<Image src=\"/logo.png\" />\n<FollowUp />\n```" + `
<Questionnaire>
  <FormStep title="Choose" selectionType="single">
    <ListOptions>
      <ListOption label="Opt A" value="a"/>
      <ListOption label="Opt B" value="b"/>
    </ListOptions>
  </FormStep>
</Questionnaire>`

	cleaned, ask := CleanGeminiWebTags(input, true)
	if ask == nil || ask.Function.Name != "AskUserQuestion" {
		t.Fatalf("expected AskUserQuestion tool call, got %+v", ask)
	}
	for _, forbidden := range []string{"image_agent_tag_123", "<FollowUp>", "<ElicitationsGroup", "<Questionnaire>"} {
		if strings.Contains(cleaned, forbidden) {
			t.Fatalf("leaked Gemini web tag %q in:\n%s", forbidden, cleaned)
		}
	}
	if !strings.Contains(cleaned, `<Image src="/logo.png" />`) || !strings.Contains(cleaned, `<FollowUp />`) {
		t.Fatalf("code fence tags were wrongly stripped:\n%s", cleaned)
	}

	// Streaming partial tag test
	filter := NewWebTagStreamFilter(false)
	chunks := []string{
		"2 < 3 and x < q. ",
		"Answer ready.\n<Follow",
		"Up><Prompt>Next",
		"</Prompt></FollowUp>\n<Image alt=\"x > y\" ",
		"src=\"image_agent_tag_99\"/>Done!<FollowUp><Prompt>truncated",
	}
	var streamed strings.Builder
	for _, c := range chunks {
		streamed.WriteString(filter.Feed(c))
	}
	tail, _ := filter.Flush()
	streamed.WriteString(tail)

	got := streamed.String()
	want := "2 < 3 and x < q. Answer ready.\n\nDone!"
	if got != want {
		t.Fatalf("stream filter mismatch:\ngot:  %q\nwant: %q", got, want)
	}
}

func TestAnthropicResponseAndSSEHelpers(t *testing.T) {
	calls := []models.OpenAIToolCall{{
		ID:   "toolu_abc",
		Type: "function",
		Function: models.OpenAIToolCallFunction{
			Name:      "Bash",
			Arguments: `{"command":"ls"}`,
		},
	}}

	msg := BuildAnthropicMessageResponse("msg_1", "claude-sonnet-4-6", "Checking.", calls, "", nil, 15, 22, 0)
	if msg["type"] != "message" || msg["role"] != "assistant" || msg["stop_reason"] != "tool_use" {
		t.Fatalf("unexpected non-stream message shape: %+v", msg)
	}

	sse, err := BuildAnthropicSSEStream("msg_1", "claude-sonnet-4-6", "Thinking...", "Checking.", calls, "tool_use", 15, 22)
	if err != nil {
		t.Fatalf("BuildAnthropicSSEStream error: %v", err)
	}
	wantEvents := []string{
		"event: message_start",
		`"type":"thinking_delta"`,
		`"index":0,"type":"content_block_stop"`,
		`"type":"text_delta"`,
		`"index":1,"type":"content_block_stop"`,
		`"type":"input_json_delta"`,
		`"index":2,"type":"content_block_stop"`,
		"event: message_delta",
		"event: message_stop",
	}
	lastPos := -1
	for _, ev := range wantEvents {
		pos := strings.Index(sse, ev)
		if pos == -1 {
			t.Fatalf("SSE missing %q:\n%s", ev, sse)
		}
		if pos <= lastPos {
			t.Fatalf("SSE event %q out of order:\n%s", ev, sse)
		}
		lastPos = pos
	}
}

func TestDecodeDataURLAndToolReply(t *testing.T) {
	// Data URL with extra charset parameter
	data, mime, err := DecodeDataURL("data:application/pdf;charset=utf-8;base64,JVBERi0xLjQK")
	if err != nil || mime != "application/pdf" || string(data) != "%PDF-1.4\n" {
		t.Fatalf("DecodeDataURL failed: data=%q mime=%q err=%v", data, mime, err)
	}

	// ToolReply with map-based "any" choice
	note := ToolCorrectiveNote(CannedNone, false, map[string]any{"type": "any", "disable_parallel_tool_use": true}, nil)
	if !strings.Contains(note, "required a tool call") {
		t.Fatalf("expected corrective note for map any choice, got %q", note)
	}
}

func makeBenchmark119Tools() []models.OpenAITool {
	tools := make([]models.OpenAITool, 0, 119)
	core := []struct {
		name string
		desc string
		req  []string
		prop map[string]any
	}{
		{
			name: "Bash",
			desc: "Execute shell commands in the local workspace.\n\nExamples:\n- ls -la\n- go test ./...\nNever use this for reading files when Read is available.",
			req:  []string{"command"},
			prop: map[string]any{
				"command":     map[string]any{"type": "string", "description": "The bash command to run"},
				"timeout":     map[string]any{"type": "integer", "description": "Optional timeout in ms"},
				"description": map[string]any{"type": "string", "description": "Short description"},
			},
		},
		{
			name: "Read",
			desc: "Read a file from the local filesystem with line numbers.\n\nSupports text, images, and PDFs.",
			req:  []string{"file_path"},
			prop: map[string]any{
				"file_path": map[string]any{"type": "string", "description": "Absolute path to file"},
				"offset":    map[string]any{"type": "integer", "description": "Line offset"},
				"limit":     map[string]any{"type": "integer", "description": "Max lines"},
			},
		},
		{
			name: "Edit",
			desc: "Perform exact string replacements in a file on disk.\n\nAlways read the file first.",
			req:  []string{"file_path", "old_string", "new_string"},
			prop: map[string]any{
				"file_path":   map[string]any{"type": "string", "description": "Target file path"},
				"old_string":  map[string]any{"type": "string", "description": "Exact target text"},
				"new_string":  map[string]any{"type": "string", "description": "Replacement text"},
				"replace_all": map[string]any{"type": "boolean", "description": "Replace all occurrences"},
			},
		},
	}
	for _, c := range core {
		tools = append(tools, models.OpenAITool{
			Type: "function",
			Function: models.OpenAIFunction{
				Name:        c.name,
				Description: c.desc,
				Parameters: map[string]any{
					"type":       "object",
					"properties": c.prop,
					"required":   c.req,
				},
			},
		})
	}
	for i := len(tools); i < 119; i++ {
		tools = append(tools, models.OpenAITool{
			Type: "function",
			Function: models.OpenAIFunction{
				Name: fmt.Sprintf("mcp__svc__action_%03d", i),
				Description: fmt.Sprintf(
					"Perform remote service action %03d on the target resource with detailed audit metadata.\n\n"+
						"Example:\n```json\n{\"target_id\": \"abc-123\", \"mode\": \"fast\"}\n```\n"+
						"This boilerplate paragraph explains nested schema options and retry semantics in great detail.",
					i,
				),
				Parameters: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"properties": map[string]any{
						"target_id": map[string]any{"type": "string", "description": "Unique identifier of the target resource"},
						"mode":      map[string]any{"type": "string", "enum": []any{"fast", "full"}},
						"dry_run":   map[string]any{"type": "boolean", "description": "Validate without mutating state"},
					},
					"required": []any{"target_id"},
				},
			},
		})
	}
	return tools
}

func TestUltraCompact119ToolsAndParseToolCalls(t *testing.T) {
	tools := makeBenchmark119Tools()
	if len(tools) != 119 {
		t.Fatalf("expected 119 tools, got %d", len(tools))
	}

	rawBytes, _ := json.Marshal(tools)
	if len(rawBytes) < 29000 {
		t.Fatalf("expected raw 119-tool schema >= 29KB, got %d bytes", len(rawBytes))
	}

	funcs := make([]models.OpenAIFunction, len(tools))
	for i, tl := range tools {
		funcs[i] = tl.Function
	}
	index := FormatCompactToolIndex(funcs)
	t.Logf("119 tools raw=%d bytes -> compact index=%d bytes", len(rawBytes), len(index))

	if len(index) < 4000 || len(index) > 8192 {
		t.Fatalf("expected 119-tool compact index in ~5-8 KB range (4000..8192 bytes), got %d bytes", len(index))
	}

	for _, want := range []string{
		"Bash(command:string*) - ",
		"Read(file_path:string*) - ",
		"Edit(file_path:string*, new_string:string*, old_string:string*) - ",
		"mcp__svc__action_118(target_id:string*) - ",
	} {
		if !strings.Contains(index, want) {
			t.Errorf("compact index missing signature %q", want)
		}
	}

	// Also verify 30-tool index preserves both required (*) and optional params.
	smallIndex := FormatCompactToolIndex(funcs[:30])
	if !strings.Contains(smallIndex, "mcp__svc__action_029(target_id:string*, dry_run:boolean, mode:fast|full) - ") {
		t.Errorf("expected 30-tool index to retain optional params, got:\n%s", smallIndex)
	}

	prompt, _, err := MessagesToPrompt(models.OpenAIChatRequest{
		Tools: tools,
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "Read main.go and inspect action 118."},
		},
	})
	if err != nil {
		t.Fatalf("MessagesToPrompt failed: %v", err)
	}
	if len(prompt) > 9500 {
		t.Fatalf("expected full 119-tool prompt < 9.5 KB, got %d bytes", len(prompt))
	}
	if !strings.Contains(prompt, "Available tools (* = required):") {
		t.Fatalf("expected compact tools header in prompt")
	}

	// Verify ParseToolCalls still works cleanly after compact index prompting.
	modelReply := "```tool_call\n{\"name\": \"Read\", \"arguments\": {\"file_path\": \"main.go\"}}\n```\n```tool_call\n{\"name\": \"mcp__svc__action_118\", \"arguments\": {\"target_id\": \"res_1\", \"mode\": \"fast\"}}\n```"
	clean, calls := ParseToolCalls(modelReply)
	if clean != "" || len(calls) != 2 {
		t.Fatalf("expected 2 parsed tool calls, got %d (clean=%q)", len(calls), clean)
	}
	if calls[0].Function.Name != "Read" || calls[1].Function.Name != "mcp__svc__action_118" {
		t.Fatalf("unexpected tool names: %+v", calls)
	}
}

func BenchmarkCompact119Tools(b *testing.B) {
	tools := makeBenchmark119Tools()
	funcs := make([]models.OpenAIFunction, len(tools))
	for i, tl := range tools {
		funcs[i] = tl.Function
	}
	req := models.OpenAIChatRequest{
		Tools: tools,
		Messages: []models.OpenAIMessage{
			{Role: "user", Content: "Read main.go"},
		},
	}

	var indexBytes int
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		idx := FormatCompactToolIndex(funcs)
		indexBytes = len(idx)
		if _, _, err := MessagesToPrompt(req); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(indexBytes), "index_bytes")
}

func TestSystemPromptCompaction(t *testing.T) {
	rawSystem := "You are Claude Code.\n\n\n\n   \n<system-reminder>\nNote: Never leak secrets.\n</system-reminder>\n\n\nAlways verify file paths before editing.\n\n```xml\n<system-reminder>\nExample inside code fence\n</system-reminder>\n\n\n\nkeep blanks in code\n```\n\n<system-reminder>  Note:   Never leak secrets.  </system-reminder>\n\n\n<system-reminder>   </system-reminder>\n\nKeep responses concise.\n\n\n"

	compacted := CompactSystemPrompt(rawSystem)

	for _, mustKeep := range []string{
		"You are Claude Code.",
		"<system-reminder>\nNote: Never leak secrets.\n</system-reminder>",
		"Always verify file paths before editing.",
		"Example inside code fence",
		"\n\n\n\nkeep blanks in code",
		"Keep responses concise.",
	} {
		if !strings.Contains(compacted, mustKeep) {
			t.Errorf("CompactSystemPrompt dropped %q\ncompacted:\n%s", mustKeep, compacted)
		}
	}

	if strings.Count(compacted, "Note: Never leak secrets.") != 1 {
		t.Fatalf("expected repeated <system-reminder> to be deduplicated to 1 copy:\n%s", compacted)
	}
	// Outside fenced code blocks, no triple newline should remain.
	beforeFence, _, _ := strings.Cut(compacted, "```xml")
	if strings.Contains(beforeFence, "\n\n\n") {
		t.Fatalf("expected redundant blank lines collapsed before fence:\n%s", beforeFence)
	}

	// Also verify deduplication across system -> user messages in MessagesToPrompt.
	prompt, _, err := MessagesToPrompt(models.OpenAIChatRequest{
		Messages: []models.OpenAIMessage{
			{Role: "system", Content: "Core rule.\n\n\n<system-reminder>Boilerplate A</system-reminder>\n\n\nSecond rule."},
			{Role: "user", Content: "<system-reminder>Boilerplate A</system-reminder>\n\n\nWhat is Go?"},
			{Role: "user", Content: "<system-reminder>Boilerplate A</system-reminder>\nExplain interfaces."},
		},
	})
	if err != nil {
		t.Fatalf("MessagesToPrompt error: %v", err)
	}
	if strings.Count(prompt, "Boilerplate A") != 1 {
		t.Fatalf("expected repeated <system-reminder> across turns deduplicated to 1, got:\n%s", prompt)
	}
	for _, want := range []string{"Core rule.", "Second rule.", "What is Go?", "Explain interfaces."} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("prompt missing %q:\n%s", want, prompt)
		}
	}
}
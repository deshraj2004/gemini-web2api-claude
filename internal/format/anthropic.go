package format

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
	"github.com/ikhsan3adi/gemini-web2api/internal/multimodal"
)

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func toInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	case float32:
		return int(n), true
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return int(i), true
		}
		if f, err := n.Float64(); err == nil {
			return int(f), true
		}
		return 0, false
	case string:
		if i, err := strconv.Atoi(strings.TrimSpace(n)); err == nil {
			return i, true
		}
		return 0, false
	default:
		return 0, false
	}
}

// AnthropicSamplingParams holds optional Anthropic request parameters not yet
// represented directly on models.OpenAIChatRequest.
type AnthropicSamplingParams struct {
	Temperature *float64
	TopP        *float64
	TopK        *int
	UserID      string
}

// ExtractAnthropicSamplingParams extracts temperature, top_p, top_k, and metadata.user_id.
func ExtractAnthropicSamplingParams(req map[string]any) AnthropicSamplingParams {
	var out AnthropicSamplingParams
	if t, ok := toFloat(req["temperature"]); ok {
		out.Temperature = &t
	}
	if p, ok := toFloat(req["top_p"]); ok {
		out.TopP = &p
	}
	if k, ok := toInt(req["top_k"]); ok {
		out.TopK = &k
	}
	if meta, ok := req["metadata"].(map[string]any); ok {
		if uid, _ := meta["user_id"].(string); strings.TrimSpace(uid) != "" {
			out.UserID = strings.TrimSpace(uid)
		}
	}
	return out
}

// AnthropicToChatRequest converts an Anthropic Messages API request payload
// into an OpenAIChatRequest so prompt construction, image extraction, and
// tool definitions share the same pipeline.
func AnthropicToChatRequest(req map[string]any) (models.OpenAIChatRequest, error) {
	var out models.OpenAIChatRequest
	out.Model, _ = req["model"].(string)
	out.Stream, _ = req["stream"].(bool)
	if mt, ok := toInt(req["max_tokens"]); ok && mt > 0 {
		out.MaxTokens = mt
	}
	if t, ok := toFloat(req["temperature"]); ok {
		out.Temperature = &t
	}
	if p, ok := toFloat(req["top_p"]); ok {
		out.TopP = &p
	}
	if k, ok := toInt(req["top_k"]); ok {
		out.TopK = &k
	}
	if meta, ok := req["metadata"].(map[string]any); ok && len(meta) > 0 {
		out.Metadata = meta
	}
	switch rawStop := req["stop_sequences"].(type) {
	case []any:
		for _, item := range rawStop {
			if s, ok := item.(string); ok && s != "" {
				out.StopSequences = append(out.StopSequences, s)
			}
		}
	case []string:
		for _, s := range rawStop {
			if s != "" {
				out.StopSequences = append(out.StopSequences, s)
			}
		}
	}

	if sysText := extractAnthropicSystem(req["system"]); sysText != "" {
		out.Messages = append(out.Messages, models.OpenAIMessage{
			Role:    "system",
			Content: sysText,
		})
	}

	rawMsgs, _ := req["messages"].([]any)
	toolNamesByID := make(map[string]string)
	for _, raw := range rawMsgs {
		m, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role == "" {
			role = "user"
		}
		converted := convertAnthropicMessage(role, m["content"], toolNamesByID)
		out.Messages = append(out.Messages, converted...)
	}

	if rawTools, ok := req["tools"].([]any); ok {
		for _, t := range rawTools {
			tm, ok := t.(map[string]any)
			if !ok {
				continue
			}
			name, _ := tm["name"].(string)
			if name == "" {
				continue
			}
			desc, _ := tm["description"].(string)
			params := tm["input_schema"]
			if params == nil {
				params = tm["parameters"]
			}
			out.Tools = append(out.Tools, models.OpenAITool{
				Type: "function",
				Function: models.OpenAIFunction{
					Name:        name,
					Description: desc,
					Parameters:  params,
				},
			})
		}
	}

	out.ToolChoice = convertAnthropicToolChoice(req["tool_choice"])
	if tcMap, ok := req["tool_choice"].(map[string]any); ok {
		if dp, _ := tcMap["disable_parallel_tool_use"].(bool); dp {
			out.DisableParallelToolUse = true
		}
	}
	return out, nil
}

func stripBillingHeader(s string) string {
	if !strings.Contains(s, "x-anthropic-billing-header:") {
		return s
	}
	lines := strings.Split(s, "\n")
	kept := make([]string, 0, len(lines))
	for _, line := range lines {
		if strings.HasPrefix(strings.TrimSpace(line), "x-anthropic-billing-header:") {
			continue
		}
		kept = append(kept, line)
	}
	return strings.TrimSpace(strings.Join(kept, "\n"))
}

func extractAnthropicSystem(raw any) string {
	switch v := raw.(type) {
	case string:
		return stripBillingHeader(v)
	case []string:
		var out string
		for _, s := range v {
			chunk := stripBillingHeader(s)
			if chunk != "" {
				if out != "" {
					out += "\n"
				}
				out += chunk
			}
		}
		return out
	case []any:
		var out string
		for _, item := range v {
			var chunk string
			switch blk := item.(type) {
			case string:
				chunk = blk
			case map[string]any:
				if t, _ := blk["type"].(string); t == "" || t == "text" {
					chunk, _ = blk["text"].(string)
				}
			}
			chunk = stripBillingHeader(chunk)
			if chunk != "" {
				if out != "" {
					out += "\n"
				}
				out += chunk
			}
		}
		return out
	default:
		return ""
	}
}

// ExtractAnthropicThinkOverride maps Anthropic output_config.effort or thinking
// parameters to Gemini's ThinkMode (4=low/fast, 2=medium, 0=high/deep).
func ExtractAnthropicThinkOverride(req map[string]any) (int, string, bool) {
	if oc, ok := req["output_config"].(map[string]any); ok {
		if effort, ok := oc["effort"].(string); ok {
			switch strings.ToLower(strings.TrimSpace(effort)) {
			case "low", "none", "off", "minimal":
				return 4, "low", true
			case "medium":
				return 2, "medium", true
			case "high", "xhigh", "max":
				return 0, strings.ToLower(strings.TrimSpace(effort)), true
			}
		}
	}
	if th, ok := req["thinking"].(map[string]any); ok {
		tType, _ := th["type"].(string)
		switch strings.ToLower(strings.TrimSpace(tType)) {
		case "disabled":
			return 4, "low", true
		case "adaptive":
			return 2, "medium", true
		case "enabled":
			budget, _ := toFloat(th["budget_tokens"])
			if budget >= 10000 {
				return 0, "high", true
			}
			return 2, "medium", true
		}
	}
	return 0, "", false
}

func convertAnthropicMessage(role string, content any, toolNamesByID map[string]string) []models.OpenAIMessage {
	if s, ok := content.(string); ok {
		return []models.OpenAIMessage{{Role: role, Content: s}}
	}

	blocks, ok := content.([]any)
	if !ok {
		return nil
	}

	var (
		contentParts []any
		toolCalls    []models.OpenAIToolCall
		toolResults  []models.OpenAIMessage
	)

	for _, item := range blocks {
		blk, ok := item.(map[string]any)
		if !ok {
			if s, ok := item.(string); ok && s != "" {
				contentParts = append(contentParts, map[string]any{"type": "text", "text": s})
			}
			continue
		}

		bType, _ := blk["type"].(string)
		switch bType {
		case "text", "input_text", "output_text":
			if t, _ := blk["text"].(string); t != "" {
				contentParts = append(contentParts, map[string]any{"type": "text", "text": t})
			}
		case "image":
			if imgPart := normalizeAnthropicImage(blk); imgPart != nil {
				contentParts = append(contentParts, imgPart)
			}
		case "image_url", "input_image":
			contentParts = append(contentParts, blk)
		case "document":
			for _, docPart := range normalizeAnthropicDocumentParts(blk) {
				contentParts = append(contentParts, docPart)
			}
		case "search_result":
			if srText := normalizeAnthropicSearchResult(blk); srText != "" {
				contentParts = append(contentParts, map[string]any{"type": "text", "text": srText})
			}
		case "thinking", "redacted_thinking":
			// Safely ignore prior Anthropic thinking blocks; Google backends do not accept them.
		case "tool_use":
			id, _ := blk["id"].(string)
			name, _ := blk["name"].(string)
			if id != "" && name != "" {
				toolNamesByID[id] = name
			}
			argsStr := marshalToolInput(blk["input"])
			toolCalls = append(toolCalls, models.OpenAIToolCall{
				ID:   id,
				Type: "function",
				Function: models.OpenAIToolCallFunction{
					Name:      name,
					Arguments: argsStr,
				},
			})
		case "tool_result":
			toolID, _ := blk["tool_use_id"].(string)
			toolName := toolNamesByID[toolID]
			if toolName == "" {
				toolName = toolID
			}
			isErr, _ := blk["is_error"].(bool)
			resContent := normalizeAnthropicToolResult(blk["content"], isErr)
			toolResults = append(toolResults, models.OpenAIMessage{
				Role:       "tool",
				Name:       toolName,
				ToolCallID: toolID,
				Content:    resContent,
			})
		}
	}

	var out []models.OpenAIMessage
	out = append(out, toolResults...)
	if len(contentParts) > 0 || len(toolCalls) > 0 {
		var msgContent any = ""
		if len(contentParts) > 0 {
			msgContent = contentParts
		}
		out = append(out, models.OpenAIMessage{
			Role:      role,
			Content:   msgContent,
			ToolCalls: toolCalls,
		})
	}
	return out
}

func marshalToolInput(input any) string {
	if input == nil {
		return "{}"
	}
	if s, ok := input.(string); ok {
		trimmed := strings.TrimSpace(s)
		if trimmed == "" {
			return "{}"
		}
		if json.Valid([]byte(trimmed)) {
			return trimmed
		}
	}
	if b, err := json.Marshal(input); err == nil {
		return string(b)
	}
	return "{}"
}

func normalizeAnthropicImage(blk map[string]any) map[string]any {
	src, ok := blk["source"].(map[string]any)
	if !ok {
		return blk
	}
	srcType, _ := src["type"].(string)
	mediaType, _ := src["media_type"].(string)
	switch srcType {
	case "base64":
		data, _ := src["data"].(string)
		if strings.TrimSpace(data) == "" {
			return nil
		}
		return map[string]any{
			"type":       "image",
			"media_type": mediaType,
			"data":       data,
		}
	case "url":
		u, _ := src["url"].(string)
		if strings.TrimSpace(u) == "" {
			return nil
		}
		return map[string]any{
			"type":       "image",
			"media_type": mediaType,
			"url":        u,
		}
	default:
		return blk
	}
}

func formatDocumentHeader(blk map[string]any, body string) string {
	title, _ := blk["title"].(string)
	ctx, _ := blk["context"].(string)
	var header string
	if title != "" && ctx != "" {
		header = fmt.Sprintf("[Document: %s (%s)]\n", title, ctx)
	} else if title != "" {
		header = fmt.Sprintf("[Document: %s]\n", title)
	} else if ctx != "" {
		header = fmt.Sprintf("[Context: %s]\n", ctx)
	}
	return header + body
}

func normalizeAnthropicDocument(blk map[string]any) map[string]any {
	parts := normalizeAnthropicDocumentParts(blk)
	if len(parts) == 0 {
		return nil
	}
	return parts[0]
}

func normalizeAnthropicDocumentParts(blk map[string]any) []map[string]any {
	src, ok := blk["source"].(map[string]any)
	if !ok {
		return nil
	}
	srcType, _ := src["type"].(string)
	mediaType, _ := src["media_type"].(string)
	switch srcType {
	case "base64":
		data, _ := src["data"].(string)
		if strings.TrimSpace(data) == "" {
			return nil
		}
		if mediaType == "" {
			mediaType = "application/pdf"
		}
		if strings.HasPrefix(strings.ToLower(mediaType), "text/") {
			if decoded, err := multimodal.DecodeBase64Raw(data); err == nil && utf8.Valid(decoded) {
				txt := string(decoded)
				if strings.TrimSpace(txt) == "" {
					return nil
				}
				return []map[string]any{{
					"type": "text",
					"text": formatDocumentHeader(blk, txt),
				}}
			}
		}
		return []map[string]any{{
			"type":       "document",
			"media_type": mediaType,
			"data":       data,
		}}
	case "url":
		u, _ := src["url"].(string)
		if strings.TrimSpace(u) == "" {
			return nil
		}
		if mediaType == "" {
			mediaType = "application/pdf"
		}
		return []map[string]any{{
			"type":       "document",
			"media_type": mediaType,
			"url":        u,
		}}
	case "text":
		data, _ := src["data"].(string)
		if strings.TrimSpace(data) == "" {
			return nil
		}
		return []map[string]any{{
			"type": "text",
			"text": formatDocumentHeader(blk, data),
		}}
	case "content":
		// Anthropic custom content-block document (may contain text and image blocks)
		var out []map[string]any
		if arr, ok := src["content"].([]any); ok {
			var textPieces []string
			flushText := func() {
				if len(textPieces) > 0 {
					out = append(out, map[string]any{
						"type": "text",
						"text": formatDocumentHeader(blk, strings.Join(textPieces, "\n")),
					})
					textPieces = nil
				}
			}
			for _, item := range arr {
				m, ok := item.(map[string]any)
				if !ok {
					continue
				}
				t, _ := m["type"].(string)
				switch t {
				case "image":
					flushText()
					if img := normalizeAnthropicImage(m); img != nil {
						out = append(out, img)
					}
				default:
					if txt, _ := m["text"].(string); strings.TrimSpace(txt) != "" {
						textPieces = append(textPieces, txt)
					}
				}
			}
			flushText()
		}
		return out
	default:
		return nil
	}
}

func normalizeAnthropicSearchResult(blk map[string]any) string {
	title, _ := blk["title"].(string)
	source, _ := blk["source"].(string)
	var pieces []string
	if arr, ok := blk["content"].([]any); ok {
		for _, item := range arr {
			if m, ok := item.(map[string]any); ok {
				if txt, _ := m["text"].(string); strings.TrimSpace(txt) != "" {
					pieces = append(pieces, txt)
				}
			}
		}
	}
	body := strings.Join(pieces, "\n")
	if body == "" {
		return ""
	}
	var header string
	if title != "" && source != "" {
		header = fmt.Sprintf("[Source: %s (%s)]\n", title, source)
	} else if title != "" {
		header = fmt.Sprintf("[Source: %s]\n", title)
	} else if source != "" {
		header = fmt.Sprintf("[Source: %s]\n", source)
	}
	return header + body
}

func normalizeAnthropicToolResult(raw any, isErr bool) any {
	switch v := raw.(type) {
	case string:
		if isErr {
			if v == "" {
				return "[Error]"
			}
			return "[Error] " + v
		}
		return v
	case []any:
		parts := make([]any, 0, len(v)+1)
		if isErr {
			parts = append(parts, map[string]any{"type": "text", "text": "[Error]"})
		}
		for _, item := range v {
			m, ok := item.(map[string]any)
			if !ok {
				if s, ok := item.(string); ok && s != "" {
					parts = append(parts, map[string]any{"type": "text", "text": s})
				}
				continue
			}
			t, _ := m["type"].(string)
			switch t {
			case "image":
				if img := normalizeAnthropicImage(m); img != nil {
					parts = append(parts, img)
				}
			case "document":
				for _, docPart := range normalizeAnthropicDocumentParts(m) {
					parts = append(parts, docPart)
				}
			case "search_result":
				if sr := normalizeAnthropicSearchResult(m); sr != "" {
					parts = append(parts, map[string]any{"type": "text", "text": sr})
				}
			default:
				parts = append(parts, m)
			}
		}
		return parts
	case map[string]any:
		return normalizeAnthropicToolResult([]any{v}, isErr)
	default:
		if v == nil {
			if isErr {
				return "[Error]"
			}
			return ""
		}
		s := fmt.Sprintf("%v", v)
		if isErr {
			return "[Error] " + s
		}
		return s
	}
}

func convertAnthropicToolChoice(raw any) any {
	if raw == nil {
		return "auto"
	}
	if s, ok := raw.(string); ok {
		return s
	}
	m, ok := raw.(map[string]any)
	if !ok {
		return "auto"
	}
	t, _ := m["type"].(string)
	switch t {
	case "any":
		return "required"
	case "none":
		return "none"
	case "tool":
		if name, _ := m["name"].(string); name != "" {
			return map[string]any{
				"type": "function",
				"function": map[string]any{
					"name": name,
				},
			}
		}
		return "auto"
	default:
		return "auto"
	}
}

// BuildAnthropicContentBlocks converts assistant text and OpenAI-style tool calls
// into Anthropic Messages API content blocks (`text`, `tool_use`) and returns raw JSON args.
func BuildAnthropicContentBlocks(text string, toolCalls []models.OpenAIToolCall) ([]map[string]any, []string) {
	var blocks []map[string]any
	var rawArgs []string

	if text != "" {
		blocks = append(blocks, map[string]any{
			"type": "text",
			"text": text,
		})
	}

	for _, tc := range toolCalls {
		argsStr := tc.Function.Arguments
		if strings.TrimSpace(argsStr) == "" {
			argsStr = "{}"
		}
		inputObj := map[string]any{}
		if err := json.Unmarshal([]byte(argsStr), &inputObj); err != nil {
			inputObj = map[string]any{}
		}
		toolID := tc.ID
		if !strings.HasPrefix(toolID, "toolu_") {
			toolID = "toolu_" + RandHex(12)
		}
		blocks = append(blocks, map[string]any{
			"type":  "tool_use",
			"id":    toolID,
			"name":  tc.Function.Name,
			"input": inputObj,
		})
		rawArgs = append(rawArgs, argsStr)
	}

	if len(blocks) == 0 {
		blocks = append(blocks, map[string]any{
			"type": "text",
			"text": "",
		})
	}
	return blocks, rawArgs
}

// BuildAnthropicMessageResponse builds a spec-compliant non-streaming Anthropic Messages API response.
func BuildAnthropicMessageResponse(
	msgID, modelName, text string,
	toolCalls []models.OpenAIToolCall,
	stopReason string,
	stopSequence *string,
	inputTokens, outputTokens, cacheReadTokens int,
) map[string]any {
	blocks, _ := BuildAnthropicContentBlocks(text, toolCalls)
	if stopReason == "" {
		if len(toolCalls) > 0 {
			stopReason = "tool_use"
		} else {
			stopReason = "end_turn"
		}
	}
	usage := map[string]any{
		"input_tokens":  inputTokens,
		"output_tokens": outputTokens,
	}
	if cacheReadTokens > 0 {
		usage["cache_read_input_tokens"] = cacheReadTokens
	}
	var stopSeqVal any
	if stopSequence != nil {
		stopSeqVal = *stopSequence
	}
	return map[string]any{
		"id":            msgID,
		"type":          "message",
		"role":          "assistant",
		"model":         modelName,
		"content":       blocks,
		"stop_reason":   stopReason,
		"stop_sequence": stopSeqVal,
		"usage":         usage,
	}
}

// FormatAnthropicSSEEvent serializes a single Anthropic SSE event frame (`event: <name>\ndata: <json>\n\n`).
func FormatAnthropicSSEEvent(event string, payload map[string]any) (string, error) {
	b, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("event: %s\ndata: %s\n\n", event, string(b)), nil
}

// BuildAnthropicSSEStream renders a complete Anthropic SSE event sequence for text,
// optional thinking, and tool_use blocks:
// message_start -> [ping] -> content_block_start -> content_block_delta -> content_block_stop -> message_delta -> message_stop.
func BuildAnthropicSSEStream(
	msgID, modelName, thinking, text string,
	toolCalls []models.OpenAIToolCall,
	stopReason string,
	inputTokens, outputTokens int,
) (string, error) {
	var sb strings.Builder
	emit := func(event string, payload map[string]any) error {
		frame, err := FormatAnthropicSSEEvent(event, payload)
		if err != nil {
			return err
		}
		sb.WriteString(frame)
		return nil
	}

	if err := emit("message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         modelName,
			"content":       []any{},
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage": map[string]any{
				"input_tokens":  inputTokens,
				"output_tokens": 0,
			},
		},
	}); err != nil {
		return "", err
	}

	idx := 0
	if thinking != "" {
		if err := emit("content_block_start", map[string]any{
			"type":  "content_block_start",
			"index": idx,
			"content_block": map[string]any{
				"type":     "thinking",
				"thinking": "",
			},
		}); err != nil {
			return "", err
		}
		if err := emit("content_block_delta", map[string]any{
			"type":  "content_block_delta",
			"index": idx,
			"delta": map[string]any{
				"type":     "thinking_delta",
				"thinking": thinking,
			},
		}); err != nil {
			return "", err
		}
		if err := emit("content_block_stop", map[string]any{
			"type":  "content_block_stop",
			"index": idx,
		}); err != nil {
			return "", err
		}
		idx++
	}

	blocks, rawArgs := BuildAnthropicContentBlocks(text, toolCalls)
	argIdx := 0
	for _, blk := range blocks {
		bType, _ := blk["type"].(string)
		switch bType {
		case "text":
			if err := emit("content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": idx,
				"content_block": map[string]any{
					"type": "text",
					"text": "",
				},
			}); err != nil {
				return "", err
			}
			if txt, _ := blk["text"].(string); txt != "" {
				if err := emit("content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": idx,
					"delta": map[string]any{
						"type": "text_delta",
						"text": txt,
					},
				}); err != nil {
					return "", err
				}
			}
			if err := emit("content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": idx,
			}); err != nil {
				return "", err
			}
		case "tool_use":
			if err := emit("content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": idx,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    blk["id"],
					"name":  blk["name"],
					"input": map[string]any{},
				},
			}); err != nil {
				return "", err
			}
			partial := "{}"
			if argIdx < len(rawArgs) {
				partial = rawArgs[argIdx]
				argIdx++
			}
			if err := emit("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": idx,
				"delta": map[string]any{
					"type":         "input_json_delta",
					"partial_json": partial,
				},
			}); err != nil {
				return "", err
			}
			if err := emit("content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": idx,
			}); err != nil {
				return "", err
			}
		}
		idx++
	}

	if stopReason == "" {
		if len(toolCalls) > 0 {
			stopReason = "tool_use"
		} else {
			stopReason = "end_turn"
		}
	}
	if err := emit("message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason":   stopReason,
			"stop_sequence": nil,
		},
		"usage": map[string]any{
			"output_tokens": outputTokens,
		},
	}); err != nil {
		return "", err
	}
	if err := emit("message_stop", map[string]any{
		"type": "message_stop",
	}); err != nil {
		return "", err
	}
	return sb.String(), nil
}
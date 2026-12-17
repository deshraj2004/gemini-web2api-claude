package format

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

// AnthropicToChatRequest converts an Anthropic Messages API request payload
// into an OpenAIChatRequest so prompt construction, image extraction, and
// tool definitions share the same pipeline.
func AnthropicToChatRequest(req map[string]any) (models.OpenAIChatRequest, error) {
	var out models.OpenAIChatRequest
	out.Model, _ = req["model"].(string)
	out.Stream, _ = req["stream"].(bool)
	if mt, ok := req["max_tokens"].(float64); ok && mt > 0 {
		out.MaxTokens = int(mt)
	}
	if rawStop, ok := req["stop_sequences"].([]any); ok {
		for _, item := range rawStop {
			if s, ok := item.(string); ok && s != "" {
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
			case "high", "max":
				return 0, strings.ToLower(strings.TrimSpace(effort)), true
			}
		}
	}
	if th, ok := req["thinking"].(map[string]any); ok {
		tType := strings.ToLower(strings.TrimSpace(fmt.Sprintf("%v", th["type"])))
		switch tType {
		case "disabled":
			return 4, "low", true
		case "adaptive":
			return 2, "medium", true
		case "enabled":
			budget := 0.0
			if b, ok := th["budget_tokens"].(float64); ok {
				budget = b
			}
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
		case "text":
			if t, _ := blk["text"].(string); t != "" {
				contentParts = append(contentParts, map[string]any{"type": "text", "text": t})
			}
		case "image":
			contentParts = append(contentParts, normalizeAnthropicImage(blk))
		case "document":
			if docPart := normalizeAnthropicDocument(blk); docPart != nil {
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
			argsStr := "{}"
			if input, exists := blk["input"]; exists && input != nil {
				if b, err := json.Marshal(input); err == nil {
					argsStr = string(b)
				}
			}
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
		return map[string]any{
			"type":       "image",
			"media_type": mediaType,
			"data":       data,
		}
	case "url":
		u, _ := src["url"].(string)
		return map[string]any{
			"type":       "image",
			"media_type": mediaType,
			"url":        u,
		}
	default:
		return blk
	}
}

func normalizeAnthropicDocument(blk map[string]any) map[string]any {
	src, ok := blk["source"].(map[string]any)
	if !ok {
		return nil
	}
	srcType, _ := src["type"].(string)
	mediaType, _ := src["media_type"].(string)
	switch srcType {
	case "base64":
		data, _ := src["data"].(string)
		if data == "" {
			return nil
		}
		if mediaType == "" {
			mediaType = "application/pdf"
		}
		return map[string]any{
			"type":       "document",
			"media_type": mediaType,
			"data":       data,
		}
	case "text":
		data, _ := src["data"].(string)
		if strings.TrimSpace(data) == "" {
			return nil
		}
		return map[string]any{
			"type": "text",
			"text": data,
		}
	case "content":
		// Anthropic custom content-block document
		if arr, ok := src["content"].([]any); ok {
			var pieces []string
			for _, item := range arr {
				if m, ok := item.(map[string]any); ok {
					if txt, _ := m["text"].(string); strings.TrimSpace(txt) != "" {
						pieces = append(pieces, txt)
					}
				}
			}
			if len(pieces) > 0 {
				return map[string]any{"type": "text", "text": strings.Join(pieces, "\n")}
			}
		}
		return nil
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
			return "[Error] " + v
		}
		return v
	case []any:
		parts := make([]any, 0, len(v)+1)
		if isErr {
			parts = append(parts, map[string]any{"type": "text", "text": "[Error]"})
		}
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				if t, _ := m["type"].(string); t == "image" {
					parts = append(parts, normalizeAnthropicImage(m))
					continue
				}
			}
			parts = append(parts, item)
		}
		return parts
	default:
		if v == nil {
			if isErr {
				return "[Error]"
			}
			return ""
		}
		return fmt.Sprintf("%v", v)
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

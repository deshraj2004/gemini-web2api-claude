package aistudio

import (
	"encoding/json"
	"strings"
	"sync"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

// SanitizeJSONSchema converts an Anthropic/JSON Schema object into a strict
// Gemini-compatible OpenAPI/Schema subset so Gemini Developer API never rejects
// tool declarations with HTTP 400.
func SanitizeJSONSchema(raw any) map[string]any {
	m, ok := raw.(map[string]any)
	if !ok || m == nil {
		return map[string]any{
			"type":       "OBJECT",
			"properties": map[string]any{},
		}
	}
	out := sanitizeSchemaNode(m)
	if _, hasType := out["type"]; !hasType {
		if _, hasAnyOf := out["anyOf"]; !hasAnyOf {
			out["type"] = "OBJECT"
		}
	}
	return out
}

func sanitizeSchemaNode(node map[string]any) map[string]any {
	if node == nil {
		return map[string]any{"type": "STRING"}
	}

	// Collapse 2-element anyOf/oneOf containing {"type":"null"} into nullable: true.
	var nullable bool
	working := node
	for _, unionKey := range []string{"anyOf", "oneOf"} {
		if arr, ok := working[unionKey].([]any); ok && len(arr) == 2 {
			if nonNull, isNull := collapseNullableUnion(arr); isNull && nonNull != nil {
				nullable = true
				working = nonNull
				break
			}
		}
	}

	out := make(map[string]any)
	if nullable {
		out["nullable"] = true
	}

	// Convert const -> enum: [val]
	if cVal, hasConst := working["const"]; hasConst && cVal != nil {
		out["enum"] = []any{cVal}
		if _, hasType := working["type"]; !hasType {
			out["type"] = inferGeminiType(cVal)
		}
	}

	// Handle type (string or []any like ["string", "null"]).
	if rawType, ok := working["type"]; ok {
		switch t := rawType.(type) {
		case string:
			if strings.EqualFold(t, "null") {
				out["nullable"] = true
			} else if gt := toGeminiType(t); gt != "" {
				out["type"] = gt
			}
		case []any:
			var nonNullTypes []string
			for _, item := range t {
				if s, ok := item.(string); ok {
					if strings.EqualFold(s, "null") {
						out["nullable"] = true
					} else if gt := toGeminiType(s); gt != "" {
						nonNullTypes = append(nonNullTypes, gt)
					}
				}
			}
			if len(nonNullTypes) == 1 {
				out["type"] = nonNullTypes[0]
			} else if len(nonNullTypes) > 1 {
				var anyOf []any
				for _, gt := range nonNullTypes {
					anyOf = append(anyOf, map[string]any{"type": gt})
				}
				out["anyOf"] = anyOf
			}
		}
	}

	if desc, ok := working["description"].(string); ok && strings.TrimSpace(desc) != "" {
		out["description"] = desc
	}

	if rawEnum, ok := working["enum"].([]any); ok && len(rawEnum) > 0 {
		out["enum"] = rawEnum
		if _, hasType := out["type"]; !hasType {
			out["type"] = "STRING"
		}
	}

	// Preserve anyOf (and translate oneOf -> anyOf).
	if _, alreadyHasAnyOf := out["anyOf"]; !alreadyHasAnyOf {
		for _, unionKey := range []string{"anyOf", "oneOf"} {
			if arr, ok := working[unionKey].([]any); ok && len(arr) > 0 {
				var sanitized []any
				for _, item := range arr {
					if sub, ok := item.(map[string]any); ok {
						if t, _ := sub["type"].(string); strings.EqualFold(t, "null") {
							out["nullable"] = true
							continue
						}
						sanitized = append(sanitized, sanitizeSchemaNode(sub))
					}
				}
				if len(sanitized) == 1 {
					if single, ok := sanitized[0].(map[string]any); ok {
						for k, v := range single {
							if _, exists := out[k]; !exists {
								out[k] = v
							}
						}
					}
				} else if len(sanitized) > 1 {
					out["anyOf"] = sanitized
				}
				break
			}
		}
	}

	// Recurse into object properties and filter required keys to existing properties.
	if rawProps, ok := working["properties"].(map[string]any); ok {
		cleanProps := make(map[string]any, len(rawProps))
		for k, v := range rawProps {
			if sub, ok := v.(map[string]any); ok {
				cleanProps[k] = sanitizeSchemaNode(sub)
			}
		}
		out["properties"] = cleanProps
		if _, hasType := out["type"]; !hasType {
			out["type"] = "OBJECT"
		}
		if rawReq, ok := working["required"].([]any); ok && len(rawReq) > 0 {
			var cleanReq []string
			for _, r := range rawReq {
				if name, ok := r.(string); ok {
					if _, exists := cleanProps[name]; exists {
						cleanReq = append(cleanReq, name)
					}
				}
			}
			if len(cleanReq) > 0 {
				out["required"] = cleanReq
			}
		}
	}

	// Recurse into array items.
	if rawItems, ok := working["items"].(map[string]any); ok {
		out["items"] = sanitizeSchemaNode(rawItems)
		if _, hasType := out["type"]; !hasType {
			out["type"] = "ARRAY"
		}
	}

	if _, hasType := out["type"]; !hasType {
		if _, hasAnyOf := out["anyOf"]; !hasAnyOf {
			out["type"] = "STRING"
		}
	}

	return out
}

func collapseNullableUnion(arr []any) (map[string]any, bool) {
	if len(arr) != 2 {
		return nil, false
	}
	m0, ok0 := arr[0].(map[string]any)
	m1, ok1 := arr[1].(map[string]any)
	if !ok0 || !ok1 {
		return nil, false
	}
	if t, _ := m0["type"].(string); strings.EqualFold(t, "null") {
		return m1, true
	}
	if t, _ := m1["type"].(string); strings.EqualFold(t, "null") {
		return m0, true
	}
	return nil, false
}

func toGeminiType(t string) string {
	switch strings.ToLower(strings.TrimSpace(t)) {
	case "string":
		return "STRING"
	case "number":
		return "NUMBER"
	case "integer":
		return "INTEGER"
	case "boolean":
		return "BOOLEAN"
	case "array":
		return "ARRAY"
	case "object":
		return "OBJECT"
	default:
		return ""
	}
}

func inferGeminiType(val any) string {
	switch val.(type) {
	case string:
		return "STRING"
	case bool:
		return "BOOLEAN"
	case float64, int, int64:
		return "NUMBER"
	case []any:
		return "ARRAY"
	case map[string]any:
		return "OBJECT"
	default:
		return "STRING"
	}
}

// BuildFunctionDeclarations translates OpenAI/Anthropic tool definitions into
// sanitized Gemini functionDeclarations.
func BuildFunctionDeclarations(tools []models.OpenAITool) []map[string]any {
	var decls []map[string]any
	for _, t := range tools {
		name := strings.TrimSpace(t.Function.Name)
		desc := strings.TrimSpace(t.Function.Description)
		params := t.Function.Parameters
		if name == "" {
			name = strings.TrimSpace(t.Name)
			desc = strings.TrimSpace(t.Description)
			params = t.Parameters
		}
		if name == "" {
			continue
		}
		decl := map[string]any{
			"name": name,
		}
		if desc != "" {
			decl["description"] = desc
		}
		if params != nil {
			decl["parameters"] = SanitizeJSONSchema(params)
		}
		decls = append(decls, decl)
	}
	return decls
}

// BuildToolConfig translates Anthropic/OpenAI tool_choice into Gemini
// toolConfig.functionCallingConfig.
func BuildToolConfig(toolChoice any) map[string]any {
	if toolChoice == nil {
		return nil
	}
	switch tc := toolChoice.(type) {
	case string:
		switch strings.ToLower(strings.TrimSpace(tc)) {
		case "auto":
			return map[string]any{"functionCallingConfig": map[string]any{"mode": "AUTO"}}
		case "any", "required":
			return map[string]any{"functionCallingConfig": map[string]any{"mode": "ANY"}}
		case "none":
			return map[string]any{"functionCallingConfig": map[string]any{"mode": "NONE"}}
		}
	case map[string]any:
		t, _ := tc["type"].(string)
		switch strings.ToLower(strings.TrimSpace(t)) {
		case "auto":
			return map[string]any{"functionCallingConfig": map[string]any{"mode": "AUTO"}}
		case "any":
			return map[string]any{"functionCallingConfig": map[string]any{"mode": "ANY"}}
		case "none":
			return map[string]any{"functionCallingConfig": map[string]any{"mode": "NONE"}}
		case "tool", "function":
			name, _ := tc["name"].(string)
			if name == "" {
				if fn, ok := tc["function"].(map[string]any); ok {
					name, _ = fn["name"].(string)
				}
			}
			if name != "" {
				return map[string]any{
					"functionCallingConfig": map[string]any{
						"mode":                 "ANY",
						"allowedFunctionNames": []string{name},
					},
				}
			}
		}
	}
	return nil
}

// mapFinishReason converts Gemini candidate finishReason to official Anthropic stop_reason.
func mapFinishReason(finishReason string, hasToolCalls bool) string {
	if hasToolCalls {
		return "tool_use"
	}
	switch strings.ToUpper(strings.TrimSpace(finishReason)) {
	case "MAX_TOKENS":
		return "max_tokens"
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII":
		return "refusal"
	default:
		return "end_turn"
	}
}

func parseArgsMap(rawJSON string) map[string]any {
	if strings.TrimSpace(rawJSON) == "" {
		return map[string]any{}
	}
	var out map[string]any
	if err := json.Unmarshal([]byte(rawJSON), &out); err != nil || out == nil {
		return map[string]any{}
	}
	return out
}

// thoughtSigCache preserves Gemini thoughtSignature tokens across multi-turn
// tool_use -> tool_result conversations (required by Gemini 2.5 / 3.x / 4 thinking models).
type thoughtSigCache struct {
	mu    sync.Mutex
	items map[string]string
	order []string
	cap   int
}

func newThoughtSigCache(capacity int) *thoughtSigCache {
	if capacity <= 0 {
		capacity = 256
	}
	return &thoughtSigCache{
		items: make(map[string]string, capacity),
		cap:   capacity,
	}
}

func (c *thoughtSigCache) Set(toolCallID, sig string) {
	if c == nil || toolCallID == "" || sig == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.items[toolCallID]; !exists {
		if len(c.order) >= c.cap {
			oldest := c.order[0]
			c.order = c.order[1:]
			delete(c.items, oldest)
		}
		c.order = append(c.order, toolCallID)
	}
	c.items[toolCallID] = sig
}

func (c *thoughtSigCache) Get(toolCallID string) string {
	if c == nil || toolCallID == "" {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.items[toolCallID]
}

package aistudio

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

const skipThoughtSig = "skip_thought_signature_validator"

var allowedGeminiFormats = map[string]bool{
	"date-time": true,
	"enum":      true,
	"float":     true,
	"double":    true,
	"int32":     true,
	"int64":     true,
}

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
	out := sanitizeSchemaNode(m, m, make(map[string]bool), 0)
	if _, hasType := out["type"]; !hasType {
		if _, hasAnyOf := out["anyOf"]; !hasAnyOf {
			out["type"] = "OBJECT"
		}
	}
	return out
}

func resolveRef(root map[string]any, ref string) map[string]any {
	if root == nil || !strings.HasPrefix(ref, "#/") {
		return nil
	}
	parts := strings.Split(strings.TrimPrefix(ref, "#/"), "/")
	var curr any = root
	for _, p := range parts {
		// Unescape RFC 6901 JSON Pointer tokens.
		p = strings.ReplaceAll(p, "~1", "/")
		p = strings.ReplaceAll(p, "~0", "~")
		m, ok := curr.(map[string]any)
		if !ok {
			return nil
		}
		next, exists := m[p]
		if !exists {
			return nil
		}
		curr = next
	}
	if target, ok := curr.(map[string]any); ok {
		return target
	}
	return nil
}

func mergeAllOf(node map[string]any, root map[string]any, visited map[string]bool) map[string]any {
	rawAllOf, ok := node["allOf"].([]any)
	if !ok || len(rawAllOf) == 0 {
		return node
	}
	merged := make(map[string]any)
	mergedProps := make(map[string]any)
	var mergedReq []any
	reqSeen := make(map[string]bool)

	// Start with sibling fields on node (excluding allOf itself).
	for k, v := range node {
		if k == "allOf" {
			continue
		}
		if k == "properties" {
			if pm, ok := v.(map[string]any); ok {
				for pk, pv := range pm {
					mergedProps[pk] = pv
				}
			}
			continue
		}
		if k == "required" {
			for _, r := range extractStringSlice(v) {
				if !reqSeen[r] {
					reqSeen[r] = true
					mergedReq = append(mergedReq, r)
				}
			}
			continue
		}
		merged[k] = v
	}

	for _, item := range rawAllOf {
		sub, ok := item.(map[string]any)
		if !ok || sub == nil {
			continue
		}
		if ref, hasRef := sub["$ref"].(string); hasRef && ref != "" {
			if visited[ref] {
				continue
			}
			if target := resolveRef(root, ref); target != nil {
				resolved := make(map[string]any, len(target)+len(sub))
				for k, v := range target {
					resolved[k] = v
				}
				for k, v := range sub {
					if k != "$ref" {
						resolved[k] = v
					}
				}
				sub = resolved
			}
		}
		if _, hasNestedAllOf := sub["allOf"]; hasNestedAllOf {
			sub = mergeAllOf(sub, root, visited)
		}
		for k, v := range sub {
			switch k {
			case "properties":
				if pm, ok := v.(map[string]any); ok {
					for pk, pv := range pm {
						mergedProps[pk] = pv
					}
				}
			case "required":
				for _, r := range extractStringSlice(v) {
					if !reqSeen[r] {
						reqSeen[r] = true
						mergedReq = append(mergedReq, r)
					}
				}
			default:
				if _, exists := merged[k]; !exists {
					merged[k] = v
				}
			}
		}
	}

	if len(mergedProps) > 0 {
		merged["properties"] = mergedProps
	}
	if len(mergedReq) > 0 {
		merged["required"] = mergedReq
	}
	return merged
}

func extractStringSlice(raw any) []string {
	switch s := raw.(type) {
	case []string:
		return s
	case []any:
		out := make([]string, 0, len(s))
		for _, item := range s {
			if str, ok := item.(string); ok {
				out = append(out, str)
			}
		}
		return out
	default:
		return nil
	}
}

func sanitizeSchemaNode(node map[string]any, root map[string]any, visited map[string]bool, depth int) map[string]any {
	if node == nil {
		return map[string]any{"type": "STRING"}
	}

	working := node

	// Resolve local JSON Pointer $ref with cycle protection, preserving sibling keys (e.g. description).
	if ref, ok := working["$ref"].(string); ok && ref != "" {
		if visited[ref] {
			out := map[string]any{"type": "STRING"}
			if desc, ok := working["description"].(string); ok && strings.TrimSpace(desc) != "" {
				out["description"] = desc
			}
			return out
		}
		if target := resolveRef(root, ref); target != nil {
			nextVisited := make(map[string]bool, len(visited)+1)
			for k, v := range visited {
				nextVisited[k] = v
			}
			nextVisited[ref] = true
			visited = nextVisited

			combined := make(map[string]any, len(target)+len(working))
			for k, v := range target {
				combined[k] = v
			}
			for k, v := range working {
				if k != "$ref" {
					combined[k] = v
				}
			}
			working = combined
		}
	}

	// Flatten allOf into a single merged schema node.
	if _, hasAllOf := working["allOf"]; hasAllOf {
		working = mergeAllOf(working, root, visited)
	}

	// Collapse 2-element anyOf/oneOf containing {"type":"null"} into nullable: true.
	var nullable bool
	var siblingDesc string
	if d, ok := working["description"].(string); ok && strings.TrimSpace(d) != "" {
		siblingDesc = d
	}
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
		if s, ok := cVal.(string); ok {
			out["enum"] = []any{s}
			out["type"] = "STRING"
		} else {
			out["enum"] = []any{fmt.Sprint(cVal)}
			out["type"] = "STRING"
		}
	}

	// Handle type (string, []any, or []string like []string{"string", "null"}).
	if rawType, ok := working["type"]; ok {
		switch t := rawType.(type) {
		case string:
			if strings.EqualFold(t, "null") {
				out["nullable"] = true
			} else if gt := toGeminiType(t); gt != "" {
				out["type"] = gt
			}
		case []string:
			var nonNullTypes []string
			for _, s := range t {
				if strings.EqualFold(s, "null") {
					out["nullable"] = true
				} else if gt := toGeminiType(s); gt != "" {
					nonNullTypes = append(nonNullTypes, gt)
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
	} else if siblingDesc != "" {
		out["description"] = siblingDesc
	}

	// Preserve only Gemini-supported format values.
	if fmtVal, ok := working["format"].(string); ok {
		fmtVal = strings.TrimSpace(fmtVal)
		if allowedGeminiFormats[fmtVal] {
			out["format"] = fmtVal
		}
	}

	// Normalize enum values to strings (Gemini requires STRING type for enums) and lift nil -> nullable.
	if rawEnum, ok := working["enum"]; ok {
		var cleanEnum []any
		switch ev := rawEnum.(type) {
		case []any:
			for _, item := range ev {
				if item == nil {
					out["nullable"] = true
					continue
				}
				if s, ok := item.(string); ok {
					cleanEnum = append(cleanEnum, s)
				} else {
					cleanEnum = append(cleanEnum, fmt.Sprint(item))
				}
			}
		case []string:
			for _, s := range ev {
				cleanEnum = append(cleanEnum, s)
			}
		}
		if len(cleanEnum) > 0 {
			out["enum"] = cleanEnum
			out["type"] = "STRING"
		}
	}

	// Handle anyOf / oneOf (collapse all-const unions into STRING enum, otherwise translate to anyOf).
	if _, alreadyHasAnyOf := out["anyOf"]; !alreadyHasAnyOf {
		for _, unionKey := range []string{"anyOf", "oneOf"} {
			if arr, ok := working[unionKey].([]any); ok && len(arr) > 0 {
				if enumVals, hadNull, allConst := collapseConstUnion(arr); allConst && len(enumVals) > 0 {
					out["type"] = "STRING"
					out["enum"] = enumVals
					if hadNull {
						out["nullable"] = true
					}
					break
				}
				var sanitized []any
				for _, item := range arr {
					if sub, ok := item.(map[string]any); ok {
						if t, _ := sub["type"].(string); strings.EqualFold(t, "null") {
							out["nullable"] = true
							continue
						}
						sanitized = append(sanitized, sanitizeSchemaNode(sub, root, visited, depth+1))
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
					// Gemini rejects type alongside anyOf; drop top-level type when using anyOf.
					delete(out, "type")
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
				cleanProps[k] = sanitizeSchemaNode(sub, root, visited, depth+1)
			}
		}
		if len(cleanProps) > 0 || depth == 0 {
			out["properties"] = cleanProps
			if _, hasType := out["type"]; !hasType {
				out["type"] = "OBJECT"
			}
			if rawReq, ok := working["required"]; ok {
				var cleanReq []string
				for _, name := range extractStringSlice(rawReq) {
					if _, exists := cleanProps[name]; exists {
						cleanReq = append(cleanReq, name)
					}
				}
				if len(cleanReq) > 0 {
					out["required"] = cleanReq
				}
			}
		}
	}

	// Recurse into array items; Gemini requires ARRAY schemas to declare items.
	if rawItems, ok := working["items"].(map[string]any); ok {
		out["items"] = sanitizeSchemaNode(rawItems, root, visited, depth+1)
		if _, hasType := out["type"]; !hasType {
			out["type"] = "ARRAY"
		}
	} else if out["type"] == "ARRAY" {
		out["items"] = map[string]any{"type": "STRING"}
	}

	// Gemini rejects nested OBJECT schemas with empty/missing properties (e.g. map/additionalProperties).
	if depth > 0 && out["type"] == "OBJECT" {
		props, _ := out["properties"].(map[string]any)
		if len(props) == 0 {
			out["type"] = "STRING"
			delete(out, "properties")
			delete(out, "required")
		}
	}

	if _, hasType := out["type"]; !hasType {
		if _, hasAnyOf := out["anyOf"]; !hasAnyOf {
			out["type"] = "STRING"
		}
	}

	return out
}

func collapseConstUnion(arr []any) ([]any, bool, bool) {
	var vals []any
	var hadNull bool
	for _, item := range arr {
		sub, ok := item.(map[string]any)
		if !ok {
			return nil, false, false
		}
		if t, _ := sub["type"].(string); strings.EqualFold(t, "null") {
			hadNull = true
			continue
		}
		cVal, hasConst := sub["const"]
		if !hasConst {
			return nil, false, false
		}
		if cVal == nil {
			hadNull = true
			continue
		}
		if s, ok := cVal.(string); ok {
			vals = append(vals, s)
		} else {
			vals = append(vals, fmt.Sprint(cVal))
		}
	}
	return vals, hadNull, len(vals) > 0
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
			sanitized := SanitizeJSONSchema(params)
			// Omit parameters on zero-arg tools (empty properties map) because Gemini
			// Developer API rejects OBJECT schemas with empty properties.
			if sanitized["type"] == "OBJECT" {
				props, _ := sanitized["properties"].(map[string]any)
				if len(props) > 0 {
					decl["parameters"] = sanitized
				}
			} else {
				decl["parameters"] = sanitized
			}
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

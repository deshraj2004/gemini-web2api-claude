package format

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
	"github.com/ikhsan3adi/gemini-web2api/internal/multimodal"
)

func RandHex(n int) string {
	bytes := make([]byte, (n+1)/2)
	_, _ = rand.Read(bytes)
	return hex.EncodeToString(bytes)[:n]
}

// DecodeDataURL decodes a `data:<mime>[;param=...][;base64],<payload>` URL into bytes and MIME.
func DecodeDataURL(dataURL string) ([]byte, string, error) {
	if !strings.HasPrefix(dataURL, "data:") {
		return nil, "", fmt.Errorf("not a data URL")
	}
	commaIdx := strings.IndexByte(dataURL, ',')
	if commaIdx == -1 {
		return nil, "", fmt.Errorf("not a data URL")
	}
	meta := dataURL[len("data:"):commaIdx]
	payload := dataURL[commaIdx+1:]

	var mime string
	isBase64 := false
	if meta != "" {
		segs := strings.Split(meta, ";")
		if first := strings.ToLower(strings.TrimSpace(segs[0])); first != "" && !strings.Contains(first, "=") && first != "base64" {
			mime = first
		}
		for _, seg := range segs {
			if strings.EqualFold(strings.TrimSpace(seg), "base64") {
				isBase64 = true
			}
		}
	}

	var decoded []byte
	if isBase64 {
		var err error
		decoded, err = multimodal.DecodeBase64Raw(payload)
		if err != nil {
			return nil, "", fmt.Errorf("base64 decode failed: %w", err)
		}
	} else {
		decodedStr, err := url.PathUnescape(payload)
		if err != nil {
			return nil, "", fmt.Errorf("data URL percent-decode failed: %w", err)
		}
		decoded = []byte(decodedStr)
	}

	if mime == "" || mime == "application/octet-stream" {
		mime = multimodal.DetectImageMime(decoded)
	}
	return decoded, mime, nil
}

// ImageFromURL returns an Image with URL set for remote passthrough.
func ImageFromURL(rawURL string) Image {
	mime := "image/png"
	cleanURL := rawURL
	if qIdx := strings.IndexAny(cleanURL, "?#"); qIdx != -1 {
		cleanURL = cleanURL[:qIdx]
	}
	if extIdx := strings.LastIndex(cleanURL, "."); extIdx != -1 {
		ext := strings.ToLower(cleanURL[extIdx:])
		switch ext {
		case ".jpg", ".jpeg":
			mime = "image/jpeg"
		case ".png":
			mime = "image/png"
		case ".gif":
			mime = "image/gif"
		case ".webp":
			mime = "image/webp"
		case ".bmp":
			mime = "image/bmp"
		case ".svg":
			mime = "image/svg+xml"
		case ".tif", ".tiff":
			mime = "image/tiff"
		case ".heic":
			mime = "image/heic"
		case ".heif":
			mime = "image/heif"
		case ".avif":
			mime = "image/avif"
		case ".pdf":
			mime = "application/pdf"
		case ".txt":
			mime = "text/plain"
		}
	}
	return Image{URL: rawURL, MIME: mime}
}

// imageFromURLString resolves a URL string (remote or data:) into an Image.
func imageFromURLString(rawURL, mimeHint string) (Image, bool) {
	if rawURL == "" {
		return Image{}, false
	}
	if strings.HasPrefix(rawURL, "data:") {
		data, mime, err := DecodeDataURL(rawURL)
		if err != nil {
			return Image{}, false
		}
		if mimeHint != "" && (mime == "" || mime == "image/png") {
			mime = mimeHint
		}
		return Image{Data: data, MIME: mime}, true
	}
	img := ImageFromURL(rawURL)
	if mimeHint != "" {
		img.MIME = mimeHint
	}
	return img, true
}

func partMime(m map[string]any) string {
	for _, k := range []string{"mime_type", "mime", "media_type"} {
		if s, _ := m[k].(string); s != "" {
			return s
		}
	}
	return ""
}

// ImageFromPart parses an OpenAI-style or Anthropic-style content part (image_url, input_image, image, document) into an Image.
func ImageFromPart(mapItem map[string]any) (Image, bool) {
	iType, _ := mapItem["type"].(string)

	switch iType {
	case "image_url":
		raw := mapItem["image_url"]
		if urlObj, ok := raw.(map[string]any); ok {
			urlStr, _ := urlObj["url"].(string)
			mimeHint := partMime(urlObj)
			return imageFromURLString(urlStr, mimeHint)
		}
		if urlStr, ok := raw.(string); ok {
			return imageFromURLString(urlStr, "")
		}
	case "input_image", "image", "document":
		// Handle raw Anthropic source wrapper if passed directly without prior normalization.
		if src, ok := mapItem["source"].(map[string]any); ok {
			srcType, _ := src["type"].(string)
			mime := partMime(src)
			if mime == "" {
				mime = partMime(mapItem)
			}
			switch srcType {
			case "base64":
				if dataStr, _ := src["data"].(string); strings.TrimSpace(dataStr) != "" {
					decoded, err := multimodal.DecodeBase64Raw(dataStr)
					if err != nil {
						return Image{}, false
					}
					if mime == "" {
						if iType == "document" {
							mime = "application/pdf"
						} else {
							mime = multimodal.DetectImageMime(decoded)
						}
					}
					return Image{Data: decoded, MIME: mime}, true
				}
			case "url":
				if urlStr, _ := src["url"].(string); strings.TrimSpace(urlStr) != "" {
					if mime == "" && iType == "document" {
						mime = "application/pdf"
					}
					return imageFromURLString(urlStr, mime)
				}
			}
		}

		var urlRaw any
		if u, ok := mapItem["image_url"]; ok {
			urlRaw = u
		} else if u, ok := mapItem["url"]; ok {
			urlRaw = u
		}
		if urlObj, ok := urlRaw.(map[string]any); ok {
			urlStr, _ := urlObj["url"].(string)
			mimeHint := partMime(urlObj)
			if mimeHint == "" {
				mimeHint = partMime(mapItem)
			}
			if mimeHint == "" && iType == "document" {
				mimeHint = "application/pdf"
			}
			if urlStr != "" {
				return imageFromURLString(urlStr, mimeHint)
			}
		} else if urlStr, ok := urlRaw.(string); ok && urlStr != "" {
			mimeHint := partMime(mapItem)
			if mimeHint == "" && iType == "document" {
				img := ImageFromURL(urlStr)
				if !strings.HasPrefix(urlStr, "data:") && img.MIME == "image/png" {
					mimeHint = "application/pdf"
				}
			}
			return imageFromURLString(urlStr, mimeHint)
		}
		var imageData string
		if s, ok := mapItem["data"].(string); ok && s != "" {
			imageData = s
		} else if s, ok := mapItem["base64"].(string); ok && s != "" {
			imageData = s
		}
		if imageData != "" {
			mime := partMime(mapItem)
			if strings.HasPrefix(imageData, "data:") {
				data, decMime, err := DecodeDataURL(imageData)
				if err != nil {
					return Image{}, false
				}
				if mime == "" {
					mime = decMime
				}
				return Image{Data: data, MIME: mime}, true
			}
			decoded, err := multimodal.DecodeBase64Raw(imageData)
			if err != nil {
				return Image{}, false
			}
			if mime == "" {
				if iType == "document" {
					mime = "application/pdf"
				} else {
					mime = multimodal.DetectImageMime(decoded)
				}
			}
			return Image{Data: decoded, MIME: mime}, true
		}
	}

	return Image{}, false
}

// BuildToolChoiceInstruction returns a prompt suffix based on the tool_choice parameter.
func BuildToolChoiceInstruction(toolChoice any) string {
	var out strings.Builder
	if strChoice, ok := toolChoice.(string); ok {
		switch strChoice {
		case "none":
			return "\n\nIMPORTANT: Do NOT call any tools. Respond with text only."
		case "required", "any":
			out.WriteString("\n\nIMPORTANT: You MUST call at least one tool. Do not respond with text only.")
		}
	} else if mapChoice, ok := toolChoice.(map[string]any); ok {
		t, _ := mapChoice["type"].(string)
		switch t {
		case "none":
			return "\n\nIMPORTANT: Do NOT call any tools. Respond with text only."
		case "required", "any":
			out.WriteString("\n\nIMPORTANT: You MUST call at least one tool. Do not respond with text only.")
		case "tool":
			if name, _ := mapChoice["name"].(string); name != "" {
				fmt.Fprintf(&out, "\n\nIMPORTANT: You MUST call the tool %q. Do not call other tools.", name)
			}
		case "function", "":
			if fn, ok := mapChoice["function"].(map[string]any); ok {
				if name, ok := fn["name"].(string); ok && name != "" {
					fmt.Fprintf(&out, "\n\nIMPORTANT: You MUST call the tool %q. Do not call other tools.", name)
				}
			}
		}
		if dp, _ := mapChoice["disable_parallel_tool_use"].(bool); dp {
			out.WriteString("\n\nIMPORTANT: Call at most ONE tool per turn. Do not emit parallel tool calls.")
		}
	}
	return out.String()
}

func hasDisableParallelToolUse(req models.OpenAIChatRequest) bool {
	if req.DisableParallelToolUse {
		return true
	}
	if m, ok := req.ToolChoice.(map[string]any); ok {
		dp, _ := m["disable_parallel_tool_use"].(bool)
		return dp
	}
	return false
}

func MessagesToPrompt(req models.OpenAIChatRequest) (string, []Image, error) {
	var parts []string
	var images []Image

	strChoice, isStr := req.ToolChoice.(string)
	isNone := isStr && strChoice == "none"
	if !isNone {
		if m, ok := req.ToolChoice.(map[string]any); ok {
			if t, _ := m["type"].(string); t == "none" {
				isNone = true
			}
		}
	}
	if !isNone && len(req.Tools) > 0 {
		var toolDefs []models.OpenAIFunction
		for _, tool := range req.Tools {
			fn := tool.Function
			if fn.Name == "" {
				fn.Name = tool.Name
			}
			if fn.Description == "" {
				fn.Description = tool.Description
			}
			if fn.Parameters == nil {
				fn.Parameters = tool.Parameters
			}
			if fn.Parameters == nil {
				fn.Parameters = map[string]any{}
			}

			toolDefs = append(toolDefs, fn)
		}

		if len(toolDefs) > 0 {
			constraint := BuildToolChoiceInstruction(req.ToolChoice)
			singleToolNote := "You may emit multiple tool_call blocks, one per tool. "
			if hasDisableParallelToolUse(req) {
				singleToolNote = "You may emit at most ONE tool_call block per turn (parallel tool calls are disabled). "
				if !strings.Contains(constraint, "at most ONE tool") {
					constraint += "\n\nIMPORTANT: Call at most ONE tool per turn. Do not emit parallel tool calls."
				}
			}
			defsJSON, _ := json.Marshal(toolDefs)
			// Ultra-compact tool index: when tool defs exceed 8KB or 20+ tools,
			// render tight signatures `name(param1:type*, param2:type) - short 1-line desc`
			// so 119 tools fit in ~5-8 KB while preserving exact names, required params, and types.
			toolsHeader := "Available tools:"
			toolsBody := string(defsJSON)
			if len(defsJSON) > 8000 || len(toolDefs) >= 20 {
				origLen := len(defsJSON)
				toolsBody = FormatCompactToolIndex(toolDefs)
				toolsHeader = "Available tools (* = required):"
				log.Printf("Compacted %d tools: %d -> %d bytes", len(toolDefs), origLen, len(toolsBody))
			}
			parts = append(parts, fmt.Sprintf(
				"# Tool Use\n\n"+
					"The tools below are provided by the client application and are executed by the client, not by you. "+
					"Never claim you lack file, shell, network, or tool access while these tools are available. "+
					"Call format:\n"+
					"```tool_call\n{\"name\": \"tool_name\", \"arguments\": {...}}\n```\n"+
					"When the user asks for an action a tool can perform, emit at least one tool_call block and do not answer with advice instead. "+
					"%s"+
					"When calling tools, output ONLY the tool_call block(s) and never invent tool results. "+
					"Never output Gemini web UI XML tags such as <Questionnaire>, <Image src=\"image_agent_tag_...\">, or <FollowUp>; use Mermaid/SVG for diagrams and the client tools above instead.\n\n"+
					"%s\n%s%s",
				singleToolNote,
				toolsHeader,
				toolsBody,
				constraint,
			))
		}
	}

	seenReminders := make(map[string]bool)

	for _, msg := range req.Messages {
		role := msg.Role
		if role == "" {
			role = "user"
		}

		var contentStr string
		if strContent, ok := msg.Content.(string); ok {
			contentStr = strContent
		} else {
			var contentList []any
			switch cl := msg.Content.(type) {
			case []any:
				contentList = cl
			case []map[string]any:
				contentList = make([]any, len(cl))
				for i, m := range cl {
					contentList[i] = m
				}
			}
			if contentList != nil {
				var textParts []string
				for _, item := range contentList {
					if mapItem, ok := item.(map[string]any); ok {
						iType, _ := mapItem["type"].(string)
						if iType == "text" || iType == "input_text" || iType == "output_text" {
							if t, ok := mapItem["text"].(string); ok {
								textParts = append(textParts, t)
							}
						} else if img, ok := ImageFromPart(mapItem); ok {
							images = append(images, img)
							if iType == "document" || strings.EqualFold(img.MIME, "application/pdf") {
								textParts = append(textParts, "[Document attached]")
							} else {
								textParts = append(textParts, "[Image attached]")
							}
						}
					} else if s, ok := item.(string); ok && s != "" {
						textParts = append(textParts, s)
					}
				}
				contentStr = strings.Join(textParts, " ")
			}
		}

		switch role {
		case "system":
			contentStr = compactSystemText(contentStr, seenReminders)
			if contentStr != "" {
				parts = append(parts, fmt.Sprintf("[System instruction]: %s", contentStr))
			}
		case "assistant":
			if len(msg.ToolCalls) > 0 {
				var tcStrs []string
				for _, tc := range msg.ToolCalls {
					argsStr := tc.Function.Arguments
					if strings.TrimSpace(argsStr) == "" {
						argsStr = "{}"
					}
					tcStrs = append(tcStrs, fmt.Sprintf("```tool_call\n{\"name\": \"%s\", \"arguments\": %s}\n```", tc.Function.Name, argsStr))
				}
				if contentStr != "" {
					parts = append(parts, fmt.Sprintf("[Assistant]: %s\n%s", contentStr, strings.Join(tcStrs, "\n")))
				} else {
					parts = append(parts, fmt.Sprintf("[Assistant]:\n%s", strings.Join(tcStrs, "\n")))
				}
			} else {
				parts = append(parts, fmt.Sprintf("[Assistant]: %s", contentStr))
			}
		case "tool":
			contentStr = dedupeSystemReminders(contentStr, seenReminders)
			label := msg.Name
			if msg.ToolCallID != "" {
				label = msg.ToolCallID
				if msg.Name != "" {
					label = fmt.Sprintf("%s %s", msg.Name, msg.ToolCallID)
				}
			}
			parts = append(parts, fmt.Sprintf("[Tool result for %s]: %s", label, contentStr))
		default:
			contentStr = dedupeSystemReminders(contentStr, seenReminders)
			if contentStr != "" {
				parts = append(parts, contentStr)
			}
		}
	}

	return strings.Join(parts, "\n\n"), images, nil
}

var toolArgumentKeys = []string{"arguments", "parameters", "args", "input"}

type fencedBlock struct {
	start int
	end   int
	tag   string
	body  string
}

// scanToolFences finds fenced code blocks (` ```tag\n...\n``` `) while ignoring
// triple backticks embedded inside JSON string literals (e.g., Write/Edit markdown content).
func scanToolFences(text string) []fencedBlock {
	var blocks []fencedBlock
	i := 0
	n := len(text)
	for i < n {
		idx := strings.Index(text[i:], "```")
		if idx == -1 {
			break
		}
		fenceStart := i + idx
		afterOpen := fenceStart + 3

		nl := strings.IndexByte(text[afterOpen:], '\n')
		if nl == -1 {
			break
		}
		tag := strings.TrimSpace(text[afterOpen : afterOpen+nl])
		// Strip trailing \r on CRLF
		tag = strings.TrimSuffix(tag, "\r")
		if tag == "" || strings.ContainsAny(tag, " \t`") {
			i = afterOpen + nl + 1
			continue
		}

		normTag := strings.ToLower(strings.ReplaceAll(tag, "-", "_"))
		bodyStart := afterOpen + nl + 1

		// Scan body respecting JSON string literals and escapes so ``` inside
		// a JSON string value does not prematurely close the fence.
		inString := false
		escaped := false
		braceDepth := 0
		bodyEnd := -1
		nextPos := n

		for j := bodyStart; j < n; j++ {
			ch := text[j]
			if inString {
				if escaped {
					escaped = false
					continue
				}
				if ch == '\\' {
					escaped = true
					continue
				}
				if ch == '"' {
					inString = false
				}
				continue
			}

			if ch == '"' {
				inString = true
				continue
			}
			if ch == '{' || ch == '[' {
				braceDepth++
				continue
			}
			if ch == '}' || ch == ']' {
				if braceDepth > 0 {
					braceDepth--
				}
				continue
			}
			if braceDepth == 0 && ch == '`' && strings.HasPrefix(text[j:], "```") {
				bodyEnd = j
				nextPos = j + 3
				break
			}
		}

		if bodyEnd == -1 {
			bodyEnd = n
			nextPos = n
		}

		blocks = append(blocks, fencedBlock{
			start: fenceStart,
			end:   nextPos,
			tag:   normTag,
			body:  text[bodyStart:bodyEnd],
		})
		i = nextPos
	}
	return blocks
}

// ParseToolCalls extracts tool calls from the raw string output of the model.
// It accepts tool_call, tool-call, function_call, and json fences, plus bare
// JSON objects or arrays that look like calls, then removes the extracted
// blocks from the returned text.
func ParseToolCalls(text string) (string, []models.OpenAIToolCall) {
	clean, calls, ok := parseFencedToolCalls(text)
	if ok {
		return clean, calls
	}
	if clean, calls, ok := parseBareToolCalls(text); ok {
		return clean, calls
	}
	return text, nil
}

func parseFencedToolCalls(text string) (string, []models.OpenAIToolCall, bool) {
	blocks := scanToolFences(text)
	if len(blocks) == 0 {
		return text, nil, false
	}

	var calls []models.OpenAIToolCall
	firstStart := -1
	found := false

	for _, b := range blocks {
		var parsed []models.OpenAIToolCall
		switch b.tag {
		case "tool_call", "function_call":
			parsed = extractToolCalls(b.body, false)
		case "json":
			parsed = extractToolCalls(b.body, true)
		default:
			continue
		}
		if len(parsed) == 0 {
			continue
		}
		if firstStart == -1 {
			firstStart = b.start
		}
		calls = append(calls, parsed...)
		found = true
	}

	if !found {
		return text, nil, false
	}
	// Keep only prose that appeared before the first tool call. Anything the
	// model writes after a call is usually an invented result and is dropped.
	return strings.TrimSpace(text[:firstStart]), calls, true
}

func parseBareToolCalls(text string) (string, []models.OpenAIToolCall, bool) {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" || (trimmed[0] != '{' && trimmed[0] != '[') {
		return text, nil, false
	}
	calls := extractToolCalls(trimmed, false)
	if len(calls) == 0 {
		return text, nil, false
	}
	return "", calls, true
}

func extractToolCalls(content string, requireArgs bool) []models.OpenAIToolCall {
	content = strings.TrimSpace(content)
	content = strings.TrimSuffix(content, "```")
	content = strings.TrimSpace(content)
	if content == "" {
		return nil
	}

	dec := json.NewDecoder(bytes.NewBufferString(content))
	dec.UseNumber()

	var items []any
	for {
		var payload any
		err := dec.Decode(&payload)
		if err == io.EOF {
			break
		}
		if err != nil {
			if len(items) == 0 {
				return nil
			}
			break
		}
		switch v := payload.(type) {
		case map[string]any:
			items = append(items, v)
		case []any:
			items = append(items, v...)
		}
	}

	var calls []models.OpenAIToolCall
	for _, item := range items {
		m, ok := item.(map[string]any)
		if !ok {
			continue
		}
		if fn, ok := m["function"].(map[string]any); ok {
			m = fn
		}
		name, _ := m["name"].(string)
		if name == "" {
			continue
		}

		argsStr := "{}"
		if rawArgs, ok := toolArguments(m); ok {
			switch v := rawArgs.(type) {
			case string:
				if strings.TrimSpace(v) != "" {
					argsStr = v
				}
			default:
				if b, err := json.Marshal(v); err == nil {
					argsStr = string(b)
				}
			}
		} else if requireArgs {
			continue
		}

		calls = append(calls, models.OpenAIToolCall{
			ID:   fmt.Sprintf("call_%s", RandHex(8)),
			Type: "function",
			Function: models.OpenAIToolCallFunction{
				Name:      name,
				Arguments: argsStr,
			},
		})
	}
	return calls
}

func toolArguments(m map[string]any) (any, bool) {
	for _, key := range toolArgumentKeys {
		if v, ok := m[key]; ok && v != nil {
			return v, true
		}
	}
	return nil, false
}

const compactToolTargetBytes = 7800

// FormatCompactToolIndex formats tool definitions into an ultra-compact signature index:
// `name(param1:type*, param2:type) - short 1-line desc`
// marking required parameters with `*` while preserving exact tool names, required parameter names, and types.
func FormatCompactToolIndex(defs []models.OpenAIFunction) string {
	maxDescLen := 64
	switch {
	case len(defs) > 80:
		maxDescLen = 30
	case len(defs) > 40:
		maxDescLen = 44
	}

	render := func(descLimit int, maxOptionalPerTool int) string {
		var sb strings.Builder
		sb.Grow(len(defs) * 64)
		for i, fn := range defs {
			if i > 0 {
				sb.WriteByte('\n')
			}
			sb.WriteString(fn.Name)
			sb.WriteByte('(')
			sb.WriteString(formatCompactParamList(fn.Parameters, maxOptionalPerTool))
			sb.WriteByte(')')
			if desc := shortenToolDescOneLine(fn.Description, descLimit); desc != "" {
				sb.WriteString(" - ")
				sb.WriteString(desc)
			}
		}
		return sb.String()
	}

	out := render(maxDescLen, -1)
	if len(defs) >= 80 && len(out) > compactToolTargetBytes {
		out = render(22, 1)
		if len(out) > compactToolTargetBytes {
			out = render(22, 0)
			if len(out) > compactToolTargetBytes {
				out = render(12, 0)
			}
		}
	}
	return out
}

func formatCompactParamList(raw any, maxOptional int) string {
	m, ok := raw.(map[string]any)
	if !ok {
		return ""
	}
	props, ok := m["properties"].(map[string]any)
	if !ok || len(props) == 0 {
		return ""
	}

	reqSet := extractRequiredSet(m["required"])
	keys := make([]string, 0, len(props))
	for k := range props {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		ri, rj := reqSet[keys[i]], reqSet[keys[j]]
		if ri != rj {
			return ri
		}
		return keys[i] < keys[j]
	})

	var params []string
	optCount := 0
	for _, k := range keys {
		isReq := reqSet[k]
		if !isReq && maxOptional >= 0 {
			if optCount >= maxOptional {
				continue
			}
			optCount++
		}
		typ := extractCompactParamType(props[k])
		if isReq {
			params = append(params, k+":"+typ+"*")
		} else {
			params = append(params, k+":"+typ)
		}
	}
	return strings.Join(params, ", ")
}

func extractRequiredSet(raw any) map[string]bool {
	reqSet := make(map[string]bool)
	switch v := raw.(type) {
	case []any:
		for _, r := range v {
			if s, ok := r.(string); ok && s != "" {
				reqSet[s] = true
			}
		}
	case []string:
		for _, s := range v {
			if s != "" {
				reqSet[s] = true
			}
		}
	}
	return reqSet
}

func extractCompactParamType(raw any) string {
	pm, ok := raw.(map[string]any)
	if !ok {
		return "any"
	}
	if enumVals, ok := pm["enum"].([]any); ok && len(enumVals) > 0 && len(enumVals) <= 4 {
		ev := make([]string, 0, len(enumVals))
		totalLen := 0
		for _, e := range enumVals {
			s := fmt.Sprintf("%v", e)
			totalLen += len(s) + 1
			ev = append(ev, s)
		}
		if totalLen <= 28 {
			return strings.Join(ev, "|")
		}
	}
	switch t := pm["type"].(type) {
	case string:
		if t != "" {
			return t
		}
	case []any:
		var types []string
		for _, item := range t {
			if s, ok := item.(string); ok && s != "" {
				types = append(types, s)
			}
		}
		if len(types) > 0 {
			return strings.Join(types, "|")
		}
	}
	for _, unionKey := range []string{"anyOf", "oneOf"} {
		if arr, ok := pm[unionKey].([]any); ok && len(arr) > 0 {
			var types []string
			seen := make(map[string]bool)
			for _, item := range arr {
				if sub, ok := item.(map[string]any); ok {
					if st, ok := sub["type"].(string); ok && st != "" && !seen[st] {
						seen[st] = true
						types = append(types, st)
					}
				}
			}
			if len(types) > 0 {
				return strings.Join(types, "|")
			}
		}
	}
	return "any"
}

func shortenToolDescOneLine(desc string, maxLen int) string {
	if maxLen <= 0 {
		return ""
	}
	desc = strings.ReplaceAll(desc, "\r\n", "\n")
	desc = strings.TrimSpace(desc)
	if desc == "" {
		return ""
	}

	var firstLine string
	for _, rawLine := range strings.Split(desc, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "<") || strings.HasPrefix(line, "```") {
			continue
		}
		line = strings.TrimLeft(line, "#-* ")
		line = strings.TrimSpace(line)
		if line != "" {
			firstLine = line
			break
		}
	}
	if firstLine == "" {
		firstLine = desc
	}

	clean := strings.Join(strings.Fields(firstLine), " ")
	if len(clean) <= maxLen {
		return clean
	}
	if dot := strings.Index(clean[:maxLen], ". "); dot >= 14 {
		return clean[:dot+1]
	}
	if maxLen <= 3 {
		return truncateUTF8(clean, maxLen)
	}
	cut := truncateUTF8(clean, maxLen-3)
	if sp := strings.LastIndexByte(cut, ' '); sp >= 10 {
		cut = cut[:sp]
	}
	return strings.TrimRight(cut, " ,;:-") + "..."
}

func truncateUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	for maxBytes > 0 && !utf8.RuneStart(s[maxBytes]) {
		maxBytes--
	}
	return s[:maxBytes]
}

var (
	reSystemReminderBlock = regexp.MustCompile(`(?is)<system-reminder\b[^>]*>(.*?)</system-reminder>`)
	reWhitespaceOnlyLine  = regexp.MustCompile(`(?m)^[ \t]+$`)
)

// CompactSystemPrompt removes repeated <system-reminder> boilerplate and collapses
// redundant blank lines while preserving all real instructions verbatim.
func CompactSystemPrompt(s string) string {
	return compactSystemText(s, make(map[string]bool))
}

func compactSystemText(s string, seenReminders map[string]bool) string {
	if s == "" {
		return ""
	}
	s = strings.ReplaceAll(s, "\r\n", "\n")
	s = applyOutsideCodeFences(s, func(seg string) string {
		seg = dedupeSystemRemindersSegment(seg, seenReminders)
		seg = reWhitespaceOnlyLine.ReplaceAllString(seg, "")
		seg = reMultiBlank.ReplaceAllString(seg, "\n\n")
		return seg
	})
	return strings.TrimSpace(s)
}

func dedupeSystemReminders(s string, seenReminders map[string]bool) string {
	if s == "" || !strings.Contains(strings.ToLower(s), "<system-reminder") {
		return s
	}
	out := applyOutsideCodeFences(s, func(seg string) string {
		seg = dedupeSystemRemindersSegment(seg, seenReminders)
		seg = reWhitespaceOnlyLine.ReplaceAllString(seg, "")
		seg = reMultiBlank.ReplaceAllString(seg, "\n\n")
		return seg
	})
	return strings.TrimSpace(out)
}

func dedupeSystemRemindersSegment(seg string, seenReminders map[string]bool) string {
	if !strings.Contains(strings.ToLower(seg), "<system-reminder") {
		return seg
	}
	return reSystemReminderBlock.ReplaceAllStringFunc(seg, func(full string) string {
		sub := reSystemReminderBlock.FindStringSubmatch(full)
		if len(sub) < 2 {
			return ""
		}
		norm := strings.Join(strings.Fields(sub[1]), " ")
		if norm == "" {
			return ""
		}
		if seenReminders[norm] {
			return ""
		}
		seenReminders[norm] = true
		return full
	})
}

func applyOutsideCodeFences(s string, fn func(string) string) string {
	var out strings.Builder
	pos := 0
	n := len(s)
	for pos < n {
		fenceStart := findCodeFenceOpen(s, pos)
		if fenceStart == -1 {
			out.WriteString(fn(s[pos:]))
			break
		}
		if fenceStart > pos {
			out.WriteString(fn(s[pos:fenceStart]))
		}
		fenceEnd := findCodeFenceClose(s, fenceStart)
		out.WriteString(s[fenceStart:fenceEnd])
		pos = fenceEnd
	}
	return out.String()
}
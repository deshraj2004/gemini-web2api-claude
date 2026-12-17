package format

import (
	"encoding/json"
	"encoding/xml"
	"fmt"
	"regexp"
	"strings"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

var reMultiBlank = regexp.MustCompile(`\n{3,}`)

var geminiWebTagNames = []string{
	"questionnaire",
	"image",
	"followup",
	"elicitationsgroup",
	"elicitation",
}

type xmlQuestionnaire struct {
	Steps []xmlFormStep `xml:"FormStep"`
}

type xmlFormStep struct {
	SelectionType string          `xml:"selectionType,attr"`
	Subtitle      string          `xml:"subtitle,attr"`
	Title         string          `xml:"title,attr"`
	Options       []xmlListOption `xml:"ListOptions>ListOption"`
	CustomInput   *xmlCustomInput `xml:"CustomInput"`
}

type xmlListOption struct {
	Label string `xml:"label,attr"`
	Value string `xml:"value,attr"`
}

type xmlCustomInput struct {
	Placeholder string `xml:"placeholder,attr"`
}

// CleanGeminiWebTags removes Gemini Web UI-only XML tags (<Questionnaire>,
// <Image src="image_agent_tag_...">, <FollowUp>, <ElicitationsGroup>) from model replies.
// When hasAskUserTool is true and a valid <Questionnaire> is present, it
// converts the first questionnaire into a Claude-native AskUserQuestion tool call;
// otherwise it renders questionnaires as clean Markdown.
// Fenced code blocks are preserved untouched.
func CleanGeminiWebTags(text string, hasAskUserTool bool) (string, *models.OpenAIToolCall) {
	if text == "" {
		return text, nil
	}

	var askCall *models.OpenAIToolCall
	var out strings.Builder

	// Preserve fenced code blocks (``` ... ```) so JSX/XML examples inside code are never stripped.
	pos := 0
	n := len(text)
	for pos < n {
		fenceStart := findCodeFenceOpen(text, pos)
		if fenceStart == -1 {
			cleaned, ac := cleanGeminiTagsSegment(text[pos:], hasAskUserTool && askCall == nil)
			if ac != nil && askCall == nil {
				askCall = ac
			}
			out.WriteString(cleaned)
			break
		}
		if fenceStart > pos {
			cleaned, ac := cleanGeminiTagsSegment(text[pos:fenceStart], hasAskUserTool && askCall == nil)
			if ac != nil && askCall == nil {
				askCall = ac
			}
			out.WriteString(cleaned)
		}
		fenceEnd := findCodeFenceClose(text, fenceStart)
		out.WriteString(text[fenceStart:fenceEnd])
		pos = fenceEnd
	}

	res := reMultiBlank.ReplaceAllString(out.String(), "\n\n")
	return strings.TrimSpace(res), askCall
}

func findCodeFenceOpen(s string, from int) int {
	i := from
	for i < len(s) {
		idx := strings.Index(s[i:], "```")
		if idx == -1 {
			return -1
		}
		abs := i + idx
		// Only treat ``` at the start of a line (with optional spaces/tabs) as a code fence.
		lineStart := strings.LastIndexByte(s[:abs], '\n') + 1
		if strings.TrimSpace(s[lineStart:abs]) == "" {
			return abs
		}
		i = abs + 3
	}
	return -1
}

func findCodeFenceClose(s string, fenceStart int) int {
	nl := strings.IndexByte(s[fenceStart:], '\n')
	if nl == -1 {
		return len(s)
	}
	i := fenceStart + nl + 1
	for i < len(s) {
		idx := strings.Index(s[i:], "```")
		if idx == -1 {
			return len(s)
		}
		abs := i + idx
		lineStart := strings.LastIndexByte(s[:abs], '\n') + 1
		if strings.TrimSpace(s[lineStart:abs]) == "" {
			end := abs + 3
			for end < len(s) && (s[end] == ' ' || s[end] == '\t' || s[end] == '\r') {
				end++
			}
			if end < len(s) && s[end] == '\n' {
				end++
			}
			return end
		}
		i = abs + 3
	}
	return len(s)
}

func cleanGeminiTagsSegment(s string, allowAsk bool) (string, *models.OpenAIToolCall) {
	var out strings.Builder
	var askCall *models.OpenAIToolCall

	pos := 0
	n := len(s)
	for pos < n {
		rel := strings.IndexByte(s[pos:], '<')
		if rel == -1 {
			out.WriteString(s[pos:])
			break
		}
		tagStart := pos + rel
		out.WriteString(s[pos:tagStart])

		rem := s[tagStart:]
		tagName, matched := matchGeminiTagStart(rem)
		if !matched {
			out.WriteByte('<')
			pos = tagStart + 1
			continue
		}

		openEnd, selfClosing, completeOpen := scanOpenTagEnd(rem)
		if !completeOpen {
			// Unclosed truncated opening tag at EOF: drop only if it's clearly a Gemini tag.
			if tagName == "image" && !containsImageAgentTag(rem) {
				out.WriteString(rem)
			}
			pos = n
			break
		}

		if selfClosing {
			rawTag := rem[:openEnd+1]
			if tagName == "image" && !containsImageAgentTag(rawTag) {
				out.WriteString(rawTag)
			}
			pos = tagStart + openEnd + 1
			continue
		}

		// Container tag <Tag ...>...</Tag> (with nesting support).
		if tagName == "image" && !containsImageAgentTag(rem[:openEnd+1]) {
			// Not an image_agent_tag_ element; keep opening tag and continue.
			out.WriteString(rem[:openEnd+1])
			pos = tagStart + openEnd + 1
			continue
		}

		closeEnd, foundClose := scanMatchingCloseTag(rem, openEnd+1, tagName)
		if !foundClose {
			// Unclosed container tag at EOF: strip cleanly instead of leaking partial XML.
			pos = n
			break
		}

		rawTag := rem[:closeEnd]
		if tagName == "questionnaire" {
			rendered, ac := renderOrConvertQuestionnaire(rawTag, allowAsk && askCall == nil)
			if ac != nil && askCall == nil {
				askCall = ac
			}
			out.WriteString(rendered)
		}
		pos = tagStart + closeEnd
	}

	return out.String(), askCall
}

func renderOrConvertQuestionnaire(rawBlock string, allowAsk bool) (string, *models.OpenAIToolCall) {
	var q xmlQuestionnaire
	if err := xml.Unmarshal([]byte(rawBlock), &q); err == nil && len(q.Steps) > 0 {
		if allowAsk {
			if tc := questionnaireToAskUserTool(q); tc != nil {
				return "", tc
			}
		}
		return questionnaireToMarkdown(q), nil
	}
	return stripXMLTags(rawBlock), nil
}

func containsImageAgentTag(s string) bool {
	return strings.Contains(strings.ToLower(s), "image_agent_tag_")
}

// matchGeminiTagStart checks whether s (starting with '<') begins with one of the
// Gemini Web UI tag names followed by a tag boundary ('>', '/', or whitespace).
func matchGeminiTagStart(s string) (string, bool) {
	if len(s) < 2 || s[0] != '<' {
		return "", false
	}
	lower := strings.ToLower(s[1:])
	for _, name := range geminiWebTagNames {
		if strings.HasPrefix(lower, name) {
			if len(lower) > len(name) && isTagBoundaryByte(lower[len(name)]) {
				return name, true
			}
		}
	}
	return "", false
}

// isGeminiTagPrefix reports whether s (starting with '<') could still become a
// Gemini Web UI tag as more streaming bytes arrive.
func isGeminiTagPrefix(s string) bool {
	if s == "<" {
		return true
	}
	if len(s) < 2 || s[0] != '<' {
		return false
	}
	lower := strings.ToLower(s[1:])
	for _, name := range geminiWebTagNames {
		if strings.HasPrefix(name, lower) {
			return true
		}
	}
	return false
}

func isTagBoundaryByte(b byte) bool {
	return b == '>' || b == '/' || b == ' ' || b == '\t' || b == '\r' || b == '\n'
}

// scanOpenTagEnd scans from '<' at index 0 of s to the closing '>' of the opening tag,
// respecting quoted attribute values ('...' and "...").
func scanOpenTagEnd(s string) (endIdx int, selfClosing bool, complete bool) {
	var quote byte
	for i := 1; i < len(s); i++ {
		ch := s[i]
		if quote != 0 {
			if ch == quote {
				quote = 0
			}
			continue
		}
		if ch == '"' || ch == '\'' {
			quote = ch
			continue
		}
		if ch == '>' {
			// Check if immediately preceded by '/' (ignoring nothing, XML requires '/>')
			sc := i > 1 && s[i-1] == '/'
			return i, sc, true
		}
	}
	return -1, false, false
}

// scanMatchingCloseTag finds the end index (exclusive) of the matching </tagName>
// starting after the opening tag at startPos, handling nested same-name tags.
func scanMatchingCloseTag(s string, startPos int, tagName string) (int, bool) {
	depth := 1
	i := startPos
	n := len(s)
	for i < n {
		rel := strings.IndexByte(s[i:], '<')
		if rel == -1 {
			return -1, false
		}
		pos := i + rel
		rem := s[pos:]
		if len(rem) >= 2 && rem[1] == '/' {
			// Potential closing tag </tagName>
			if len(rem) > 2+len(tagName) && strings.EqualFold(rem[2:2+len(tagName)], tagName) {
				after := 2 + len(tagName)
				if rem[after] == '>' || isTagBoundaryByte(rem[after]) {
					closeGT := strings.IndexByte(rem[after:], '>')
					if closeGT == -1 {
						return -1, false
					}
					depth--
					end := pos + after + closeGT + 1
					if depth == 0 {
						return end, true
					}
					i = end
					continue
				}
			}
		} else if matchedName, ok := matchGeminiTagStart(rem); ok && matchedName == tagName {
			openEnd, sc, complete := scanOpenTagEnd(rem)
			if !complete {
				return -1, false
			}
			if !sc {
				depth++
			}
			i = pos + openEnd + 1
			continue
		}
		i = pos + 1
	}
	return -1, false
}

// WebTagStreamFilter incrementally strips Gemini Web UI tags (<Questionnaire>,
// <Image src="image_agent_tag_...">, <FollowUp>, <ElicitationsGroup>, <Elicitation>)
// across streaming chunks without emitting partial tag prefixes.
type WebTagStreamFilter struct {
	hasAskUserTool bool
	buf            strings.Builder
	askCall        *models.OpenAIToolCall
}

// NewWebTagStreamFilter constructs a streaming Gemini Web UI tag filter.
func NewWebTagStreamFilter(hasAskUserTool bool) *WebTagStreamFilter {
	return &WebTagStreamFilter{hasAskUserTool: hasAskUserTool}
}

// Feed consumes the next streamed text delta and returns the safe cleaned text
// ready to emit downstream immediately.
func (f *WebTagStreamFilter) Feed(delta string) string {
	if delta == "" {
		return ""
	}
	f.buf.WriteString(delta)
	s := f.buf.String()

	var out strings.Builder
	pos := 0
	n := len(s)
	for pos < n {
		rel := strings.IndexByte(s[pos:], '<')
		if rel == -1 {
			out.WriteString(s[pos:])
			pos = n
			break
		}
		tagStart := pos + rel
		out.WriteString(s[pos:tagStart])
		rem := s[tagStart:]

		if isGeminiTagPrefix(rem) {
			// Wait for more bytes to know whether this is a Gemini tag or normal text.
			pos = tagStart
			break
		}

		tagName, matched := matchGeminiTagStart(rem)
		if !matched {
			out.WriteByte('<')
			pos = tagStart + 1
			continue
		}

		openEnd, selfClosing, completeOpen := scanOpenTagEnd(rem)
		if !completeOpen {
			pos = tagStart
			break
		}

		if selfClosing {
			rawTag := rem[:openEnd+1]
			if tagName == "image" && !containsImageAgentTag(rawTag) {
				out.WriteString(rawTag)
			}
			pos = tagStart + openEnd + 1
			continue
		}

		if tagName == "image" && !containsImageAgentTag(rem[:openEnd+1]) {
			out.WriteString(rem[:openEnd+1])
			pos = tagStart + openEnd + 1
			continue
		}

		closeEnd, foundClose := scanMatchingCloseTag(rem, openEnd+1, tagName)
		if !foundClose {
			pos = tagStart
			break
		}

		rawTag := rem[:closeEnd]
		if tagName == "questionnaire" {
			rendered, ac := renderOrConvertQuestionnaire(rawTag, f.hasAskUserTool && f.askCall == nil)
			if ac != nil && f.askCall == nil {
				f.askCall = ac
			}
			out.WriteString(rendered)
		}
		pos = tagStart + closeEnd
	}

	f.buf.Reset()
	if pos < n {
		f.buf.WriteString(s[pos:])
	}
	return out.String()
}

// Flush finalizes the stream, stripping any unclosed trailing Gemini Web tag or
// emitting safe buffered characters and returning any extracted AskUserQuestion call.
func (f *WebTagStreamFilter) Flush() (string, *models.OpenAIToolCall) {
	rem := f.buf.String()
	f.buf.Reset()
	if rem == "" {
		return "", f.askCall
	}
	if _, matched := matchGeminiTagStart(rem); matched {
		cleaned, ac := cleanGeminiTagsSegment(rem, f.hasAskUserTool && f.askCall == nil)
		if ac != nil && f.askCall == nil {
			f.askCall = ac
		}
		return cleaned, f.askCall
	}
	return rem, f.askCall
}

func questionnaireToAskUserTool(q xmlQuestionnaire) *models.OpenAIToolCall {
	var questions []map[string]any
	for i, step := range q.Steps {
		if len(questions) >= 4 {
			break
		}
		title := strings.TrimSpace(step.Title)
		if title == "" {
			continue
		}
		var opts []map[string]any
		for _, o := range step.Options {
			lbl := strings.TrimSpace(o.Label)
			if lbl == "" {
				continue
			}
			opts = append(opts, map[string]any{
				"label":       lbl,
				"description": "",
			})
			if len(opts) >= 4 {
				break
			}
		}
		if len(opts) < 2 {
			continue
		}
		multi := strings.EqualFold(strings.TrimSpace(step.SelectionType), "multiple") ||
			strings.EqualFold(strings.TrimSpace(step.SelectionType), "multi")
		header := fmt.Sprintf("Step %d", i+1)
		qObj := map[string]any{
			"question":    title,
			"header":      header,
			"options":     opts,
			"multiSelect": multi,
		}
		questions = append(questions, qObj)
	}
	if len(questions) == 0 {
		return nil
	}
	payload := map[string]any{"questions": questions}
	raw, err := json.Marshal(payload)
	if err != nil {
		return nil
	}
	return &models.OpenAIToolCall{
		ID:   "call_" + RandHex(12),
		Type: "function",
		Function: models.OpenAIToolCallFunction{
			Name:      "AskUserQuestion",
			Arguments: string(raw),
		},
	}
}

func questionnaireToMarkdown(q xmlQuestionnaire) string {
	var b strings.Builder
	for i, step := range q.Steps {
		title := strings.TrimSpace(step.Title)
		if title == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteString("\n\n")
		}
		fmt.Fprintf(&b, "%d. **%s**", i+1, title)
		if sub := strings.TrimSpace(step.Subtitle); sub != "" {
			fmt.Fprintf(&b, " (%s)", sub)
		}
		for _, o := range step.Options {
			if lbl := strings.TrimSpace(o.Label); lbl != "" {
				fmt.Fprintf(&b, "\n   - %s", lbl)
			}
		}
		if step.CustomInput != nil {
			if ph := strings.TrimSpace(step.CustomInput.Placeholder); ph != "" {
				fmt.Fprintf(&b, "\n   - *%s*", ph)
			}
		}
	}
	return b.String()
}

var reAnyXMLTag = regexp.MustCompile(`<[^>]+>`)

func stripXMLTags(s string) string {
	return strings.TrimSpace(reAnyXMLTag.ReplaceAllString(s, ""))
}
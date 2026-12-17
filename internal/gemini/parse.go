package gemini

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

var (
	reCodeExec    = regexp.MustCompile(`(?s)\x60\x60\x60(?:python|javascript|text)\?code_(?:reference|stdout)&code_event_index=\d+\n.*?\x60\x60\x60\n?`)
	reCardContent = regexp.MustCompile(`http://googleusercontent\.com/card_content/\d+\n?`)
	reBardError   = regexp.MustCompile(`BardErrorInfo\s*\[(-?\d+)\]`)
)

func CleanText(text string, strip bool) string {
	text = reCodeExec.ReplaceAllString(text, "")
	text = reCardContent.ReplaceAllString(text, "")
	if strip {
		return strings.TrimSpace(text)
	}
	return text
}

type SessionMeta struct {
	CID  string
	RID  string
	RCID string
}

func (m SessionMeta) IsZero() bool {
	return m.CID == "" && m.RID == "" && m.RCID == ""
}

func ExtractTextsFromLine(line string) []string {
	texts, _ := ExtractLineResult(line)
	return texts
}

func ExtractLineResult(line string) ([]string, SessionMeta) {
	texts, meta, _ := extractLineResult(line)
	return texts, meta
}

func extractLineResult(line string) ([]string, SessionMeta, error) {
	var meta SessionMeta
	if !strings.Contains(line, `"wrb.fr"`) {
		return nil, meta, nil
	}

	var arr []any
	if err := json.Unmarshal([]byte(line), &arr); err != nil || len(arr) == 0 {
		return nil, meta, nil
	}

	var texts []string
	var frameErr error

	for _, elem := range arr {
		elemList, ok := elem.([]any)
		if !ok || len(elemList) < 3 {
			continue
		}
		tag, _ := elemList[0].(string)
		if tag != "wrb.fr" {
			continue
		}

		innerStr, ok := elemList[2].(string)
		if !ok || innerStr == "" {
			if len(elemList) > 5 && elemList[5] != nil && frameErr == nil {
				frameErr = fmt.Errorf("gemini upstream error frame: %v", elemList[5])
			}
			continue
		}

		var inner []any
		if err := json.Unmarshal([]byte(innerStr), &inner); err != nil {
			continue
		}

		if len(inner) > 1 {
			if ids, ok := inner[1].([]any); ok && len(ids) >= 2 {
				if cid, _ := ids[0].(string); cid != "" {
					meta.CID = cid
				}
				if rid, _ := ids[1].(string); rid != "" {
					meta.RID = rid
				}
			}
		}

		if len(inner) <= 4 || inner[4] == nil {
			continue
		}

		parts, ok := inner[4].([]any)
		if !ok {
			continue
		}

		for _, part := range parts {
			partList, ok := part.([]any)
			if !ok {
				continue
			}
			if meta.RCID == "" && len(partList) > 0 {
				meta.RCID, _ = partList[0].(string)
			}
			if len(partList) > 1 && partList[1] != nil {
				tList, ok := partList[1].([]any)
				if ok {
					for _, t := range tList {
						if str, ok := t.(string); ok && str != "" {
							texts = append(texts, str)
						}
					}
				}
			}
		}
	}

	if len(texts) == 0 && frameErr != nil {
		return nil, meta, frameErr
	}
	return texts, meta, nil
}

func IsBardError(raw string) (string, bool) {
	match := reBardError.FindStringSubmatch(raw)
	if len(match) > 1 {
		return match[1], true
	}
	return "", false
}

func ExtractResponseText(raw string) (string, error) {
	text, _, err := ExtractResponseWithMeta(raw)
	return text, err
}

func ExtractResponseWithMeta(raw string) (string, SessionMeta, error) {
	if code, ok := IsBardError(raw); ok {
		return "", SessionMeta{}, fmt.Errorf("gemini upstream rejected request: BardErrorInfo [%s]", code)
	}

	var lastText string
	var meta SessionMeta
	var firstFrameErr error
	lines := strings.Split(raw, "\n")
	for _, line := range lines {
		texts, lineMeta, frameErr := extractLineResult(line)
		if frameErr != nil && firstFrameErr == nil {
			firstFrameErr = frameErr
		}
		if lineMeta.CID != "" {
			meta.CID = lineMeta.CID
		}
		if lineMeta.RID != "" {
			meta.RID = lineMeta.RID
		}
		if lineMeta.RCID != "" {
			meta.RCID = lineMeta.RCID
		}
		for _, t := range texts {
			if len(t) > len(lastText) {
				lastText = t
			}
		}
	}

	cleaned := CleanText(lastText, true)
	if cleaned == "" {
		if firstFrameErr != nil {
			return "", meta, firstFrameErr
		}
		return "", meta, fmt.Errorf("gemini upstream returned empty response")
	}

	return cleaned, meta, nil
}
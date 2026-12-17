package format

import (
	"encoding/json"
	"encoding/xml"
	"fmt"
	"regexp"
	"strings"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

var (
	reQuestionnaire = regexp.MustCompile(`(?is)<Questionnaire\b[^>]*>.*?</Questionnaire>`)
	reImageAgentTag = regexp.MustCompile(`(?is)<Image\b[^>]*image_agent_tag_[^>]*/>|<Image\b[^>]*image_agent_tag_[^>]*>.*?</Image>`)
	reFollowUpTag   = regexp.MustCompile(`(?is)<FollowUp\b[^>]*/>|<FollowUp\b[^>]*>.*?</FollowUp>`)
	reElicitations  = regexp.MustCompile(`(?is)<ElicitationsGroup\b[^>]*>.*?</ElicitationsGroup>|<Elicitation\b[^>]*/>|<Elicitation\b[^>]*>.*?</Elicitation>`)
	reMultiBlank    = regexp.MustCompile(`\n{3,}`)
)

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
// <Image src="image_agent_tag_...">, <FollowUp>) from model replies.
// When hasAskUserTool is true and a valid <Questionnaire> is present, it
// converts the questionnaire into a Claude-native AskUserQuestion tool call;
// otherwise it renders the questionnaire as clean Markdown.
func CleanGeminiWebTags(text string, hasAskUserTool bool) (string, *models.OpenAIToolCall) {
	if text == "" {
		return text, nil
	}

	var askCall *models.OpenAIToolCall

	if loc := reQuestionnaire.FindStringIndex(text); loc != nil {
		rawBlock := text[loc[0]:loc[1]]
		var q xmlQuestionnaire
		if err := xml.Unmarshal([]byte(rawBlock), &q); err == nil && len(q.Steps) > 0 {
			if hasAskUserTool {
				if tc := questionnaireToAskUserTool(q); tc != nil {
					askCall = tc
					text = text[:loc[0]] + text[loc[1]:]
				} else {
					text = text[:loc[0]] + questionnaireToMarkdown(q) + text[loc[1]:]
				}
			} else {
				text = text[:loc[0]] + questionnaireToMarkdown(q) + text[loc[1]:]
			}
		} else {
			// Malformed XML fallback: strip tags cleanly rather than leaking raw markup.
			text = text[:loc[0]] + stripXMLTags(rawBlock) + text[loc[1]:]
		}
	}

	text = reImageAgentTag.ReplaceAllString(text, "")
	text = reFollowUpTag.ReplaceAllString(text, "")
	text = reElicitations.ReplaceAllString(text, "")
	text = reMultiBlank.ReplaceAllString(text, "\n\n")
	return strings.TrimSpace(text), askCall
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

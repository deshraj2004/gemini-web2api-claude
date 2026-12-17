package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/aistudio"
	"github.com/ikhsan3adi/gemini-web2api/internal/format"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

const sseKeepAliveInterval = 12 * time.Second

type preparedAnthropicRequest struct {
	chatReq   models.OpenAIChatRequest
	resolved  models.Resolved
	estTokens int
	effort    string
}

func anthropicResponseModel(reqModel, resolvedName string) string {
	if reqModel != "" {
		return reqModel
	}
	return resolvedName
}

func writeAnthropicError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    errType,
			"message": msg,
		},
	})
}

func hasAskUserTool(tools []models.OpenAITool) bool {
	for _, t := range tools {
		name := t.Function.Name
		if name == "" {
			name = t.Name
		}
		if name == "AskUserQuestion" {
			return true
		}
	}
	return false
}

func hasAnyPromptContent(chatReq models.OpenAIChatRequest) bool {
	for _, m := range chatReq.Messages {
		switch v := m.Content.(type) {
		case string:
			if strings.TrimSpace(v) != "" {
				return true
			}
		case []any:
			if len(v) > 0 {
				return true
			}
		}
		if len(m.ToolCalls) > 0 {
			return true
		}
	}
	return false
}

// maybeInjectMermaidHint gently nudges Gemini Web Pro to render requested
// diagrams as Mermaid code blocks instead of stripped <Image> tags.
func maybeInjectMermaidHint(chatReq *models.OpenAIChatRequest) {
	for i := len(chatReq.Messages) - 1; i >= 0; i-- {
		if strings.ToLower(strings.TrimSpace(chatReq.Messages[i].Role)) != "user" {
			continue
		}
		txt, ok := chatReq.Messages[i].Content.(string)
		if !ok || strings.TrimSpace(txt) == "" {
			return
		}
		lower := strings.ToLower(txt)
		if strings.Contains(lower, "mermaid") || strings.Contains(lower, "svg") {
			return
		}
		if strings.Contains(lower, "diagram") || strings.Contains(lower, "flowchart") ||
			strings.Contains(lower, "डायग्राम") || strings.Contains(lower, "फ्लोचार्ट") {
			chatReq.Messages[i].Content = txt + "\n\n[Formatting note: Render the diagram using a ```mermaid code block instead of an image tag.]"
		}
		return
	}
}

func (a *App) prepareAnthropicRequest(r *http.Request, quiet bool) (*preparedAnthropicRequest, int, string, string) {
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil || len(bodyBytes) == 0 {
		return nil, http.StatusBadRequest, "invalid_request_error", "invalid JSON"
	}

	var raw map[string]any
	if err := json.Unmarshal(bodyBytes, &raw); err != nil {
		return nil, http.StatusBadRequest, "invalid_request_error", "invalid JSON"
	}

	chatReq, err := format.AnthropicToChatRequest(raw)
	if err != nil {
		return nil, http.StatusBadRequest, "invalid_request_error", err.Error()
	}

	modelStr := chatReq.Model
	if modelStr == "" {
		modelStr = a.Cfg.DefaultModel
	}

	resolved, err := a.resolveModelQuiet(modelStr)
	if err != nil {
		return nil, http.StatusBadRequest, "invalid_request_error", err.Error()
	}

	effortLabel := ""
	if !strings.Contains(modelStr, "@think=") {
		if thinkVal, eff, ok := format.ExtractAnthropicThinkOverride(raw); ok {
			resolved.Think = thinkVal
			effortLabel = eff
		}
	}

	willUseAIStudio := a.AIStudio != nil && a.AIStudio.Enabled() && aistudio.IsHaikuModel(modelStr)
	if !quiet && a.Logf != nil && !willUseAIStudio {
		mapped := a.mapModelName(modelStr)
		if mapped != modelStr || effortLabel != "" {
			if effortLabel != "" {
				a.Logf("Model mapped: %s (effort=%s) -> %s (mode=%d, think=%d, fallback=%v)",
					modelStr, effortLabel, resolved.Name, resolved.Mode, resolved.Think, resolved.Fallback)
			} else {
				a.Logf("Model mapped: %s -> %s (mode=%d, think=%d, fallback=%v)",
					modelStr, resolved.Name, resolved.Mode, resolved.Think, resolved.Fallback)
			}
		}
	}

	if !hasAnyPromptContent(chatReq) {
		return nil, http.StatusBadRequest, "invalid_request_error", "empty prompt"
	}

	estTokens := len(bodyBytes) / 4
	if estTokens < 1 {
		estTokens = 1
	}

	return &preparedAnthropicRequest{
		chatReq:   chatReq,
		resolved:  resolved,
		estTokens: estTokens,
		effort:    effortLabel,
	}, 0, "", ""
}

// handleCountTokens returns a lightweight character-based estimate for
// /v1/messages/count_tokens without building full prompts or spamming logs.
func (a *App) handleCountTokens(w http.ResponseWriter, r *http.Request) {
	prep, status, errType, errMsg := a.prepareAnthropicRequest(r, true)
	if prep == nil {
		writeAnthropicError(w, status, errType, errMsg)
		return
	}
	setModelHeaders(w, prep.resolved)
	writeJSON(w, http.StatusOK, map[string]any{
		"input_tokens": prep.estTokens,
	})
}

func hasMultimodalAttachment(chatReq models.OpenAIChatRequest) bool {
	for _, m := range chatReq.Messages {
		arr, ok := m.Content.([]any)
		if !ok {
			continue
		}
		for _, item := range arr {
			obj, ok := item.(map[string]any)
			if !ok {
				continue
			}
			t, _ := obj["type"].(string)
			if t == "image" || t == "image_url" || t == "document" {
				return true
			}
		}
	}
	return false
}

func (a *App) handleMessagesAIStudio(w http.ResponseWriter, r *http.Request, msgID, respModel string, prep *preparedAnthropicRequest) bool {
	return a.handleMessagesAIStudioWithSSEState(w, r, msgID, respModel, prep, false)
}

func (a *App) handleMessagesAIStudioWithSSEState(w http.ResponseWriter, r *http.Request, msgID, respModel string, prep *preparedAnthropicRequest, sseAlreadyStarted bool) bool {
	if prep.chatReq.Stream {
		var (
			started    bool
			totalChars int
		)
		res, err := a.AIStudio.Generate(r.Context(), prep.chatReq, func(delta string) error {
			if !started {
				if !sseAlreadyStarted {
					if !startSSE(w) {
						return errors.New("client disconnected")
					}
				}
				started = true
				emitAnthropicMessageStart(w, msgID, respModel, prep.estTokens, 0)
				_ = writeSSEEvent(w, "content_block_start", map[string]any{
					"type":  "content_block_start",
					"index": 0,
					"content_block": map[string]any{
						"type": "text",
						"text": "",
					},
				})
			}
			totalChars += len(delta)
			return writeSSEEvent(w, "content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": 0,
				"delta": map[string]any{
					"type": "text_delta",
					"text": delta,
				},
			})
		})
		if err != nil {
			if !started && a.Cfg.AIStudioFallbackToWeb {
				if a.Logf != nil {
					a.Logf("AI Studio failed (%v), falling back to Gemini Web", err)
				}
				return false
			}
			if started || sseAlreadyStarted {
				_ = writeSSEEvent(w, "error", map[string]any{
					"type": "error",
					"error": map[string]any{
						"type":    "api_error",
						"message": err.Error(),
					},
				})
				return true
			}
			status, errType := mapAIStudioError(err)
			writeAnthropicError(w, status, errType, err.Error())
			return true
		}

		if a.Logf != nil {
			a.Logf("AI Studio routed: %s -> %s (key=#%d, search=%v, tools_stripped=%v)",
				respModel, res.ModelUsed, res.KeyIndex+1, a.Cfg.AIStudioGoogleSearch, a.Cfg.AIStudioStripTools)
		}

		nextIdx := 0
		if started {
			_ = writeSSEEvent(w, "content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": 0,
			})
			nextIdx = 1
		} else {
			if !sseAlreadyStarted {
				if !startSSE(w) {
					return true
				}
			}
			emitAnthropicMessageStart(w, msgID, respModel, maxInt(res.InputTokens, prep.estTokens), 0)
			if len(res.ToolCalls) == 0 {
				_ = writeSSEEvent(w, "content_block_start", map[string]any{
					"type":  "content_block_start",
					"index": 0,
					"content_block": map[string]any{
						"type": "text",
						"text": "",
					},
				})
				_ = writeSSEEvent(w, "content_block_stop", map[string]any{
					"type":  "content_block_stop",
					"index": 0,
				})
				nextIdx = 1
			}
		}
		for _, tc := range res.ToolCalls {
			argsJSON := tc.Function.Arguments
			if strings.TrimSpace(argsJSON) == "" {
				argsJSON = "{}"
			}
			_ = writeSSEEvent(w, "content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": nextIdx,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    tc.ID,
					"name":  tc.Function.Name,
					"input": map[string]any{},
				},
			})
			_ = writeSSEEvent(w, "content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": nextIdx,
				"delta": map[string]any{
					"type":         "input_json_delta",
					"partial_json": argsJSON,
				},
			})
			_ = writeSSEEvent(w, "content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": nextIdx,
			})
			nextIdx++
		}
		outTok := res.OutputTokens
		if outTok <= 0 {
			outTok = maxInt(1, totalChars/4)
		}
		stopReason := res.StopReason
		if stopReason == "" {
			stopReason = "end_turn"
		}
		emitAnthropicMessageEnd(w, stopReason, outTok)
		return true
	}

	res, err := a.AIStudio.Generate(r.Context(), prep.chatReq, nil)
	if err != nil {
		if a.Cfg.AIStudioFallbackToWeb {
			if a.Logf != nil {
				a.Logf("AI Studio failed (%v), falling back to Gemini Web", err)
			}
			return false
		}
		status, errType := mapAIStudioError(err)
		writeAnthropicError(w, status, errType, err.Error())
		return true
	}

	if a.Logf != nil {
		a.Logf("AI Studio routed: %s -> %s (key=#%d, search=%v, tools_stripped=%v)",
			respModel, res.ModelUsed, res.KeyIndex+1, a.Cfg.AIStudioGoogleSearch, a.Cfg.AIStudioStripTools)
	}

	inTok := res.InputTokens
	if inTok <= 0 {
		inTok = prep.estTokens
	}
	outTok := res.OutputTokens
	if outTok <= 0 {
		outTok = maxInt(1, len(res.Text)/4)
	}

	contentBlocks, _ := buildAnthropicContentBlocks(res.Text, res.ToolCalls)
	stopReason := res.StopReason
	if stopReason == "" {
		stopReason = "end_turn"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":            msgID,
		"type":          "message",
		"role":          "assistant",
		"model":         respModel,
		"content":       contentBlocks,
		"stop_reason":   stopReason,
		"stop_sequence": nil,
		"usage": map[string]any{
			"input_tokens":  inTok,
			"output_tokens": outTok,
		},
	})
	return true
}

func mapAIStudioError(err error) (int, string) {
	var apiErr *aistudio.APIError
	if errors.As(err, &apiErr) {
		switch apiErr.StatusCode {
		case http.StatusTooManyRequests:
			return http.StatusTooManyRequests, "rate_limit_error"
		case http.StatusUnauthorized, http.StatusForbidden:
			return http.StatusUnauthorized, "authentication_error"
		case http.StatusBadRequest:
			return http.StatusBadRequest, "invalid_request_error"
		case http.StatusServiceUnavailable:
			return 529, "overloaded_error"
		}
	}
	return http.StatusBadGateway, "api_error"
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func (a *App) handleMessages(w http.ResponseWriter, r *http.Request) {
	prep, status, errType, errMsg := a.prepareAnthropicRequest(r, false)
	if prep == nil {
		writeAnthropicError(w, status, errType, errMsg)
		return
	}

	msgID := fmt.Sprintf("msg_%s", format.RandHex(12))
	inputTokens := prep.estTokens
	respModel := anthropicResponseModel(prep.chatReq.Model, prep.resolved.Name)

	// Route Claude Haiku exclusively to Google AI Studio when configured.
	if a.AIStudio != nil && a.AIStudio.Enabled() && aistudio.IsHaikuModel(prep.chatReq.Model) {
		if a.handleMessagesAIStudio(w, r, msgID, respModel, prep) {
			return
		}
	}

	setModelHeaders(w, prep.resolved)
	maybeInjectMermaidHint(&prep.chatReq)

	strChoice, isStr := prep.chatReq.ToolChoice.(string)
	isToolNone := isStr && strChoice == "none"

	if prep.chatReq.Stream && (len(prep.chatReq.Tools) == 0 || isToolNone) {
		a.streamAnthropicLive(w, r, msgID, respModel, prep.resolved, prep.chatReq, inputTokens)
		return
	}

	var (
		text       string
		plan       *SessionPlan
		genErr     error
		sseStarted bool
	)

	if prep.chatReq.Stream {
		// Start SSE immediately and send periodic keep-alive pings while Gemini
		// generates the buffered tool response so clients never hang or timeout.
		sseStarted = startSSE(w)
		type genResult struct {
			text string
			plan *SessionPlan
			err  error
		}
		done := make(chan genResult, 1)
		go func() {
			t, p, e := a.generateWithSession(w, r, prep.resolved, prep.chatReq)
			done <- genResult{text: t, plan: p, err: e}
		}()

		ticker := time.NewTicker(sseKeepAliveInterval)
		defer ticker.Stop()
	waitLoop:
		for {
			select {
			case res := <-done:
				text, plan, genErr = res.text, res.plan, res.err
				break waitLoop
			case <-ticker.C:
				if sseStarted {
					_ = writeSSEEvent(w, "ping", map[string]any{"type": "ping"})
				}
			case <-r.Context().Done():
				return
			}
		}
	} else {
		text, plan, genErr = a.generateWithSession(w, r, prep.resolved, prep.chatReq)
	}

	if genErr != nil {
		if a.Logf != nil {
			a.Logf("Messages upstream error (model=%s, sse=%v): %v", respModel, sseStarted, genErr)
		}
		// Auto-recover multimodal (image/PDF) failures on Gemini Web via AI Studio native inlineData.
		if hasMultimodalAttachment(prep.chatReq) && a.AIStudio != nil && a.AIStudio.Enabled() {
			if a.Logf != nil {
				a.Logf("Multimodal fallback: routing %s attachment via AI Studio inlineData", respModel)
			}
			if a.handleMessagesAIStudioWithSSEState(w, r, msgID, respModel, prep, sseStarted) {
				return
			}
		}
		if sseStarted {
			_ = writeSSEEvent(w, "error", map[string]any{
				"type": "error",
				"error": map[string]any{
					"type":    "api_error",
					"message": genErr.Error(),
				},
			})
			return
		}
		if isSessionValidationError(genErr) {
			writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", genErr.Error())
		} else {
			writeAnthropicError(w, http.StatusBadGateway, "api_error", fmt.Sprintf("upstream error: %v", genErr))
		}
		return
	}

	cacheReadTokens := 0
	if plan != nil && plan.PromptTokens > 0 {
		if !plan.Meta.IsZero() && prep.estTokens > plan.PromptTokens {
			cacheReadTokens = prep.estTokens - plan.PromptTokens
		}
		inputTokens = plan.PromptTokens
	}

	var toolCalls []models.OpenAIToolCall
	if len(prep.chatReq.Tools) > 0 && text != "" && !isToolNone {
		text, toolCalls = format.ParseToolCalls(text)
	}

	// Clean Gemini Web UI-only tags (<Questionnaire>, <Image>, <FollowUp>, <ElicitationsGroup>).
	// Convert <Questionnaire> to Claude's native AskUserQuestion tool when available.
	allowAskBridge := !isToolNone && len(toolCalls) == 0 && hasAskUserTool(prep.chatReq.Tools)
	if text != "" {
		cleaned, askCall := format.CleanGeminiWebTags(text, allowAskBridge)
		text = cleaned
		if askCall != nil {
			toolCalls = append(toolCalls, *askCall)
		}
	}

	contentBlocks, rawToolArgs := buildAnthropicContentBlocks(text, toolCalls)
	stopReason := "end_turn"
	if len(toolCalls) > 0 {
		stopReason = "tool_use"
	}
	outputTokens := estimateAnthropicOutputTokens(text, rawToolArgs)

	if prep.chatReq.Stream {
		streamAnthropicBlocks(w, sseStarted, msgID, respModel, contentBlocks, rawToolArgs, stopReason, inputTokens, cacheReadTokens, outputTokens)
		return
	}

	usage := map[string]any{
		"input_tokens":  inputTokens,
		"output_tokens": outputTokens,
	}
	if cacheReadTokens > 0 {
		usage["cache_read_input_tokens"] = cacheReadTokens
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"id":            msgID,
		"type":          "message",
		"role":          "assistant",
		"model":         respModel,
		"content":       contentBlocks,
		"stop_reason":   stopReason,
		"stop_sequence": nil,
		"usage":         usage,
	})
}

func buildAnthropicContentBlocks(text string, toolCalls []models.OpenAIToolCall) ([]map[string]any, []string) {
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
		if argsStr == "" {
			argsStr = "{}"
		}
		inputObj := map[string]any{}
		if err := json.Unmarshal([]byte(argsStr), &inputObj); err != nil {
			inputObj = map[string]any{}
		}
		toolID := "toolu_" + format.RandHex(12)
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

func estimateAnthropicOutputTokens(text string, rawArgs []string) int {
	totalChars := len(text)
	for _, a := range rawArgs {
		totalChars += len(a)
	}
	return totalChars / 4
}

func emitAnthropicMessageStart(w http.ResponseWriter, msgID, modelName string, inputTokens, cacheReadTokens int) {
	usage := map[string]any{
		"input_tokens":  inputTokens,
		"output_tokens": 0,
	}
	if cacheReadTokens > 0 {
		usage["cache_read_input_tokens"] = cacheReadTokens
	}
	_ = writeSSEEvent(w, "message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         modelName,
			"content":       []any{},
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage":         usage,
		},
	})
}

func emitAnthropicMessageEnd(w http.ResponseWriter, stopReason string, outputTokens int) {
	_ = writeSSEEvent(w, "message_delta", map[string]any{
		"type": "message_delta",
		"delta": map[string]any{
			"stop_reason":   stopReason,
			"stop_sequence": nil,
		},
		"usage": map[string]any{
			"output_tokens": outputTokens,
		},
	})
	_ = writeSSEEvent(w, "message_stop", map[string]any{
		"type": "message_stop",
	})
}

func (a *App) streamAnthropicLive(w http.ResponseWriter, r *http.Request, msgID, respModel string, resolved models.Resolved, chatReq models.OpenAIChatRequest, inputTokens int) {
	var totalChars int
	_, started, emitErr := a.streamWithSession(
		w, r, resolved, chatReq,
		func(plan *SessionPlan) bool {
			if !startSSE(w) {
				return false
			}
			inTok := inputTokens
			cacheRead := 0
			if plan != nil && plan.PromptTokens > 0 {
				if !plan.Meta.IsZero() && inputTokens > plan.PromptTokens {
					cacheRead = inputTokens - plan.PromptTokens
				}
				inTok = plan.PromptTokens
			}
			emitAnthropicMessageStart(w, msgID, respModel, inTok, cacheRead)
			_ = writeSSEEvent(w, "content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": 0,
				"content_block": map[string]any{
					"type": "text",
					"text": "",
				},
			})
			return true
		},
		func(delta string) error {
			totalChars += len(delta)
			return writeSSEEvent(w, "content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": 0,
				"delta": map[string]any{
					"type": "text_delta",
					"text": delta,
				},
			})
		},
	)

	if emitErr != nil {
		if !started {
			if isSessionValidationError(emitErr) {
				writeAnthropicError(w, http.StatusBadRequest, "invalid_request_error", emitErr.Error())
			} else {
				writeAnthropicError(w, http.StatusBadGateway, "api_error", fmt.Sprintf("upstream error: %v", emitErr))
			}
			return
		}
		a.Logf("Messages stream error: %v", emitErr)
		_ = writeSSEEvent(w, "error", map[string]any{
			"type": "error",
			"error": map[string]any{
				"type":    "api_error",
				"message": emitErr.Error(),
			},
		})
		return
	}

	_ = writeSSEEvent(w, "content_block_stop", map[string]any{
		"type":  "content_block_stop",
		"index": 0,
	})
	emitAnthropicMessageEnd(w, "end_turn", totalChars/4)
}

func streamAnthropicBlocks(w http.ResponseWriter, alreadyStarted bool, msgID, modelName string, blocks []map[string]any, rawArgs []string, stopReason string, inputTokens, cacheReadTokens, outputTokens int) {
	if !alreadyStarted && !startSSE(w) {
		return
	}

	emitAnthropicMessageStart(w, msgID, modelName, inputTokens, cacheReadTokens)

	argIdx := 0
	for idx, blk := range blocks {
		bType, _ := blk["type"].(string)
		switch bType {
		case "text":
			_ = writeSSEEvent(w, "content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": idx,
				"content_block": map[string]any{
					"type": "text",
					"text": "",
				},
			})
			if txt, _ := blk["text"].(string); txt != "" {
				_ = writeSSEEvent(w, "content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": idx,
					"delta": map[string]any{
						"type": "text_delta",
						"text": txt,
					},
				})
			}
			_ = writeSSEEvent(w, "content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": idx,
			})
		case "tool_use":
			_ = writeSSEEvent(w, "content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": idx,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    blk["id"],
					"name":  blk["name"],
					"input": map[string]any{},
				},
			})
			partial := "{}"
			if argIdx < len(rawArgs) {
				partial = rawArgs[argIdx]
				argIdx++
			}
			_ = writeSSEEvent(w, "content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": idx,
				"delta": map[string]any{
					"type":         "input_json_delta",
					"partial_json": partial,
				},
			})
			_ = writeSSEEvent(w, "content_block_stop", map[string]any{
				"type":  "content_block_stop",
				"index": idx,
			})
		}
	}

	emitAnthropicMessageEnd(w, stopReason, outputTokens)
}

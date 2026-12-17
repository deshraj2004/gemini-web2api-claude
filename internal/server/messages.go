package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/aistudio"
	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/format"
	"github.com/ikhsan3adi/gemini-web2api/internal/gemini"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

var sseKeepAliveInterval = 12 * time.Second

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

func writeMappedAnthropicError(w http.ResponseWriter, err error, prefix string) {
	status, errType, retryAfter := mapUpstreamError(err)
	if status == http.StatusTooManyRequests && retryAfter > 0 {
		secs := int(math.Ceil(retryAfter.Seconds()))
		if secs < 1 {
			secs = 1
		}
		w.Header().Set("Retry-After", strconv.Itoa(secs))
	}
	msg := err.Error()
	if prefix != "" && status >= 500 && !strings.HasPrefix(msg, prefix) {
		msg = prefix + msg
	}
	writeAnthropicError(w, status, errType, msg)
}

func writeSSEError(w http.ResponseWriter, err error) {
	_, errType, _ := mapUpstreamError(err)
	_ = writeSSEEvent(w, "error", map[string]any{
		"type": "error",
		"error": map[string]any{
			"type":    errType,
			"message": err.Error(),
		},
	})
}

type sseStreamWriter struct {
	w      http.ResponseWriter
	mu     sync.Mutex
	stopCh chan struct{}
	once   sync.Once
	wg     sync.WaitGroup
}

func newSSEStreamWriter(w http.ResponseWriter) *sseStreamWriter {
	return &sseStreamWriter{
		w:      w,
		stopCh: make(chan struct{}),
	}
}

func (s *sseStreamWriter) WriteEvent(event string, data any) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return writeSSEEvent(s.w, event, data)
}

func (s *sseStreamWriter) StartKeepAlive(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		return
	}
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-s.stopCh:
				return
			case <-ctx.Done():
				return
			case <-ticker.C:
				_ = s.WriteEvent("ping", map[string]any{"type": "ping"})
			}
		}
	}()
}

func (s *sseStreamWriter) StopKeepAlive() {
	s.once.Do(func() {
		close(s.stopCh)
	})
	s.wg.Wait()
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

func isWholeFiniteNumber(v any) (int, bool) {
	f, ok := v.(float64)
	if !ok || math.IsNaN(f) || math.IsInf(f, 0) || math.Trunc(f) != f {
		return 0, false
	}
	return int(f), true
}

func isForcedToolChoice(raw any) bool {
	if raw == nil {
		return false
	}
	if s, ok := raw.(string); ok {
		l := strings.ToLower(strings.TrimSpace(s))
		return l == "any" || l == "required"
	}
	if m, ok := raw.(map[string]any); ok {
		t := strings.ToLower(strings.TrimSpace(fmt.Sprintf("%v", m["type"])))
		return t == "any" || t == "tool"
	}
	return false
}

func validateAnthropicRequest(raw map[string]any, requireMaxTokens bool) (int, string, string) {
	if rawModel, exists := raw["model"]; exists && rawModel != nil {
		if _, ok := rawModel.(string); !ok {
			return http.StatusBadRequest, "invalid_request_error", "model: must be a string"
		}
	}

	if rawStream, exists := raw["stream"]; exists && rawStream != nil {
		if _, ok := rawStream.(bool); !ok {
			return http.StatusBadRequest, "invalid_request_error", "stream: must be a boolean"
		}
	}

	var maxTokens int
	hasMaxTokens := false
	if mtRaw, exists := raw["max_tokens"]; exists && mtRaw != nil {
		mt, ok := isWholeFiniteNumber(mtRaw)
		if !ok || mt <= 0 {
			return http.StatusBadRequest, "invalid_request_error", "max_tokens: must be a positive integer"
		}
		maxTokens = mt
		hasMaxTokens = true
	} else if requireMaxTokens {
		return http.StatusBadRequest, "invalid_request_error", "max_tokens: Field required"
	}

	rawMsgs, ok := raw["messages"].([]any)
	if !ok || len(rawMsgs) == 0 {
		return http.StatusBadRequest, "invalid_request_error", "messages: must be a non-empty array"
	}
	for i, item := range rawMsgs {
		m, ok := item.(map[string]any)
		if !ok {
			return http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("messages[%d]: must be an object", i)
		}
		role, ok := m["role"].(string)
		if !ok || (role != "user" && role != "assistant") {
			return http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("messages[%d].role: must be \"user\" or \"assistant\"", i)
		}
		content, exists := m["content"]
		if !exists || content == nil {
			return http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("messages[%d].content: Field required", i)
		}
		switch content.(type) {
		case string, []any:
		default:
			return http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("messages[%d].content: must be a string or array", i)
		}
	}

	var (
		hasTemp bool
		tempVal float64
	)
	if tempRaw, exists := raw["temperature"]; exists && tempRaw != nil {
		t, ok := tempRaw.(float64)
		if !ok || math.IsNaN(t) || math.IsInf(t, 0) || t < 0 || t > 1 {
			return http.StatusBadRequest, "invalid_request_error", "temperature: must be between 0 and 1"
		}
		hasTemp = true
		tempVal = t
	}

	if topPRaw, exists := raw["top_p"]; exists && topPRaw != nil {
		p, ok := topPRaw.(float64)
		if !ok || math.IsNaN(p) || math.IsInf(p, 0) || p < 0 || p > 1 {
			return http.StatusBadRequest, "invalid_request_error", "top_p: must be between 0 and 1"
		}
	}

	if topKRaw, exists := raw["top_k"]; exists && topKRaw != nil {
		k, ok := isWholeFiniteNumber(topKRaw)
		if !ok || k < 0 {
			return http.StatusBadRequest, "invalid_request_error", "top_k: must be a non-negative integer"
		}
	}

	if tcRaw, exists := raw["tool_choice"]; exists && tcRaw != nil {
		switch tc := tcRaw.(type) {
		case string:
			l := strings.ToLower(strings.TrimSpace(tc))
			if l != "auto" && l != "any" && l != "none" && l != "required" {
				return http.StatusBadRequest, "invalid_request_error", "tool_choice: invalid string value"
			}
		case map[string]any:
			t, _ := tc["type"].(string)
			switch t {
			case "auto", "any", "none":
			case "tool":
				name, _ := tc["name"].(string)
				if strings.TrimSpace(name) == "" {
					return http.StatusBadRequest, "invalid_request_error", "tool_choice.name: required when type is \"tool\""
				}
			default:
				return http.StatusBadRequest, "invalid_request_error", "tool_choice.type: must be auto, any, tool, or none"
			}
		default:
			return http.StatusBadRequest, "invalid_request_error", "tool_choice: invalid type"
		}
	}

	if thRaw, exists := raw["thinking"]; exists && thRaw != nil {
		th, ok := thRaw.(map[string]any)
		if !ok {
			return http.StatusBadRequest, "invalid_request_error", "thinking: must be an object"
		}
		tTypeStr, _ := th["type"].(string)
		tType := strings.ToLower(strings.TrimSpace(tTypeStr))
		switch tType {
		case "disabled":
		case "enabled":
			budget, ok := isWholeFiniteNumber(th["budget_tokens"])
			if !ok || budget < 1024 {
				return http.StatusBadRequest, "invalid_request_error", "thinking.budget_tokens: must be an integer >= 1024"
			}
			if hasMaxTokens && maxTokens <= budget {
				return http.StatusBadRequest, "invalid_request_error", "max_tokens must be greater than thinking.budget_tokens"
			}
			if hasTemp && tempVal != 1.0 {
				return http.StatusBadRequest, "invalid_request_error", "temperature may only be set to 1 when thinking is enabled"
			}
			if isForcedToolChoice(raw["tool_choice"]) {
				return http.StatusBadRequest, "invalid_request_error", "thinking is not compatible with forced tool_choice (any or tool)"
			}
		case "adaptive":
			if hasTemp && tempVal != 1.0 {
				return http.StatusBadRequest, "invalid_request_error", "temperature may only be set to 1 when thinking is enabled"
			}
			if isForcedToolChoice(raw["tool_choice"]) {
				return http.StatusBadRequest, "invalid_request_error", "thinking is not compatible with forced tool_choice (any or tool)"
			}
		default:
			return http.StatusBadRequest, "invalid_request_error", "thinking.type: must be enabled, adaptive, or disabled"
		}
	}

	return 0, "", ""
}

func (a *App) prepareAnthropicRequest(r *http.Request, countTokensOnly bool) (*preparedAnthropicRequest, int, string, string) {
	bodyBytes, err := io.ReadAll(r.Body)
	if err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			return nil, http.StatusRequestEntityTooLarge, "request_too_large", "request body exceeds maximum allowed size"
		}
		return nil, http.StatusBadRequest, "invalid_request_error", "invalid JSON"
	}
	if len(bodyBytes) == 0 {
		return nil, http.StatusBadRequest, "invalid_request_error", "invalid JSON"
	}

	var raw map[string]any
	if err := json.Unmarshal(bodyBytes, &raw); err != nil || raw == nil {
		return nil, http.StatusBadRequest, "invalid_request_error", "invalid JSON"
	}

	if status, errType, errMsg := validateAnthropicRequest(raw, !countTokensOnly); status != 0 {
		return nil, status, errType, errMsg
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

	willUseAIStudio := a.AIStudio != nil && a.AIStudio.Enabled() && aistudio.IsHaikuModel(modelStr) &&
		!(a.Cfg.AIStudioFallbackToWeb && a.AIStudio.AllKeysUnavailable())
	if !countTokensOnly && a.Logf != nil && !willUseAIStudio {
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
			sw         = newSSEStreamWriter(w)
		)
		if sseAlreadyStarted {
			sw.StartKeepAlive(r.Context(), sseKeepAliveInterval)
		}
		defer sw.StopKeepAlive()

		res, err := a.AIStudio.Generate(r.Context(), prep.chatReq, func(delta string) error {
			if !started {
				if !sseAlreadyStarted {
					if !startSSE(w) {
						return errors.New("client disconnected")
					}
					sw.StartKeepAlive(r.Context(), sseKeepAliveInterval)
				}
				started = true
				_ = sw.WriteEvent("message_start", buildAnthropicMessageStartPayload(msgID, respModel, prep.estTokens, 0))
				_ = sw.WriteEvent("content_block_start", map[string]any{
					"type":  "content_block_start",
					"index": 0,
					"content_block": map[string]any{
						"type": "text",
						"text": "",
					},
				})
			}
			totalChars += len(delta)
			return sw.WriteEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": 0,
				"delta": map[string]any{
					"type": "text_delta",
					"text": delta,
				},
			})
		})
		sw.StopKeepAlive()

		if err != nil {
			if !started && !sseAlreadyStarted && a.Cfg.AIStudioFallbackToWeb && aistudio.IsHaikuModel(prep.chatReq.Model) {
				if a.Logf != nil {
					if errors.Is(err, aistudio.ErrAllKeysExhausted) {
						a.Logf("AI Studio all keys exhausted/cooldown (%v), falling back immediately to Gemini Web (%s)", err, prep.resolved.Name)
					} else {
						a.Logf("AI Studio failed (%v), falling back to Gemini Web", err)
					}
				}
				return false
			}
			if started || sseAlreadyStarted {
				_, errType, _ := mapUpstreamError(err)
				_ = sw.WriteEvent("error", map[string]any{
					"type": "error",
					"error": map[string]any{
						"type":    errType,
						"message": err.Error(),
					},
				})
				return true
			}
			writeMappedAnthropicError(w, err, "")
			return true
		}

		if a.Logf != nil {
			a.Logf("AI Studio routed: %s -> %s (key=#%d, search=%v, tools_stripped=%v)",
				respModel, res.ModelUsed, res.KeyIndex+1, a.Cfg.AIStudioGoogleSearch, a.Cfg.AIStudioStripTools)
		}

		nextIdx := 0
		if started {
			_ = sw.WriteEvent("content_block_stop", map[string]any{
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
			_ = sw.WriteEvent("message_start", buildAnthropicMessageStartPayload(msgID, respModel, maxInt(res.InputTokens, prep.estTokens), 0))
			if len(res.ToolCalls) == 0 {
				_ = sw.WriteEvent("content_block_start", map[string]any{
					"type":  "content_block_start",
					"index": 0,
					"content_block": map[string]any{
						"type": "text",
						"text": "",
					},
				})
				_ = sw.WriteEvent("content_block_stop", map[string]any{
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
			toolID := tc.ID
			if !strings.HasPrefix(toolID, "toolu_") {
				toolID = "toolu_" + format.RandHex(12)
			}
			_ = sw.WriteEvent("content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": nextIdx,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    toolID,
					"name":  tc.Function.Name,
					"input": map[string]any{},
				},
			})
			_ = sw.WriteEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": nextIdx,
				"delta": map[string]any{
					"type":         "input_json_delta",
					"partial_json": argsJSON,
				},
			})
			_ = sw.WriteEvent("content_block_stop", map[string]any{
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
		_ = sw.WriteEvent("message_delta", map[string]any{
			"type": "message_delta",
			"delta": map[string]any{
				"stop_reason":   stopReason,
				"stop_sequence": nil,
			},
			"usage": map[string]any{
				"output_tokens": outTok,
			},
		})
		_ = sw.WriteEvent("message_stop", map[string]any{
			"type": "message_stop",
		})
		return true
	}

	res, err := a.AIStudio.Generate(r.Context(), prep.chatReq, nil)
	if err != nil {
		if a.Cfg.AIStudioFallbackToWeb && aistudio.IsHaikuModel(prep.chatReq.Model) {
			if a.Logf != nil {
				if errors.Is(err, aistudio.ErrAllKeysExhausted) {
					a.Logf("AI Studio all keys exhausted/cooldown (%v), falling back immediately to Gemini Web (%s)", err, prep.resolved.Name)
				} else {
					a.Logf("AI Studio failed (%v), falling back to Gemini Web", err)
				}
			}
			return false
		}
		writeMappedAnthropicError(w, err, "")
		return true
	}

	if a.Logf != nil {
		a.Logf("AI Studio routed: %s -> %s (key=#%d, search=%v, tools_stripped=%v)",
			respModel, res.ModelUsed, res.KeyIndex+1, a.Cfg.AIStudioGoogleSearch, a.Cfg.AIStudioStripTools)
	}

	if res.ModelUsed != "" {
		w.Header().Set("X-Resolved-Model", res.ModelUsed)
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

func mapUpstreamError(err error) (int, string, time.Duration) {
	if isSessionValidationError(err) {
		return http.StatusBadRequest, "invalid_request_error", 0
	}
	var apiErr *aistudio.APIError
	if errors.As(err, &apiErr) {
		st, tp := mapHTTPStatusToAnthropic(apiErr.StatusCode)
		return st, tp, apiErr.RetryAfter
	}
	var ue *gemini.UpstreamError
	if errors.As(err, &ue) && ue.Kind == "http" {
		st, tp := mapHTTPStatusToAnthropic(ue.Status)
		return st, tp, 0
	}
	return http.StatusBadGateway, "api_error", 0
}

func mapHTTPStatusToAnthropic(statusCode int) (int, string) {
	switch statusCode {
	case http.StatusBadRequest:
		return http.StatusBadRequest, "invalid_request_error"
	case http.StatusUnauthorized:
		return http.StatusUnauthorized, "authentication_error"
	case http.StatusForbidden:
		return http.StatusForbidden, "permission_error"
	case http.StatusNotFound:
		return http.StatusNotFound, "not_found_error"
	case http.StatusRequestEntityTooLarge:
		return http.StatusRequestEntityTooLarge, "request_too_large"
	case http.StatusTooManyRequests:
		return http.StatusTooManyRequests, "rate_limit_error"
	case http.StatusServiceUnavailable, 529:
		return 529, "overloaded_error"
	default:
		return http.StatusBadGateway, "api_error"
	}
}

func mapAIStudioError(err error) (int, string) {
	status, errType, _ := mapUpstreamError(err)
	return status, errType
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

	if shouldBypassTools(a.Cfg, prep.chatReq) {
		if a.Logf != nil {
			a.Logf("Smart tool bypass: omitted %d tools for plain Q&A turn", len(prep.chatReq.Tools))
		}
		prep.chatReq.Tools = nil
		prep.chatReq.ToolChoice = nil
		prep.chatReq.DisableParallelToolUse = false
	}

	// Route Claude Haiku exclusively to Google AI Studio when configured,
	// unless all AI Studio keys are in cooldown and Gemini Web fallback is enabled.
	if a.AIStudio != nil && a.AIStudio.Enabled() && aistudio.IsHaikuModel(prep.chatReq.Model) {
		if a.Cfg.AIStudioFallbackToWeb && a.AIStudio.AllKeysUnavailable() {
			if a.Logf != nil {
				a.Logf("AI Studio all keys in cooldown/unavailable, falling back immediately to Gemini Web (%s)", prep.resolved.Name)
			}
		} else if a.handleMessagesAIStudio(w, r, msgID, respModel, prep) {
			return
		}
	}

	setModelHeaders(w, prep.resolved)
	maybeInjectMermaidHint(&prep.chatReq)

	strChoice, isStr := prep.chatReq.ToolChoice.(string)
	isToolNone := isStr && strChoice == "none"

	if prep.chatReq.Stream && (len(prep.chatReq.Tools) == 0 || isToolNone) {
		a.streamAnthropicLive(w, r, msgID, respModel, prep, inputTokens)
		return
	}

	var (
		text       string
		plan       *SessionPlan
		newMeta    gemini.SessionMeta
		genErr     error
		sseStarted bool
	)

	if prep.chatReq.Stream {
		// Start SSE immediately and send periodic keep-alive pings while Gemini
		// generates the buffered tool response so clients never hang or timeout.
		sseStarted = startSSE(w)
		type genResult struct {
			text    string
			plan    *SessionPlan
			newMeta gemini.SessionMeta
			err     error
		}
		done := make(chan genResult, 1)
		go func() {
			t, p, m, e := a.generateWithSession(r, prep.resolved, prep.chatReq)
			done <- genResult{text: t, plan: p, newMeta: m, err: e}
		}()

		ticker := time.NewTicker(sseKeepAliveInterval)
		defer ticker.Stop()
	waitLoop:
		for {
			select {
			case res := <-done:
				text, plan, newMeta, genErr = res.text, res.plan, res.newMeta, res.err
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
		text, plan, newMeta, genErr = a.generateWithSession(r, prep.resolved, prep.chatReq)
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
			writeSSEError(w, genErr)
			return
		}
		writeMappedAnthropicError(w, genErr, "upstream error: ")
		return
	}

	if !sseStarted {
		setSessionHeaders(w, plan, newMeta)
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
		toolID := tc.ID
		if !strings.HasPrefix(toolID, "toolu_") {
			toolID = "toolu_" + format.RandHex(12)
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

func estimateAnthropicOutputTokens(text string, rawArgs []string) int {
	totalChars := len(text)
	for _, a := range rawArgs {
		totalChars += len(a)
	}
	return totalChars / 4
}

func buildAnthropicMessageStartPayload(msgID, modelName string, inputTokens, cacheReadTokens int) map[string]any {
	usage := map[string]any{
		"input_tokens":  inputTokens,
		"output_tokens": 0,
	}
	if cacheReadTokens > 0 {
		usage["cache_read_input_tokens"] = cacheReadTokens
	}
	return map[string]any{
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
	}
}

func emitAnthropicMessageStart(w http.ResponseWriter, msgID, modelName string, inputTokens, cacheReadTokens int) {
	_ = writeSSEEvent(w, "message_start", buildAnthropicMessageStartPayload(msgID, modelName, inputTokens, cacheReadTokens))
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

func (a *App) streamAnthropicLive(w http.ResponseWriter, r *http.Request, msgID, respModel string, prep *preparedAnthropicRequest, inputTokens int) {
	var totalChars int
	sw := newSSEStreamWriter(w)
	defer sw.StopKeepAlive()
	tagFilter := format.NewWebTagStreamFilter(false)

	_, started, emitErr := a.streamWithSession(
		w, r, prep.resolved, prep.chatReq,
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
			_ = sw.WriteEvent("message_start", buildAnthropicMessageStartPayload(msgID, respModel, inTok, cacheRead))
			_ = sw.WriteEvent("content_block_start", map[string]any{
				"type":  "content_block_start",
				"index": 0,
				"content_block": map[string]any{
					"type": "text",
					"text": "",
				},
			})
			sw.StartKeepAlive(r.Context(), sseKeepAliveInterval)
			return true
		},
		func(delta string) error {
			clean := tagFilter.Feed(delta)
			if clean == "" {
				return nil
			}
			totalChars += len(clean)
			return sw.WriteEvent("content_block_delta", map[string]any{
				"type":  "content_block_delta",
				"index": 0,
				"delta": map[string]any{
					"type": "text_delta",
					"text": clean,
				},
			})
		},
	)
	sw.StopKeepAlive()

	if emitErr != nil {
		if !started {
			if hasMultimodalAttachment(prep.chatReq) && a.AIStudio != nil && a.AIStudio.Enabled() {
				if a.Logf != nil {
					a.Logf("Multimodal stream fallback: routing %s attachment via AI Studio inlineData (web err: %v)", respModel, emitErr)
				}
				if a.handleMessagesAIStudioWithSSEState(w, r, msgID, respModel, prep, false) {
					return
				}
			}
			writeMappedAnthropicError(w, emitErr, "upstream error: ")
			return
		}
		if a.Logf != nil {
			a.Logf("Messages stream error: %v", emitErr)
		}
		writeSSEError(w, emitErr)
		return
	}

	if tail, _ := tagFilter.Flush(); tail != "" {
		totalChars += len(tail)
		_ = sw.WriteEvent("content_block_delta", map[string]any{
			"type":  "content_block_delta",
			"index": 0,
			"delta": map[string]any{
				"type": "text_delta",
				"text": tail,
			},
		})
	}

	_ = sw.WriteEvent("content_block_stop", map[string]any{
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

var (
	reBypassSystemReminder = regexp.MustCompile(`(?is)<system-reminder\b[^>]*>.*?</system-reminder>`)
	reBypassPathOrURL      = regexp.MustCompile(`(?i)(?:https?://|(?:^|[\s"'(\[])(?:~/|\.{1,2}[\\/]|[a-z]:[\\/]|/(?:users|home|tmp|var|etc|opt|usr|src|app|workspace)/|[a-z0-9_.-]+(?:/[a-z0-9_.-]+)+(?:\.[a-z0-9]{1,8}|/))|[a-z0-9_-]\.(?:go|ts|tsx|js|jsx|mjs|cjs|py|rs|java|kt|c|cc|cpp|h|hpp|cs|rb|php|sh|bash|zsh|ps1|bat|cmd|json|yaml|yml|toml|ini|env|md|txt|sql|html|css|scss|xml|lock|log|csv|pdf|png|jpg|jpeg|webp|svg|wasm|exe|dll|so|dylib)\b)`)
	reBypassActionIntent   = regexp.MustCompile(`(?i)\b(?:read|write|edit|modify|update|patch|create|delete|remove|unlink|rename|move|mkdir|rmdir|chmod|chown|inspect|check|verify|run|exec|execute|build|compile|lint|format|install|uninstall|deploy|commit|push|pull|checkout|merge|rebase|diff|grep|glob|find|search|locate|list|ls|cat|curl|wget|fetch|scrape|browse|click|navigate|screenshot|debug|fix|refactor|implement|scaffold|open|save|look\s+at|bash|shell|terminal|cli|cmd|powershell|command|commands|script|scripts|git|github|mcp|tool|tools|subagent|filesystem|codebase|repository|repo|directory|directories|folder|folders|workspace|localhost|127\.0\.0\.1|go\s+test|go\s+build|npm|pnpm|yarn|pip|cargo|pytest|jest|vitest)\b|\b(?:this|the|my|our|a|new|existing)\s+(?:file|files|code|program|app|project|config|package|module|function|class|test|tests)\b`)
	reBypassBareAction     = regexp.MustCompile(`(?i)^(?:yes|yeah|yep|ok|okay|sure|go\s+ahead|proceed|continue|do\s+it|apply|try\s+again|retry|run\s+it|fix\s+it)[.!?\s]*$`)
)

func shouldBypassTools(cfg config.Config, chatReq models.OpenAIChatRequest) bool {
	if !cfg.SmartToolBypass || len(chatReq.Tools) == 0 {
		return false
	}
	if !isAutoOrEmptyToolChoice(chatReq.ToolChoice) {
		return false
	}
	if hasToolHistoryInMessages(chatReq.Messages) {
		return false
	}
	userText, ok := latestUserTextForIntent(chatReq.Messages)
	if !ok {
		return false
	}
	return isPlainInformationalPrompt(userText)
}

func isAutoOrEmptyToolChoice(raw any) bool {
	if raw == nil {
		return true
	}
	switch v := raw.(type) {
	case string:
		s := strings.ToLower(strings.TrimSpace(v))
		return s == "" || s == "auto"
	case map[string]any:
		t, _ := v["type"].(string)
		s := strings.ToLower(strings.TrimSpace(t))
		return s == "" || s == "auto"
	default:
		return false
	}
}

func hasToolHistoryInMessages(msgs []models.OpenAIMessage) bool {
	for _, m := range msgs {
		if strings.EqualFold(strings.TrimSpace(m.Role), "tool") || m.ToolCallID != "" || len(m.ToolCalls) > 0 {
			return true
		}
		switch cl := m.Content.(type) {
		case []any:
			for _, item := range cl {
				if blk, ok := item.(map[string]any); ok {
					t, _ := blk["type"].(string)
					if t == "tool_use" || t == "tool_result" {
						return true
					}
				}
			}
		case []map[string]any:
			for _, blk := range cl {
				t, _ := blk["type"].(string)
				if t == "tool_use" || t == "tool_result" {
					return true
				}
			}
		}
	}
	return false
}

func latestUserTextForIntent(msgs []models.OpenAIMessage) (string, bool) {
	for i := len(msgs) - 1; i >= 0; i-- {
		if !strings.EqualFold(strings.TrimSpace(msgs[i].Role), "user") {
			continue
		}
		var raw string
		switch c := msgs[i].Content.(type) {
		case string:
			raw = c
		case []any:
			var parts []string
			for _, item := range c {
				switch v := item.(type) {
				case string:
					if v != "" {
						parts = append(parts, v)
					}
				case map[string]any:
					t, _ := v["type"].(string)
					switch t {
					case "text", "input_text", "output_text":
						if txt, _ := v["text"].(string); txt != "" {
							parts = append(parts, txt)
						}
					case "image", "image_url", "input_image", "document":
						return "", false
					}
				}
			}
			raw = strings.Join(parts, "\n")
		case []map[string]any:
			var parts []string
			for _, v := range c {
				t, _ := v["type"].(string)
				switch t {
				case "text", "input_text", "output_text":
					if txt, _ := v["text"].(string); txt != "" {
						parts = append(parts, txt)
					}
				case "image", "image_url", "input_image", "document":
					return "", false
				}
			}
			raw = strings.Join(parts, "\n")
		default:
			return "", false
		}

		cleaned := strings.TrimSpace(reBypassSystemReminder.ReplaceAllString(raw, ""))
		if cleaned == "" {
			return "", false
		}
		return cleaned, true
	}
	return "", false
}

func isPlainInformationalPrompt(text string) bool {
	if len(text) == 0 || len(text) > 1500 {
		return false
	}
	if strings.Contains(text, "```") {
		return false
	}
	if reBypassBareAction.MatchString(text) {
		return false
	}
	if reBypassPathOrURL.MatchString(text) {
		return false
	}
	if reBypassActionIntent.MatchString(text) {
		return false
	}
	return true
}
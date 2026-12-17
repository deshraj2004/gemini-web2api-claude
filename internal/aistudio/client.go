package aistudio

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

const (
	compactSystemInstruction = "You are a fast, concise, and helpful AI assistant. Reply directly in the user's language."

	defaultRateLimitCooldown = 90 * time.Second
	defaultTransientCooldown = 20 * time.Second
	defaultNotFoundCooldown  = 30 * time.Minute
	maxCooldownDuration      = 5 * time.Minute
)

// Result holds the generated output and metadata from Google AI Studio.
type Result struct {
	Text         string
	ToolCalls    []models.OpenAIToolCall
	StopReason   string
	ModelUsed    string
	KeyIndex     int
	InputTokens  int
	OutputTokens int
}

// APIError represents an upstream HTTP failure from Google AI Studio.
type APIError struct {
	StatusCode int
	Message    string
	RetryAfter time.Duration
}

func (e *APIError) Error() string {
	return fmt.Sprintf("AI Studio HTTP %d: %s", e.StatusCode, e.Message)
}

// Client calls the official Google AI Studio (Gemini Developer API) with
// model cascading, multi-key round-robin rotation, per-(key,model) smart
// cooldowns, session-level auto-disable for depleted/invalid keys, and
// full Anthropic <-> Gemini bidirectional protocol translation.
type Client struct {
	cfg        config.Config
	keys       []string
	models     []string
	baseURL    string
	httpClient *http.Client
	logf       func(string, ...any)

	mu            sync.Mutex
	nowFn         func() time.Time
	rrCursor      int
	disabledKeys  map[int]string
	cooldownUntil map[string]time.Time
	thoughtSigs   *thoughtSigCache
}

// NewClient constructs an AI Studio client from Config.
func NewClient(cfg config.Config, logf func(string, ...any)) *Client {
	transport := &http.Transport{}
	if cfg.Proxy != "" {
		if proxyURL, err := url.Parse(cfg.Proxy); err == nil {
			transport.Proxy = http.ProxyURL(proxyURL)
		}
	} else {
		transport.Proxy = http.ProxyFromEnvironment
	}

	timeout := time.Duration(cfg.RequestTimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 120 * time.Second
	}

	baseURL := strings.TrimRight(strings.TrimSpace(cfg.AIStudioBaseURL), "/")
	if baseURL == "" {
		baseURL = "https://generativelanguage.googleapis.com"
	}

	var cleanedModels []string
	for _, m := range cfg.AIStudioHaikuModels {
		m = strings.TrimSpace(m)
		if m != "" {
			cleanedModels = append(cleanedModels, m)
		}
	}

	return &Client{
		cfg:     cfg,
		keys:    cfg.EffectiveAIStudioKeys(),
		models:  cleanedModels,
		baseURL: baseURL,
		httpClient: &http.Client{
			Transport: transport,
			Timeout:   timeout,
		},
		logf:          logf,
		nowFn:         time.Now,
		disabledKeys:  make(map[int]string),
		cooldownUntil: make(map[string]time.Time),
		thoughtSigs:   newThoughtSigCache(256),
	}
}

// Enabled reports whether at least one API key and one target model are configured.
func (c *Client) Enabled() bool {
	return c != nil && len(c.keys) > 0 && len(c.models) > 0
}

// KeyCount returns the number of configured API keys.
func (c *Client) KeyCount() int {
	if c == nil {
		return 0
	}
	return len(c.keys)
}

// Models returns the configured model cascade order.
func (c *Client) Models() []string {
	if c == nil {
		return nil
	}
	out := make([]string, len(c.models))
	copy(out, c.models)
	return out
}

// IsHaikuModel returns true when the requested model targets Claude Haiku.
func IsHaikuModel(modelName string) bool {
	return strings.Contains(strings.ToLower(strings.TrimSpace(modelName)), "haiku")
}

func isGemmaModel(modelName string) bool {
	return strings.HasPrefix(strings.ToLower(modelName), "gemma")
}

type candidate struct {
	modelName string
	keyIdx    int
	apiKey    string
	waitUntil time.Time
}

func cooldownKey(keyIdx int, modelName string) string {
	return fmt.Sprintf("%d:%s", keyIdx, modelName)
}

func (c *Client) now() time.Time {
	if c.nowFn != nil {
		return c.nowFn()
	}
	return time.Now()
}

func (c *Client) buildCandidates() ([]candidate, int) {
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	nKeys := len(c.keys)
	startKey := 0
	if nKeys > 0 {
		startKey = c.rrCursor % nKeys
	}

	var ready []candidate
	var earliestCooldown *candidate
	skippedDisabled := 0

	for _, modelName := range c.models {
		for offset := 0; offset < nKeys; offset++ {
			keyIdx := (startKey + offset) % nKeys
			if _, disabled := c.disabledKeys[keyIdx]; disabled {
				skippedDisabled++
				continue
			}

			ck := cooldownKey(keyIdx, modelName)
			if until, ok := c.cooldownUntil[ck]; ok {
				if now.Before(until) {
					cand := candidate{
						modelName: modelName,
						keyIdx:    keyIdx,
						apiKey:    c.keys[keyIdx],
						waitUntil: until,
					}
					if earliestCooldown == nil || cand.waitUntil.Before(earliestCooldown.waitUntil) {
						cp := cand
						earliestCooldown = &cp
					}
					continue
				}
				delete(c.cooldownUntil, ck)
			}

			ready = append(ready, candidate{
				modelName: modelName,
				keyIdx:    keyIdx,
				apiKey:    c.keys[keyIdx],
			})
		}
	}

	if len(ready) == 0 && earliestCooldown != nil {
		ready = append(ready, *earliestCooldown)
	}
	return ready, skippedDisabled
}

func (c *Client) recordSuccess(keyIdx int, modelName string) {
	c.mu.Lock()
	defer c.mu.Unlock()

	delete(c.cooldownUntil, cooldownKey(keyIdx, modelName))
	if len(c.keys) > 0 {
		c.rrCursor = (keyIdx + 1) % len(c.keys)
	}
}

func (c *Client) recordFailure(keyIdx int, modelName string, err error) {
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	ck := cooldownKey(keyIdx, modelName)

	switch apiErr.StatusCode {
	case http.StatusUnauthorized, http.StatusPaymentRequired:
		c.disabledKeys[keyIdx] = apiErr.Message
		if c.logf != nil {
			c.logf("AI Studio key=#%d disabled for session (HTTP %d: %s)", keyIdx+1, apiErr.StatusCode, apiErr.Message)
		}
	case http.StatusTooManyRequests:
		d := defaultRateLimitCooldown
		if apiErr.RetryAfter > 0 {
			d = apiErr.RetryAfter
			if d > maxCooldownDuration {
				d = maxCooldownDuration
			}
		}
		c.cooldownUntil[ck] = now.Add(d)
	case http.StatusNotFound:
		c.cooldownUntil[ck] = now.Add(defaultNotFoundCooldown)
	case http.StatusInternalServerError, http.StatusBadGateway, http.StatusServiceUnavailable:
		c.cooldownUntil[ck] = now.Add(defaultTransientCooldown)
	}
}

// Generate sends the chat request through the configured model x key cascade.
// If onDelta is non-nil, streams text deltas in real time using SSE.
func (c *Client) Generate(ctx context.Context, chatReq models.OpenAIChatRequest, onDelta func(string) error) (Result, error) {
	if !c.Enabled() {
		return Result{}, errors.New("AI Studio client is not configured")
	}

	candidates, _ := c.buildCandidates()
	if len(candidates) == 0 {
		return Result{}, &APIError{
			StatusCode: http.StatusUnauthorized,
			Message:    "all configured AI Studio API keys are disabled (check 401/402 billing or key validity)",
		}
	}

	hasPDF := requestHasPDF(chatReq)
	var lastErr error
	for _, cand := range candidates {
		if hasPDF && isGemmaModel(cand.modelName) {
			continue
		}

		res, streamedAny, err := c.callOnce(ctx, cand.modelName, cand.keyIdx, cand.apiKey, chatReq, false, onDelta)
		if err == nil {
			c.recordSuccess(cand.keyIdx, cand.modelName)
			return res, nil
		}

		// If a model rejects systemInstruction, tools, inlineData, or generationConfig with HTTP 400,
		// retry once with a minimal inline-system payload before cascading.
		var apiErr *APIError
		if errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusBadRequest && !streamedAny {
			if c.logf != nil {
				c.logf("AI Studio HTTP 400 on model=%s key=#%d (%s); retrying minimal payload", cand.modelName, cand.keyIdx+1, apiErr.Message)
			}
			res, streamedAny, err = c.callOnce(ctx, cand.modelName, cand.keyIdx, cand.apiKey, chatReq, true, onDelta)
			if err == nil {
				c.recordSuccess(cand.keyIdx, cand.modelName)
				return res, nil
			}
		}

		lastErr = err
		if streamedAny || ctx.Err() != nil {
			return Result{}, err
		}

		c.recordFailure(cand.keyIdx, cand.modelName, err)

		if shouldCascade(err) {
			if c.logf != nil {
				c.logf("AI Studio failover: model=%s key=#%d failed (%v) -> trying next", cand.modelName, cand.keyIdx+1, err)
			}
			continue
		}
		if c.logf != nil {
			c.logf("AI Studio error (non-retryable): model=%s key=#%d (%v)", cand.modelName, cand.keyIdx+1, err)
		}
		return Result{}, err
	}

	if lastErr == nil {
		lastErr = errors.New("all AI Studio models and keys exhausted")
	}
	return Result{}, lastErr
}

func shouldCascade(err error) bool {
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		return true // transient network error
	}
	switch apiErr.StatusCode {
	case http.StatusBadRequest, http.StatusUnauthorized, http.StatusPaymentRequired,
		http.StatusForbidden, http.StatusNotFound, http.StatusTooManyRequests,
		http.StatusInternalServerError, http.StatusBadGateway, http.StatusServiceUnavailable:
		return true
	default:
		return false
	}
}

func (c *Client) callOnce(
	ctx context.Context,
	modelName string,
	keyIdx int,
	apiKey string,
	chatReq models.OpenAIChatRequest,
	minimalMode bool,
	onDelta func(string) error,
) (Result, bool, error) {
	payload := c.buildPayload(chatReq, modelName, minimalMode)
	rawBody, err := json.Marshal(payload)
	if err != nil {
		return Result{}, false, err
	}

	endpoint := fmt.Sprintf("%s/v1beta/models/%s:generateContent", c.baseURL, url.PathEscape(modelName))
	if onDelta != nil {
		endpoint = fmt.Sprintf("%s/v1beta/models/%s:streamGenerateContent?alt=sse", c.baseURL, url.PathEscape(modelName))
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(rawBody))
	if err != nil {
		return Result{}, false, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", apiKey)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return Result{}, false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		errBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return Result{}, false, &APIError{
			StatusCode: resp.StatusCode,
			Message:    extractGoogleErrorMessage(errBytes),
			RetryAfter: parseRetryAfter(resp.Header.Get("Retry-After")),
		}
	}

	if onDelta == nil {
		var genResp geminiGenerateResponse
		if err := json.NewDecoder(resp.Body).Decode(&genResp); err != nil {
			return Result{}, false, fmt.Errorf("decode AI Studio response: %w", err)
		}
		text, toolCalls, finishReason := c.extractResponseParts(genResp)
		if strings.TrimSpace(text) == "" && len(toolCalls) == 0 {
			return Result{}, false, &APIError{
				StatusCode: http.StatusBadGateway,
				Message:    "empty visible response from model",
			}
		}
		return Result{
			Text:         text,
			ToolCalls:    toolCalls,
			StopReason:   mapFinishReason(finishReason, len(toolCalls) > 0),
			ModelUsed:    modelName,
			KeyIndex:     keyIdx,
			InputTokens:  genResp.UsageMetadata.PromptTokenCount,
			OutputTokens: genResp.UsageMetadata.CandidatesTokenCount,
		}, false, nil
	}

	var (
		fullText     strings.Builder
		allToolCalls []models.OpenAIToolCall
		finishReason string
		streamedAny  bool
		inTokens     int
		outTokens    int
	)

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		dataStr := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if dataStr == "" || dataStr == "[DONE]" {
			continue
		}

		var chunk geminiGenerateResponse
		if err := json.Unmarshal([]byte(dataStr), &chunk); err != nil {
			continue
		}
		if chunk.UsageMetadata.PromptTokenCount > 0 {
			inTokens = chunk.UsageMetadata.PromptTokenCount
		}
		if chunk.UsageMetadata.CandidatesTokenCount > 0 {
			outTokens = chunk.UsageMetadata.CandidatesTokenCount
		}

		delta, chunkCalls, chunkFinish := c.extractResponseParts(chunk)
		if chunkFinish != "" {
			finishReason = chunkFinish
		}
		if len(chunkCalls) > 0 {
			allToolCalls = append(allToolCalls, chunkCalls...)
		}
		if delta != "" {
			streamedAny = true
			fullText.WriteString(delta)
			if err := onDelta(delta); err != nil {
				return Result{}, streamedAny, err
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return Result{}, streamedAny, err
	}

	if !streamedAny && len(allToolCalls) == 0 {
		return Result{}, false, &APIError{
			StatusCode: http.StatusBadGateway,
			Message:    "empty visible stream from model",
		}
	}

	return Result{
		Text:         fullText.String(),
		ToolCalls:    allToolCalls,
		StopReason:   mapFinishReason(finishReason, len(allToolCalls) > 0),
		ModelUsed:    modelName,
		KeyIndex:     keyIdx,
		InputTokens:  inTokens,
		OutputTokens: outTokens,
	}, streamedAny, nil
}

func parseRetryAfter(val string) time.Duration {
	val = strings.TrimSpace(val)
	if val == "" {
		return 0
	}
	if secs, err := strconv.Atoi(val); err == nil && secs > 0 {
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(val); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

func (c *Client) buildPayload(chatReq models.OpenAIChatRequest, targetModel string, minimalMode bool) map[string]any {
	enableTools := !c.cfg.AIStudioStripTools && !isGemmaModel(targetModel) && !minimalMode && len(chatReq.Tools) > 0

	var sysParts []string
	var nonSys []models.OpenAIMessage

	for _, m := range chatReq.Messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "system" || role == "developer" {
			if txt := strings.TrimSpace(extractMessageText(m)); txt != "" {
				sysParts = append(sysParts, txt)
			}
			continue
		}
		nonSys = append(nonSys, m)
	}

	// Trim history to keep Haiku lightweight and preserve TPM quota.
	maxHist := c.cfg.AIStudioMaxHistory
	if maxHist > 0 && len(nonSys) > maxHist {
		nonSys = nonSys[len(nonSys)-maxHist:]
	}

	var contents []map[string]any
	for _, m := range nonSys {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "tool" {
			if !enableTools {
				continue
			}
			fnName := strings.TrimSpace(m.Name)
			if fnName == "" {
				fnName = "tool"
			}
			resText := extractMessageText(m)
			part := map[string]any{
				"functionResponse": map[string]any{
					"name": fnName,
					"response": map[string]any{
						"result": resText,
					},
				},
			}
			// Batch tool results into a single "user" turn as required by Gemini API.
			if len(contents) > 0 && contents[len(contents)-1]["role"] == "user" {
				existing := contents[len(contents)-1]["parts"].([]map[string]any)
				contents[len(contents)-1]["parts"] = append(existing, part)
			} else {
				contents = append(contents, map[string]any{
					"role":  "user",
					"parts": []map[string]any{part},
				})
			}
			continue
		}

		gemRole := "user"
		if role == "assistant" || role == "model" {
			gemRole = "model"
		}

		parts := buildGeminiParts(m, minimalMode)

		// Include assistant functionCall parts when native tool calling is enabled.
		if enableTools && gemRole == "model" && len(m.ToolCalls) > 0 {
			for _, tc := range m.ToolCalls {
				if strings.TrimSpace(tc.Function.Name) == "" {
					continue
				}
				fcPart := map[string]any{
					"functionCall": map[string]any{
						"name": tc.Function.Name,
						"args": parseArgsMap(tc.Function.Arguments),
					},
				}
				if sig := c.thoughtSigs.Get(tc.ID); sig != "" {
					fcPart["thoughtSignature"] = sig
				}
				parts = append(parts, fcPart)
			}
		}

		if len(parts) == 0 {
			continue
		}

		// Merge consecutive same-role entries as required by Gemini REST API.
		if len(contents) > 0 && contents[len(contents)-1]["role"] == gemRole {
			existing := contents[len(contents)-1]["parts"].([]map[string]any)
			contents[len(contents)-1]["parts"] = append(existing, parts...)
		} else {
			contents = append(contents, map[string]any{
				"role":  gemRole,
				"parts": parts,
			})
		}
	}

	// Gemini REST API requires the first turn in contents to have role="user".
	for len(contents) > 0 && contents[0]["role"] != "user" {
		contents = contents[1:]
	}

	// In minimalMode, also drop trailing assistant prefill turns that some Gemini
	// models reject with HTTP 400.
	if minimalMode {
		for len(contents) > 0 && contents[len(contents)-1]["role"] != "user" {
			contents = contents[:len(contents)-1]
		}
	}

	if len(contents) == 0 {
		contents = []map[string]any{
			{
				"role":  "user",
				"parts": []map[string]any{{"text": "Hello"}},
			},
		}
	}

	payload := map[string]any{
		"contents": contents,
	}

	// System instruction: preserve short targeted prompts (like Claude Desktop title gen),
	// compact huge scaffolding when ai_studio_compact_system is enabled.
	fullSys := strings.TrimSpace(strings.Join(sysParts, "\n\n"))
	var effectiveSys string
	if c.cfg.AIStudioCompactSystem {
		if fullSys != "" && len(fullSys) <= 600 {
			effectiveSys = fullSys
		} else {
			effectiveSys = compactSystemInstruction
		}
	} else if fullSys != "" {
		effectiveSys = fullSys
	}

	// Fold system prompt inline for Gemma models or when retrying in minimalMode.
	if effectiveSys != "" {
		if isGemmaModel(targetModel) || minimalMode {
			if firstParts, ok := contents[0]["parts"].([]map[string]any); ok {
				contents[0]["parts"] = append([]map[string]any{{"text": effectiveSys + "\n\n"}}, firstParts...)
			}
		} else {
			payload["systemInstruction"] = map[string]any{
				"parts": []map[string]any{{"text": effectiveSys}},
			}
		}
	}

	// Attach sanitized functionDeclarations + toolConfig when native tool calling is enabled;
	// otherwise attach google_search only if explicitly requested.
	if enableTools {
		if decls := BuildFunctionDeclarations(chatReq.Tools); len(decls) > 0 {
			payload["tools"] = []map[string]any{
				{"functionDeclarations": decls},
			}
			if tc := BuildToolConfig(chatReq.ToolChoice); tc != nil {
				payload["toolConfig"] = tc
			}
		}
	} else if c.cfg.AIStudioGoogleSearch && !isGemmaModel(targetModel) && !minimalMode {
		payload["tools"] = []map[string]any{
			{"google_search": map[string]any{}},
		}
	}

	// Safe generationConfig (maxOutputTokens >= 64 and stopSequences only; never thinkingConfig).
	if !minimalMode {
		genCfg := make(map[string]any)
		if chatReq.MaxTokens >= 64 {
			genCfg["maxOutputTokens"] = chatReq.MaxTokens
		}
		if len(chatReq.StopSequences) > 0 {
			genCfg["stopSequences"] = chatReq.StopSequences
		}
		if len(genCfg) > 0 {
			payload["generationConfig"] = genCfg
		}
	}

	return payload
}

func extractMessageText(m models.OpenAIMessage) string {
	switch v := m.Content.(type) {
	case string:
		return v
	case []any:
		var parts []string
		for _, item := range v {
			obj, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if t, _ := obj["type"].(string); t == "text" || t == "" {
				if txt, _ := obj["text"].(string); txt != "" {
					parts = append(parts, txt)
				}
			}
		}
		return strings.Join(parts, "\n")
	default:
		return ""
	}
}

func buildGeminiParts(m models.OpenAIMessage, textOnly bool) []map[string]any {
	var parts []map[string]any
	switch v := m.Content.(type) {
	case string:
		if strings.TrimSpace(v) != "" {
			parts = append(parts, map[string]any{"text": v})
		}
	case []any:
		for _, item := range v {
			obj, ok := item.(map[string]any)
			if !ok {
				continue
			}
			t, _ := obj["type"].(string)
			switch t {
			case "text", "":
				if txt, _ := obj["text"].(string); strings.TrimSpace(txt) != "" {
					parts = append(parts, map[string]any{"text": txt})
				}
			case "image_url":
				if textOnly {
					continue
				}
				if imgObj, ok := obj["image_url"].(map[string]any); ok {
					if dataURL, _ := imgObj["url"].(string); strings.HasPrefix(dataURL, "data:") {
						if mime, b64, ok := parseDataURL(dataURL); ok {
							parts = append(parts, map[string]any{
								"inlineData": map[string]any{
									"mimeType": mime,
									"data":     b64,
								},
							})
						}
					}
				}
			case "image", "document":
				if textOnly {
					continue
				}
				b64, _ := obj["data"].(string)
				mime, _ := obj["media_type"].(string)
				if b64 == "" {
					if src, ok := obj["source"].(map[string]any); ok {
						b64, _ = src["data"].(string)
						if mime == "" {
							mime, _ = src["media_type"].(string)
						}
					}
				}
				if b64 != "" {
					if mime == "" {
						if t == "document" {
							mime = "application/pdf"
						} else {
							mime = "image/png"
						}
					}
					parts = append(parts, map[string]any{
						"inlineData": map[string]any{
							"mimeType": mime,
							"data":     b64,
						},
					})
				}
			}
		}
	}
	return parts
}

func parseDataURL(dataURL string) (string, string, bool) {
	rest := strings.TrimPrefix(dataURL, "data:")
	idx := strings.Index(rest, ";base64,")
	if idx <= 0 {
		return "", "", false
	}
	mime := rest[:idx]
	b64 := rest[idx+len(";base64,"):]
	if mime == "" || b64 == "" {
		return "", "", false
	}
	return mime, b64, true
}

type geminiFunctionCall struct {
	Name string         `json:"name"`
	Args map[string]any `json:"args"`
}

type geminiGenerateResponse struct {
	Candidates []struct {
		FinishReason string `json:"finishReason"`
		Content      struct {
			Parts []struct {
				Text             string              `json:"text"`
				Thought          bool                `json:"thought"`
				ThoughtSignature string              `json:"thoughtSignature"`
				FunctionCall     *geminiFunctionCall `json:"functionCall"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
	UsageMetadata struct {
		PromptTokenCount     int `json:"promptTokenCount"`
		CandidatesTokenCount int `json:"candidatesTokenCount"`
	} `json:"usageMetadata"`
}

func (c *Client) extractResponseParts(resp geminiGenerateResponse) (string, []models.OpenAIToolCall, string) {
	if len(resp.Candidates) == 0 {
		return "", nil, ""
	}
	cand := resp.Candidates[0]
	var sb strings.Builder
	var toolCalls []models.OpenAIToolCall
	for _, p := range cand.Content.Parts {
		if p.FunctionCall != nil && strings.TrimSpace(p.FunctionCall.Name) != "" {
			argsJSON := "{}"
			if p.FunctionCall.Args != nil {
				if b, err := json.Marshal(p.FunctionCall.Args); err == nil {
					argsJSON = string(b)
				}
			}
			callID := "toolu_" + randomHex(12)
			if p.ThoughtSignature != "" {
				c.thoughtSigs.Set(callID, p.ThoughtSignature)
			}
			toolCalls = append(toolCalls, models.OpenAIToolCall{
				ID:   callID,
				Type: "function",
				Function: models.OpenAIToolCallFunction{
					Name:      p.FunctionCall.Name,
					Arguments: argsJSON,
				},
			})
			continue
		}
		if p.Thought || p.Text == "" {
			continue
		}
		sb.WriteString(p.Text)
	}
	return sb.String(), toolCalls, cand.FinishReason
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 16)
	}
	return hex.EncodeToString(b)
}

func extractGoogleErrorMessage(body []byte) string {
	var parsed struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &parsed); err == nil && parsed.Error.Message != "" {
		return parsed.Error.Message
	}
	s := strings.TrimSpace(string(body))
	if len(s) > 300 {
		s = s[:300]
	}
	return s
}

func requestHasPDF(chatReq models.OpenAIChatRequest) bool {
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
			mime, _ := obj["media_type"].(string)
			if t == "document" || strings.EqualFold(mime, "application/pdf") {
				return true
			}
			if imgObj, ok := obj["image_url"].(map[string]any); ok {
				if u, _ := imgObj["url"].(string); strings.HasPrefix(strings.ToLower(strings.TrimSpace(u)), "data:application/pdf") {
					return true
				}
			}
		}
	}
	return false
}

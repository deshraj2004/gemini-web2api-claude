package aistudio

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image/gif"
	"image/png"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
	"github.com/ikhsan3adi/gemini-web2api/internal/multimodal"
)

const (
	compactSystemInstruction = "You are a fast, concise, and helpful AI assistant. Reply directly in the user's language."

	defaultRateLimitCooldown  = 90 * time.Second
	defaultTransientCooldown  = 20 * time.Second
	defaultBadRequestCooldown = 20 * time.Second
	defaultNotFoundCooldown   = 30 * time.Minute
	maxCooldownDuration       = 5 * time.Minute

	keyRateLimitWindow         = 15 * time.Second
	keyRateLimitDistinctModels = 2
	keyLevelCooldownDuration   = 60 * time.Second

	defaultAttemptTimeout = 12 * time.Second
	defaultGemmaTimeout   = 8 * time.Second
)

// ErrAllKeysExhausted indicates that all configured AI Studio API keys are
// currently disabled or in key-level cooldown.
var ErrAllKeysExhausted = errors.New("all configured AI Studio API keys are in cooldown or disabled")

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
	Err        error
}

func (e *APIError) Error() string {
	return fmt.Sprintf("AI Studio HTTP %d: %s", e.StatusCode, e.Message)
}

func (e *APIError) Unwrap() error {
	return e.Err
}

type fetchedMedia struct {
	mime string
	b64  string
}

// Client calls the official Google AI Studio (Gemini Developer API) with
// model cascading, multi-key round-robin rotation, per-(key,model) smart
// cooldowns, session-level auto-disable for depleted/invalid keys, and
// full Anthropic <-> Gemini bidirectional protocol translation.
type Client struct {
	cfg            config.Config
	keys           []string
	models         []string
	baseURL        string
	httpClient     *http.Client
	logf           func(string, ...any)
	attemptTimeout time.Duration
	gemmaTimeout   time.Duration

	mu               sync.Mutex
	nowFn            func() time.Time
	rrCursor         int
	disabledKeys     map[int]string
	cooldownUntil    map[string]time.Time
	keyCooldownUntil map[int]time.Time
	recentKey429s    map[int]map[string]time.Time
	thoughtSigs      *thoughtSigCache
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

	attemptTimeout := time.Duration(cfg.AIStudioAttemptTimeoutSec) * time.Second
	if attemptTimeout <= 0 {
		attemptTimeout = defaultAttemptTimeout
	}
	gemmaTimeout := time.Duration(cfg.AIStudioGemmaTimeoutSec) * time.Second
	if gemmaTimeout <= 0 {
		gemmaTimeout = defaultGemmaTimeout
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
		cfg:            cfg,
		keys:           cfg.EffectiveAIStudioKeys(),
		models:         cleanedModels,
		baseURL:        baseURL,
		attemptTimeout: attemptTimeout,
		gemmaTimeout:   gemmaTimeout,
		httpClient: &http.Client{
			Transport: transport,
			Timeout:   timeout,
		},
		logf:             logf,
		nowFn:            time.Now,
		disabledKeys:     make(map[int]string),
		cooldownUntil:    make(map[string]time.Time),
		keyCooldownUntil: make(map[int]time.Time),
		recentKey429s:    make(map[int]map[string]time.Time),
		thoughtSigs:      newThoughtSigCache(256),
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
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(modelName)), "gemma")
}

func supportsPDF(modelName string) bool {
	return !isGemmaModel(modelName)
}

// SupportsThinking reports whether the target Gemini/Gemma model supports
// generationConfig.thinkingConfig without returning HTTP 400.
func SupportsThinking(modelName string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelName))
	if lower == "" || isGemmaModel(lower) {
		return false
	}
	if strings.HasPrefix(lower, "gemini-1.") {
		return false
	}
	if strings.HasPrefix(lower, "gemini-2.0") {
		return strings.Contains(lower, "thinking")
	}
	if strings.HasPrefix(lower, "gemini-2.5") ||
		strings.HasPrefix(lower, "gemini-3") ||
		strings.HasPrefix(lower, "gemini-4") ||
		strings.Contains(lower, "thinking") {
		return true
	}
	return false
}

// IsGemini3OrNewer reports whether the model uses Gemini 3+ thinkingLevel
// instead of Gemini 2.5 thinkingBudget.
func IsGemini3OrNewer(modelName string) bool {
	lower := strings.ToLower(strings.TrimSpace(modelName))
	return strings.HasPrefix(lower, "gemini-3") ||
		strings.HasPrefix(lower, "gemini-4") ||
		strings.HasPrefix(lower, "gemini-5")
}

// BuildThinkingConfig constructs a valid thinkingConfig for thinking-capable models
// while returning nil on non-thinking models and never setting both thinkingBudget
// and thinkingLevel simultaneously.
func BuildThinkingConfig(modelName, effort string, budgetTokens int, disabled bool) map[string]any {
	if !SupportsThinking(modelName) {
		return nil
	}
	lower := strings.ToLower(strings.TrimSpace(modelName))
	eff := strings.ToLower(strings.TrimSpace(effort))

	if IsGemini3OrNewer(lower) {
		level := ""
		if disabled || eff == "none" || eff == "off" || eff == "minimal" {
			if strings.Contains(lower, "pro") {
				level = "LOW"
			} else {
				level = "MINIMAL"
			}
		} else {
			switch eff {
			case "low":
				level = "LOW"
			case "medium", "adaptive":
				level = "MEDIUM"
			case "high", "xhigh", "max":
				level = "HIGH"
			default:
				if budgetTokens > 0 {
					switch {
					case budgetTokens >= 10000:
						level = "HIGH"
					case budgetTokens >= 3000:
						level = "MEDIUM"
					default:
						level = "LOW"
					}
				}
			}
		}
		if level == "" {
			return nil
		}
		return map[string]any{"thinkingLevel": level}
	}

	// Gemini 2.5 / 2.0-thinking models accept thinkingBudget only.
	isPro := strings.Contains(lower, "2.5-pro")
	var budget int
	hasBudget := false
	if disabled || eff == "none" || eff == "off" {
		if isPro {
			budget = 128 // Gemini 2.5 Pro cannot disable thinking completely.
		} else {
			budget = 0
		}
		hasBudget = true
	} else if budgetTokens > 0 {
		budget = budgetTokens
		if isPro && budget < 128 {
			budget = 128
		}
		hasBudget = true
	} else {
		switch eff {
		case "minimal":
			if isPro {
				budget = 128
			} else {
				budget = 512
			}
			hasBudget = true
		case "low":
			budget = 1024
			hasBudget = true
		case "medium", "adaptive":
			budget = 4096
			hasBudget = true
		case "high", "xhigh", "max":
			budget = 16384
			hasBudget = true
		}
	}
	if !hasBudget {
		return nil
	}
	return map[string]any{"thinkingBudget": budget}
}

// sanitizeGenerationConfig enforces that non-thinking models never receive
// thinkingConfig and that thinkingBudget and thinkingLevel are never sent together.
func sanitizeGenerationConfig(modelName string, genCfg map[string]any) map[string]any {
	if genCfg == nil {
		return nil
	}
	rawTC, hasTC := genCfg["thinkingConfig"]
	if !hasTC || rawTC == nil {
		return genCfg
	}
	if !SupportsThinking(modelName) {
		delete(genCfg, "thinkingConfig")
		return genCfg
	}
	tc, ok := rawTC.(map[string]any)
	if !ok {
		delete(genCfg, "thinkingConfig")
		return genCfg
	}
	_, hasBudget := tc["thinkingBudget"]
	_, hasLevel := tc["thinkingLevel"]
	if hasBudget && hasLevel {
		if IsGemini3OrNewer(modelName) {
			delete(tc, "thinkingBudget")
		} else {
			delete(tc, "thinkingLevel")
		}
	}
	if len(tc) == 0 {
		delete(genCfg, "thinkingConfig")
	}
	return genCfg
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
			if until, cooling := c.keyCooldownUntil[keyIdx]; cooling {
				if now.Before(until) {
					continue
				}
				delete(c.keyCooldownUntil, keyIdx)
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

func (c *Client) isKeyUnavailable(keyIdx int) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, disabled := c.disabledKeys[keyIdx]; disabled {
		return true
	}
	if until, ok := c.keyCooldownUntil[keyIdx]; ok {
		if c.now().Before(until) {
			return true
		}
		delete(c.keyCooldownUntil, keyIdx)
	}
	return false
}

// AllKeysUnavailable reports whether every configured AI Studio API key is
// currently disabled or in key-level cooldown.
func (c *Client) AllKeysUnavailable() bool {
	if c == nil || len(c.keys) == 0 {
		return true
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	for keyIdx := range c.keys {
		if _, disabled := c.disabledKeys[keyIdx]; disabled {
			continue
		}
		if until, ok := c.keyCooldownUntil[keyIdx]; ok {
			if now.Before(until) {
				continue
			}
			delete(c.keyCooldownUntil, keyIdx)
		}
		return false
	}
	return true
}

func (c *Client) allKeysExhaustedError() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	var earliestCooldown time.Time
	hasCooldown := false
	for keyIdx := range c.keys {
		if _, disabled := c.disabledKeys[keyIdx]; disabled {
			continue
		}
		if until, ok := c.keyCooldownUntil[keyIdx]; ok {
			if now.Before(until) {
				if !hasCooldown || until.Before(earliestCooldown) {
					earliestCooldown = until
				}
				hasCooldown = true
			} else {
				delete(c.keyCooldownUntil, keyIdx)
			}
		}
	}

	if hasCooldown {
		retryAfter := earliestCooldown.Sub(now)
		if retryAfter < time.Second {
			retryAfter = time.Second
		}
		return &APIError{
			StatusCode: http.StatusTooManyRequests,
			Message:    "all configured AI Studio API keys are in 429 cooldown",
			RetryAfter: retryAfter,
			Err:        ErrAllKeysExhausted,
		}
	}

	return &APIError{
		StatusCode: http.StatusUnauthorized,
		Message:    "all configured AI Studio API keys are disabled (check 401/402/403 billing or key validity)",
		Err:        ErrAllKeysExhausted,
	}
}

// SetAttemptTimeouts overrides the per-attempt response-header/first-byte
// timeouts (intended for tests). Non-positive values leave the timeout unchanged.
func (c *Client) SetAttemptTimeouts(defaultTimeout, gemmaTimeout time.Duration) {
	if c == nil {
		return
	}
	if defaultTimeout > 0 {
		c.attemptTimeout = defaultTimeout
	}
	if gemmaTimeout > 0 {
		c.gemmaTimeout = gemmaTimeout
	}
}

func (c *Client) attemptTimeoutForModel(modelName string) time.Duration {
	if isGemmaModel(modelName) {
		if c.gemmaTimeout > 0 {
			return c.gemmaTimeout
		}
		return defaultGemmaTimeout
	}
	if c.attemptTimeout > 0 {
		return c.attemptTimeout
	}
	return defaultAttemptTimeout
}

func (c *Client) recordSuccess(keyIdx int, modelName string) {
	c.mu.Lock()
	defer c.mu.Unlock()

	delete(c.disabledKeys, keyIdx)
	delete(c.keyCooldownUntil, keyIdx)
	delete(c.recentKey429s, keyIdx)
	delete(c.cooldownUntil, cooldownKey(keyIdx, modelName))
	if len(c.keys) > 0 {
		c.rrCursor = (keyIdx + 1) % len(c.keys)
	}
}

func isInvalidAPIKeyError(apiErr *APIError) bool {
	if apiErr == nil {
		return false
	}
	switch apiErr.StatusCode {
	case http.StatusUnauthorized, http.StatusPaymentRequired, http.StatusForbidden:
		return true
	case http.StatusBadRequest:
		lower := strings.ToLower(apiErr.Message)
		return strings.Contains(lower, "api key not valid") ||
			strings.Contains(lower, "api_key_invalid") ||
			strings.Contains(lower, "api key expired") ||
			strings.Contains(lower, "invalid api key")
	default:
		return false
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

	if isInvalidAPIKeyError(apiErr) {
		c.disabledKeys[keyIdx] = apiErr.Message
		if c.logf != nil {
			c.logf("AI Studio key=#%d disabled for session (HTTP %d: %s)", keyIdx+1, apiErr.StatusCode, apiErr.Message)
		}
		return
	}

	switch apiErr.StatusCode {
	case http.StatusBadRequest:
		c.cooldownUntil[ck] = now.Add(defaultBadRequestCooldown)
	case http.StatusTooManyRequests:
		d := defaultRateLimitCooldown
		if apiErr.RetryAfter > 0 {
			d = apiErr.RetryAfter
			if d > maxCooldownDuration {
				d = maxCooldownDuration
			}
		}
		c.cooldownUntil[ck] = now.Add(d)

		hits := c.recentKey429s[keyIdx]
		if hits == nil {
			hits = make(map[string]time.Time)
			c.recentKey429s[keyIdx] = hits
		}
		for m, ts := range hits {
			if now.Sub(ts) > keyRateLimitWindow {
				delete(hits, m)
			}
		}
		hits[modelName] = now
		if len(hits) >= keyRateLimitDistinctModels {
			c.keyCooldownUntil[keyIdx] = now.Add(keyLevelCooldownDuration)
			delete(c.recentKey429s, keyIdx)
			if c.logf != nil {
				c.logf("AI Studio key=#%d marked in %s key-level cooldown after HTTP 429 on %d distinct models within %s",
					keyIdx+1, keyLevelCooldownDuration, keyRateLimitDistinctModels, keyRateLimitWindow)
			}
		}
	case http.StatusNotFound:
		c.cooldownUntil[ck] = now.Add(defaultNotFoundCooldown)
	case http.StatusInternalServerError, http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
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
		return Result{}, c.allKeysExhaustedError()
	}

	hasPDF := requestHasPDF(chatReq)
	mediaCache := make(map[string]fetchedMedia)
	var lastErr error
	var skippedForPDF bool

	for _, cand := range candidates {
		if c.isKeyUnavailable(cand.keyIdx) {
			continue
		}
		if hasPDF && !supportsPDF(cand.modelName) {
			skippedForPDF = true
			continue
		}

		res, streamedAny, err := c.callOnce(ctx, cand.modelName, cand.keyIdx, cand.apiKey, chatReq, false, mediaCache, onDelta)
		if err == nil {
			if chatReq.DisableParallelToolUse && len(res.ToolCalls) > 1 {
				res.ToolCalls = res.ToolCalls[:1]
			}
			c.recordSuccess(cand.keyIdx, cand.modelName)
			return res, nil
		}

		// If a model rejects systemInstruction, tools, or generationConfig with HTTP 400
		// (and the error is NOT an invalid API key or client media error), retry once
		// with minimal mode before cascading. Never strip user media attachments.
		var apiErr *APIError
		if errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusBadRequest && !streamedAny && !isInvalidAPIKeyError(apiErr) && !errors.Is(err, errMediaInput) {
			if c.logf != nil {
				c.logf("AI Studio HTTP 400 on model=%s key=#%d (%s); retrying minimal payload", cand.modelName, cand.keyIdx+1, apiErr.Message)
			}
			res, streamedAny, err = c.callOnce(ctx, cand.modelName, cand.keyIdx, cand.apiKey, chatReq, true, mediaCache, onDelta)
			if err == nil {
				if chatReq.DisableParallelToolUse && len(res.ToolCalls) > 1 {
					res.ToolCalls = res.ToolCalls[:1]
				}
				c.recordSuccess(cand.keyIdx, cand.modelName)
				return res, nil
			}
		}

		lastErr = err
		if streamedAny || ctx.Err() != nil {
			return Result{}, err
		}
		if errors.Is(err, errMediaInput) {
			return Result{}, err
		}

		c.recordFailure(cand.keyIdx, cand.modelName, err)
		if c.AllKeysUnavailable() {
			if c.logf != nil {
				c.logf("AI Studio aborting remaining retries: all %d key(s) in cooldown or disabled (last err: %v)", len(c.keys), err)
			}
			var apiErr *APIError
			if errors.As(err, &apiErr) {
				if apiErr.Err == nil {
					cp := *apiErr
					cp.Err = ErrAllKeysExhausted
					return Result{}, &cp
				}
				return Result{}, err
			}
			return Result{}, fmt.Errorf("%w: %v", ErrAllKeysExhausted, err)
		}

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
		if skippedForPDF {
			return Result{}, &APIError{
				StatusCode: http.StatusBadRequest,
				Message:    "PDF input is not supported by the configured AI Studio models",
			}
		}
		lastErr = errors.New("all AI Studio models and keys exhausted")
	}
	return Result{}, lastErr
}

var errMediaInput = errors.New("invalid attachment input")

func shouldCascade(err error) bool {
	if errors.Is(err, errMediaInput) {
		return false
	}
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		return true // transient network error
	}
	switch apiErr.StatusCode {
	case http.StatusBadRequest, http.StatusUnauthorized, http.StatusPaymentRequired,
		http.StatusForbidden, http.StatusNotFound, http.StatusTooManyRequests,
		http.StatusInternalServerError, http.StatusBadGateway, http.StatusServiceUnavailable,
		http.StatusGatewayTimeout:
		return true
	default:
		return false
	}
}

type firstByteTimeoutReader struct {
	r     io.Reader
	timer *time.Timer
	once  sync.Once
}

func (f *firstByteTimeoutReader) Read(p []byte) (int, error) {
	n, err := f.r.Read(p)
	if n > 0 {
		f.once.Do(func() {
			if f.timer != nil {
				f.timer.Stop()
			}
		})
	}
	return n, err
}

func (c *Client) callOnce(
	ctx context.Context,
	modelName string,
	keyIdx int,
	apiKey string,
	chatReq models.OpenAIChatRequest,
	minimalMode bool,
	mediaCache map[string]fetchedMedia,
	onDelta func(string) error,
) (Result, bool, error) {
	payload, err := c.buildPayload(ctx, chatReq, modelName, minimalMode, mediaCache)
	if err != nil {
		return Result{}, false, err
	}
	rawBody, err := json.Marshal(payload)
	if err != nil {
		return Result{}, false, err
	}

	endpoint := fmt.Sprintf("%s/v1beta/models/%s:generateContent", c.baseURL, url.PathEscape(modelName))
	if onDelta != nil {
		endpoint = fmt.Sprintf("%s/v1beta/models/%s:streamGenerateContent?alt=sse", c.baseURL, url.PathEscape(modelName))
	}

	attemptTimeout := c.attemptTimeoutForModel(modelName)
	reqCtx, cancelAttempt := context.WithCancel(ctx)
	defer cancelAttempt()

	var timedOut atomic.Bool
	var timer *time.Timer
	if attemptTimeout > 0 {
		timer = time.AfterFunc(attemptTimeout, func() {
			timedOut.Store(true)
			cancelAttempt()
		})
		defer timer.Stop()
	}

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(rawBody))
	if err != nil {
		return Result{}, false, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", apiKey)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		if timedOut.Load() && ctx.Err() == nil {
			return Result{}, false, &APIError{
				StatusCode: http.StatusGatewayTimeout,
				Message:    fmt.Sprintf("response header timeout after %s", attemptTimeout),
				Err:        context.DeadlineExceeded,
			}
		}
		return Result{}, false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		errBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 32*1024))
		if timer != nil {
			timer.Stop()
		}
		return Result{}, false, &APIError{
			StatusCode: resp.StatusCode,
			Message:    extractGoogleErrorMessage(errBytes),
			RetryAfter: parseRetryAfter(resp.Header.Get("Retry-After")),
		}
	}

	bodyReader := &firstByteTimeoutReader{
		r:     resp.Body,
		timer: timer,
	}

	if onDelta == nil {
		var genResp geminiGenerateResponse
		if err := json.NewDecoder(bodyReader).Decode(&genResp); err != nil {
			if timedOut.Load() && ctx.Err() == nil {
				return Result{}, false, &APIError{
					StatusCode: http.StatusGatewayTimeout,
					Message:    fmt.Sprintf("response first-byte timeout after %s", attemptTimeout),
					Err:        context.DeadlineExceeded,
				}
			}
			return Result{}, false, fmt.Errorf("decode AI Studio response: %w", err)
		}
		if genResp.Error != nil {
			statusCode := genResp.Error.Code
			if statusCode <= 0 {
				statusCode = http.StatusBadGateway
			}
			msg := strings.TrimSpace(genResp.Error.Message)
			if msg == "" {
				msg = genResp.Error.Status
			}
			return Result{}, false, &APIError{
				StatusCode: statusCode,
				Message:    msg,
			}
		}
		text, toolCalls, finishReason := c.extractResponseParts(genResp)
		if strings.TrimSpace(text) == "" && len(toolCalls) == 0 {
			msg := "empty visible response from model"
			if genResp.PromptFeedback.BlockReason != "" {
				msg = fmt.Sprintf("prompt blocked (%s)", genResp.PromptFeedback.BlockReason)
			} else if finishReason != "" && finishReason != "STOP" {
				msg = fmt.Sprintf("empty visible response from model (finishReason=%s)", finishReason)
			}
			return Result{}, false, &APIError{
				StatusCode: http.StatusBadGateway,
				Message:    msg,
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

	reader := bufio.NewReaderSize(bodyReader, 64*1024)
	for {
		rawLine, readErr := reader.ReadString('\n')
		line := strings.TrimSpace(rawLine)
		if strings.HasPrefix(line, "data:") {
			dataStr := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if dataStr != "" && dataStr != "[DONE]" {
				var chunk geminiGenerateResponse
				if err := json.Unmarshal([]byte(dataStr), &chunk); err == nil {
					if chunk.Error != nil {
						statusCode := chunk.Error.Code
						if statusCode <= 0 {
							statusCode = http.StatusBadGateway
						}
						msg := strings.TrimSpace(chunk.Error.Message)
						if msg == "" {
							msg = chunk.Error.Status
						}
						return Result{}, streamedAny, &APIError{
							StatusCode: statusCode,
							Message:    msg,
						}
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
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			if timedOut.Load() && ctx.Err() == nil {
				return Result{}, streamedAny, &APIError{
					StatusCode: http.StatusGatewayTimeout,
					Message:    fmt.Sprintf("response first-byte timeout after %s", attemptTimeout),
					Err:        context.DeadlineExceeded,
				}
			}
			return Result{}, streamedAny, readErr
		}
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

func (c *Client) buildPayload(
	ctx context.Context,
	chatReq models.OpenAIChatRequest,
	targetModel string,
	minimalMode bool,
	mediaCache map[string]fetchedMedia,
) (map[string]any, error) {
	enableTools := !c.cfg.AIStudioStripTools && !isGemmaModel(targetModel) && !minimalMode && len(chatReq.Tools) > 0

	var sysParts []string
	var nonSys []models.OpenAIMessage
	toolNamesByID := make(map[string]string)

	for _, m := range chatReq.Messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "system" || role == "developer" {
			if txt := strings.TrimSpace(extractMessageText(m)); txt != "" {
				sysParts = append(sysParts, txt)
			}
			continue
		}
		for _, tc := range m.ToolCalls {
			if tc.ID != "" && strings.TrimSpace(tc.Function.Name) != "" {
				toolNamesByID[tc.ID] = strings.TrimSpace(tc.Function.Name)
			}
		}
		nonSys = append(nonSys, m)
	}

	// Trim history to keep Haiku lightweight and preserve TPM quota,
	// without slicing right between an assistant tool_use and its tool_result.
	maxHist := c.cfg.AIStudioMaxHistory
	if maxHist > 0 && len(nonSys) > maxHist {
		start := len(nonSys) - maxHist
		// Step back slightly if the cut lands on a tool response so its preceding
		// assistant tool_call (and user turn) stays intact.
		for step := 0; step < 3 && start > 0 && strings.EqualFold(strings.TrimSpace(nonSys[start].Role), "tool"); step++ {
			start--
		}
		nonSys = nonSys[start:]
	}

	var contents []map[string]any
	for _, m := range nonSys {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role == "tool" {
			fnName := resolveToolName(m, toolNamesByID)
			resText := extractMessageText(m)
			mediaParts, err := c.buildGeminiParts(ctx, m, true, mediaCache)
			if err != nil {
				return nil, err
			}

			// Gemini requires functionResponse to immediately follow a model turn
			// containing functionCall. If tools are disabled or history has no
			// preceding functionCall, degrade cleanly to a plain user turn.
			canUseFuncResp := enableTools && (lastTurnHasFunctionCall(contents) || lastTurnIsFunctionResponseUser(contents))
			if !canUseFuncResp {
				var plainParts []map[string]any
				if strings.TrimSpace(resText) != "" {
					plainParts = append(plainParts, map[string]any{
						"text": fmt.Sprintf("[Tool result (%s): %s]", fnName, resText),
					})
				}
				plainParts = append(plainParts, mediaParts...)
				if len(plainParts) > 0 {
					contents = appendTurnParts(contents, "user", plainParts)
				}
				continue
			}

			respPayload := map[string]any{
				"result": resText,
			}
			if strings.HasPrefix(strings.TrimSpace(resText), "[Error]") {
				respPayload = map[string]any{
					"error":    resText,
					"is_error": true,
				}
			} else if strings.TrimSpace(resText) == "" && len(mediaParts) > 0 {
				respPayload["result"] = "See attached media."
			}

			turnParts := []map[string]any{
				{
					"functionResponse": map[string]any{
						"name":     fnName,
						"response": respPayload,
					},
				},
			}
			turnParts = append(turnParts, mediaParts...)
			contents = appendTurnParts(contents, "user", turnParts)
			continue
		}

		gemRole := "user"
		if role == "assistant" || role == "model" {
			gemRole = "model"
		}

		parts, err := c.buildGeminiParts(ctx, m, false, mediaCache)
		if err != nil {
			return nil, err
		}

		// Include assistant functionCall parts when native tool calling is enabled.
		if enableTools && gemRole == "model" && len(m.ToolCalls) > 0 {
			for _, tc := range m.ToolCalls {
				fnName := strings.TrimSpace(tc.Function.Name)
				if fnName == "" {
					continue
				}
				sig := c.thoughtSigs.Get(tc.ID)
				if sig == "" {
					sig = skipThoughtSig
				}
				fcPart := map[string]any{
					"functionCall": map[string]any{
						"name": fnName,
						"args": parseArgsMap(tc.Function.Arguments),
					},
					"thoughtSignature": sig,
				}
				parts = append(parts, fcPart)
			}
		}

		if len(parts) == 0 {
			continue
		}

		contents = appendTurnParts(contents, gemRole, parts)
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
			if tc := sanitizeToolConfig(BuildToolConfig(chatReq.ToolChoice), decls); tc != nil {
				payload["toolConfig"] = tc
			}
		}
	} else if c.cfg.AIStudioGoogleSearch && !isGemmaModel(targetModel) && !minimalMode {
		payload["tools"] = []map[string]any{
			{"google_search": map[string]any{}},
		}
	}

	if !minimalMode {
		genCfg := make(map[string]any)
		if SupportsThinking(targetModel) {
			if chatReq.MaxTokens >= 64 {
				genCfg["maxOutputTokens"] = chatReq.MaxTokens
			}
		} else if chatReq.MaxTokens > 0 {
			genCfg["maxOutputTokens"] = chatReq.MaxTokens
		}
		if len(chatReq.StopSequences) > 0 {
			genCfg["stopSequences"] = chatReq.StopSequences
		}
		if chatReq.Temperature != nil {
			genCfg["temperature"] = *chatReq.Temperature
		}
		if chatReq.TopP != nil {
			genCfg["topP"] = *chatReq.TopP
		}
		if chatReq.TopK != nil && *chatReq.TopK > 0 {
			genCfg["topK"] = *chatReq.TopK
		}
		genCfg = sanitizeGenerationConfig(targetModel, genCfg)
		if len(genCfg) > 0 {
			payload["generationConfig"] = genCfg
		}
	}

	return payload, nil
}

func resolveToolName(m models.OpenAIMessage, toolNamesByID map[string]string) string {
	name := strings.TrimSpace(m.Name)
	id := strings.TrimSpace(m.ToolCallID)
	if id != "" {
		if mapped := toolNamesByID[id]; mapped != "" && (name == "" || name == id) {
			return mapped
		}
	}
	if name != "" {
		return name
	}
	return "tool"
}

func appendTurnParts(contents []map[string]any, role string, parts []map[string]any) []map[string]any {
	if len(parts) == 0 {
		return contents
	}
	if len(contents) > 0 && contents[len(contents)-1]["role"] == role {
		existing := contents[len(contents)-1]["parts"].([]map[string]any)
		contents[len(contents)-1]["parts"] = append(existing, parts...)
		return contents
	}
	return append(contents, map[string]any{
		"role":  role,
		"parts": parts,
	})
}

func lastTurnHasFunctionCall(contents []map[string]any) bool {
	if len(contents) == 0 {
		return false
	}
	last := contents[len(contents)-1]
	if last["role"] != "model" {
		return false
	}
	parts, _ := last["parts"].([]map[string]any)
	for _, p := range parts {
		if _, ok := p["functionCall"]; ok {
			return true
		}
	}
	return false
}

func lastTurnIsFunctionResponseUser(contents []map[string]any) bool {
	if len(contents) == 0 {
		return false
	}
	last := contents[len(contents)-1]
	if last["role"] != "user" {
		return false
	}
	parts, _ := last["parts"].([]map[string]any)
	for _, p := range parts {
		if _, ok := p["functionResponse"]; ok {
			return true
		}
	}
	return false
}

func sanitizeToolConfig(tc map[string]any, decls []map[string]any) map[string]any {
	if tc == nil {
		return nil
	}
	fcc, ok := tc["functionCallingConfig"].(map[string]any)
	if !ok {
		return tc
	}
	allowed, hasAllowed := fcc["allowedFunctionNames"].([]string)
	if !hasAllowed || len(allowed) == 0 {
		return tc
	}
	declared := make(map[string]bool, len(decls))
	for _, d := range decls {
		if name, _ := d["name"].(string); name != "" {
			declared[name] = true
		}
	}
	var valid []string
	for _, name := range allowed {
		if declared[name] {
			valid = append(valid, name)
		}
	}
	if len(valid) == 0 {
		return map[string]any{"functionCallingConfig": map[string]any{"mode": "AUTO"}}
	}
	return map[string]any{
		"functionCallingConfig": map[string]any{
			"mode":                 fcc["mode"],
			"allowedFunctionNames": valid,
		},
	}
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

func (c *Client) buildGeminiParts(
	ctx context.Context,
	m models.OpenAIMessage,
	mediaOnly bool,
	mediaCache map[string]fetchedMedia,
) ([]map[string]any, error) {
	var parts []map[string]any
	switch v := m.Content.(type) {
	case string:
		if !mediaOnly && strings.TrimSpace(v) != "" {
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
				if !mediaOnly {
					if txt, _ := obj["text"].(string); strings.TrimSpace(txt) != "" {
						parts = append(parts, map[string]any{"text": txt})
					}
				}
			case "image_url":
				if imgObj, ok := obj["image_url"].(map[string]any); ok {
					rawURL, _ := imgObj["url"].(string)
					if rawURL != "" {
						mime, b64, err := c.resolveAndNormalizeMedia(ctx, "", "", rawURL, "image/png", mediaCache)
						if err != nil {
							return nil, err
						}
						if b64 != "" {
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
				b64, _ := obj["data"].(string)
				mime, _ := obj["media_type"].(string)
				rawURL, _ := obj["url"].(string)
				if src, ok := obj["source"].(map[string]any); ok {
					srcType, _ := src["type"].(string)
					if srcType == "text" {
						if !mediaOnly {
							if txt, _ := src["data"].(string); strings.TrimSpace(txt) != "" {
								parts = append(parts, map[string]any{"text": txt})
							}
						}
						continue
					}
					if b64 == "" {
						b64, _ = src["data"].(string)
					}
					if mime == "" {
						mime, _ = src["media_type"].(string)
					}
					if rawURL == "" {
						rawURL, _ = src["url"].(string)
					}
				}
				defaultMime := "image/png"
				if t == "document" {
					defaultMime = "application/pdf"
				}
				if b64 != "" || rawURL != "" {
					normMime, normB64, err := c.resolveAndNormalizeMedia(ctx, mime, b64, rawURL, defaultMime, mediaCache)
					if err != nil {
						return nil, err
					}
					if normB64 != "" {
						parts = append(parts, map[string]any{
							"inlineData": map[string]any{
								"mimeType": normMime,
								"data":     normB64,
							},
						})
					}
				}
			}
		}
	}
	return parts, nil
}

func (c *Client) resolveAndNormalizeMedia(
	ctx context.Context,
	mime, b64, rawURL, defaultMime string,
	mediaCache map[string]fetchedMedia,
) (string, string, error) {
	mime = normalizeMimeType(mime)

	if b64 == "" && rawURL != "" {
		trimmedURL := strings.TrimSpace(rawURL)
		if strings.HasPrefix(trimmedURL, "data:") {
			parsedMime, parsedB64, ok := parseDataURL(trimmedURL)
			if !ok {
				return "", "", fmt.Errorf("%w: %w", errMediaInput, &APIError{
					StatusCode: http.StatusBadRequest,
					Message:    "invalid data URL attachment",
				})
			}
			if mime == "" {
				mime = normalizeMimeType(parsedMime)
			}
			b64 = parsedB64
		} else {
			if cached, ok := mediaCache[trimmedURL]; ok {
				return cached.mime, cached.b64, nil
			}
			rawBytes, fetchedCT, err := multimodal.FetchAttachment(c.httpClient, trimmedURL)
			if err != nil {
				return "", "", fmt.Errorf("%w: %w", errMediaInput, &APIError{
					StatusCode: http.StatusBadRequest,
					Message:    fmt.Sprintf("failed to fetch attachment URL: %v", err),
				})
			}
			if mime == "" {
				mime = normalizeMimeType(fetchedCT)
			}
			b64 = base64.StdEncoding.EncodeToString(rawBytes)
			normMime, normB64, err := c.normalizeMediaBytes(mime, b64, rawBytes, defaultMime)
			if err != nil {
				return "", "", err
			}
			if mediaCache != nil {
				mediaCache[trimmedURL] = fetchedMedia{mime: normMime, b64: normB64}
			}
			return normMime, normB64, nil
		}
	}

	if b64 == "" {
		return "", "", nil
	}

	// Fast size guard on base64 length (~4/3 * 32 MB) before decoding.
	maxB64Len := (multimodal.MaxAttachmentBytes/3+1)*4 + 64
	if len(b64) > maxB64Len {
		return "", "", fmt.Errorf("%w: %w", errMediaInput, &APIError{
			StatusCode: http.StatusBadRequest,
			Message:    fmt.Sprintf("attachment exceeds %d byte (32 MB) limit", multimodal.MaxAttachmentBytes),
		})
	}

	return c.normalizeMediaBytes(mime, b64, nil, defaultMime)
}

func (c *Client) normalizeMediaBytes(mime, b64 string, predecoded []byte, defaultMime string) (string, string, error) {
	mime = normalizeMimeType(mime)
	if mime == "" {
		raw := predecoded
		if raw == nil {
			if dec, err := multimodal.DecodeBase64Raw(b64); err == nil {
				raw = dec
			}
		}
		if len(raw) >= 5 && bytes.HasPrefix(raw, []byte("%PDF-")) {
			mime = "application/pdf"
		} else if len(raw) > 0 {
			mime = multimodal.DetectImageMime(raw)
		}
		if mime == "" {
			mime = defaultMime
		}
	}

	// Gemini Developer API does not support image/gif in inlineData;
	// sniff actual bytes or transcode first GIF frame to image/png.
	if mime == "image/gif" {
		raw := predecoded
		if raw == nil {
			dec, err := multimodal.DecodeBase64Raw(b64)
			if err == nil {
				raw = dec
			}
		}
		if len(raw) > 0 {
			detected := multimodal.DetectImageMime(raw)
			if detected != "" && detected != "image/gif" {
				return detected, b64, nil
			}
			if img, err := gif.Decode(bytes.NewReader(raw)); err == nil {
				var buf bytes.Buffer
				if err := png.Encode(&buf, img); err == nil {
					return "image/png", base64.StdEncoding.EncodeToString(buf.Bytes()), nil
				}
			} else if c.logf != nil {
				c.logf("AI Studio image/gif decode failed (%v); sending as image/png", err)
			}
		}
		return "image/png", b64, nil
	}

	return mime, b64, nil
}

func normalizeMimeType(mime string) string {
	mime = strings.ToLower(strings.TrimSpace(strings.Split(mime, ";")[0]))
	if mime == "image/jpg" {
		return "image/jpeg"
	}
	return mime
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

type geminiAPIError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Status  string `json:"status"`
}

type geminiGenerateResponse struct {
	Error      *geminiAPIError `json:"error,omitempty"`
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
	PromptFeedback struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback"`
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
	type errEnvelope struct {
		Error struct {
			Message string `json:"message"`
			Status  string `json:"status"`
		} `json:"error"`
	}
	var parsed errEnvelope
	if err := json.Unmarshal(body, &parsed); err == nil {
		if parsed.Error.Message != "" {
			return parsed.Error.Message
		}
		if parsed.Error.Status != "" {
			return parsed.Error.Status
		}
	}
	// streamGenerateContent often returns errors wrapped in a single-element JSON array.
	var arr []errEnvelope
	if err := json.Unmarshal(body, &arr); err == nil && len(arr) > 0 {
		if arr[0].Error.Message != "" {
			return arr[0].Error.Message
		}
		if arr[0].Error.Status != "" {
			return arr[0].Error.Status
		}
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
			rawURL, _ := obj["url"].(string)
			if src, ok := obj["source"].(map[string]any); ok {
				if srcType, _ := src["type"].(string); srcType == "text" {
					continue
				}
				if mime == "" {
					mime, _ = src["media_type"].(string)
				}
				if rawURL == "" {
					rawURL, _ = src["url"].(string)
				}
			}
			if strings.EqualFold(strings.TrimSpace(mime), "application/pdf") {
				return true
			}
			if t == "document" && (mime == "" || strings.EqualFold(strings.TrimSpace(mime), "application/pdf")) {
				return true
			}
			if imgObj, ok := obj["image_url"].(map[string]any); ok {
				if u, _ := imgObj["url"].(string); isPDFURL(u) {
					return true
				}
			}
			if isPDFURL(rawURL) {
				return true
			}
		}
	}
	return false
}

func isPDFURL(rawURL string) bool {
	lower := strings.ToLower(strings.TrimSpace(rawURL))
	if strings.HasPrefix(lower, "data:application/pdf") {
		return true
	}
	if u, err := url.Parse(lower); err == nil {
		return strings.HasSuffix(u.Path, ".pdf")
	}
	return false
}
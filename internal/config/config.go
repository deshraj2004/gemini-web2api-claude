package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

type Config struct {
	Port                   int               `json:"port"`
	Host                   string            `json:"host"`
	RetryAttempts          int               `json:"retry_attempts"`
	RetryDelaySec          int               `json:"retry_delay_sec"`
	RequestTimeoutSec      int               `json:"request_timeout_sec"`
	GeminiBL               string            `json:"gemini_bl"`
	AuthUser               string            `json:"auth_user"`
	XSRFToken              string            `json:"xsrf_token"`
	DefaultModel           string            `json:"default_model"`
	ModelMap               map[string]string `json:"model_map"`
	LogRequests            bool              `json:"log_requests"`
	CookieFile             string            `json:"cookie_file"`
	CookieFiles            []string          `json:"cookie_files"`
	CookieRefreshMin       int               `json:"cookie_refresh_min"`
	Proxy                  string            `json:"proxy"`
	APIKeys                []string          `json:"api_keys"`
	Impersonate            string            `json:"impersonate"`
	TemporaryChats         bool              `json:"temporary_chats"`
	SmartToolBypass        bool              `json:"smart_tool_bypass"`
	SessionEnabled         bool              `json:"session_enabled"`
	MaxContextTokens       int               `json:"max_context_tokens"`
	SessionRolloverRatio   float64           `json:"session_rollover_ratio"`
	CompressThresholdRatio float64           `json:"compress_threshold_ratio"`
	KeepRecentMessages     int               `json:"keep_recent_messages"`
	SessionTTLSec          int               `json:"session_ttl_sec"`
	MaxSessions            int               `json:"max_sessions"`

	// Google AI Studio (official Gemini Developer API) routing for Haiku.
	AIStudioAPIKeys           []string `json:"ai_studio_api_keys"`
	AIStudioHaikuModels       []string `json:"ai_studio_haiku_models"`
	AIStudioStripTools        bool     `json:"ai_studio_strip_tools"`
	AIStudioGoogleSearch      bool     `json:"ai_studio_google_search"`
	AIStudioCompactSystem     bool     `json:"ai_studio_compact_system"`
	AIStudioMaxHistory        int      `json:"ai_studio_max_history"`
	AIStudioFallbackToWeb     bool     `json:"ai_studio_fallback_to_web"`
	AIStudioAttemptTimeoutSec int      `json:"ai_studio_attempt_timeout_sec"`
	AIStudioGemmaTimeoutSec   int      `json:"ai_studio_gemma_timeout_sec"`
	AIStudioBaseURL           string   `json:"ai_studio_base_url"`
}

func Default() Config {
	return Config{
		Port:              8081,
		Host:              "0.0.0.0",
		RetryAttempts:     3,
		RetryDelaySec:     2,
		RequestTimeoutSec: 300,
		GeminiBL:          "boq_assistant-bard-web-server_20260716.08_p0",
		AuthUser:          "",
		XSRFToken:         "",
		DefaultModel:      "gemini-3.6-flash",
		ModelMap: map[string]string{
			"opus":   "gemini-4-neon",
			"sonnet": "gemini-4-hydrogen",
			"haiku":  "gemini-flash-lite",
		},
		LogRequests:            true,
		CookieFile:             "",
		CookieFiles:            nil,
		CookieRefreshMin:       9,
		Proxy:                  "",
		APIKeys:                []string{},
		Impersonate:            "",
		TemporaryChats:         false,
		SmartToolBypass:        true,
		SessionEnabled:         true,
		MaxContextTokens:       1000000,
		SessionRolloverRatio:   0.85,
		CompressThresholdRatio: 0.60,
		KeepRecentMessages:     6,
		SessionTTLSec:          3600,
		MaxSessions:            1024,

		AIStudioAPIKeys: []string{},
		AIStudioHaikuModels: []string{
			"gemini-3.5-flash-lite",
			"gemini-4-hydrogen",
			"gemini-3.8-flash",
			"gemini-3.6-flash",
			"gemini-3.1-flash-lite",
		},
		AIStudioStripTools:        true,
		AIStudioGoogleSearch:      false,
		AIStudioCompactSystem:     true,
		AIStudioMaxHistory:        10,
		AIStudioFallbackToWeb:     true,
		AIStudioAttemptTimeoutSec: 12,
		AIStudioGemmaTimeoutSec:   8,
		AIStudioBaseURL:           "https://generativelanguage.googleapis.com",
	}
}

func Load(path string) (Config, error) {
	cfg := Default()
	if path == "" {
		return cfg, nil
	}

	data, err := os.ReadFile(path)
	if err != nil {
		return cfg, err
	}

	var aux struct {
		Port                   *int               `json:"port"`
		Host                   *string            `json:"host"`
		RetryAttempts          *int               `json:"retry_attempts"`
		RetryDelaySec          *int               `json:"retry_delay_sec"`
		RequestTimeoutSec      *int               `json:"request_timeout_sec"`
		GeminiBL               *string            `json:"gemini_bl"`
		AuthUser               *string            `json:"auth_user"`
		XSRFToken              *string            `json:"xsrf_token"`
		DefaultModel           *string            `json:"default_model"`
		ModelMap               *map[string]string `json:"model_map"`
		LogRequests            *bool              `json:"log_requests"`
		CookieFile             *string            `json:"cookie_file"`
		CookieFiles            *[]string          `json:"cookie_files"`
		CookieRefreshMin       *int               `json:"cookie_refresh_min"`
		Proxy                  *string            `json:"proxy"`
		APIKeys                *[]string          `json:"api_keys"`
		Impersonate            *string            `json:"impersonate"`
		TemporaryChats            *bool              `json:"temporary_chats"`
		SmartToolBypass           *bool              `json:"smart_tool_bypass"`
		SessionEnabled            *bool              `json:"session_enabled"`
		MaxContextTokens          *int               `json:"max_context_tokens"`
		SessionRolloverRatio      *float64           `json:"session_rollover_ratio"`
		CompressThresholdRatio    *float64           `json:"compress_threshold_ratio"`
		KeepRecentMessages        *int               `json:"keep_recent_messages"`
		SessionTTLSec             *int               `json:"session_ttl_sec"`
		MaxSessions               *int               `json:"max_sessions"`
		AIStudioAPIKeys           *[]string          `json:"ai_studio_api_keys"`
		AIStudioHaikuModels       *[]string          `json:"ai_studio_haiku_models"`
		AIStudioStripTools        *bool              `json:"ai_studio_strip_tools"`
		AIStudioGoogleSearch      *bool              `json:"ai_studio_google_search"`
		AIStudioCompactSystem     *bool              `json:"ai_studio_compact_system"`
		AIStudioMaxHistory        *int               `json:"ai_studio_max_history"`
		AIStudioFallbackToWeb     *bool              `json:"ai_studio_fallback_to_web"`
		AIStudioAttemptTimeoutSec *int               `json:"ai_studio_attempt_timeout_sec"`
		AIStudioGemmaTimeoutSec   *int               `json:"ai_studio_gemma_timeout_sec"`
		AIStudioBaseURL           *string            `json:"ai_studio_base_url"`
	}

	if err := json.Unmarshal(data, &aux); err != nil {
		return cfg, err
	}

	if aux.Port != nil {
		cfg.Port = *aux.Port
	}
	if aux.Host != nil {
		cfg.Host = *aux.Host
	}
	if aux.RetryAttempts != nil && *aux.RetryAttempts > 0 {
		cfg.RetryAttempts = *aux.RetryAttempts
	}
	if aux.RetryDelaySec != nil && *aux.RetryDelaySec >= 0 {
		cfg.RetryDelaySec = *aux.RetryDelaySec
	}
	if aux.RequestTimeoutSec != nil && *aux.RequestTimeoutSec > 0 {
		cfg.RequestTimeoutSec = *aux.RequestTimeoutSec
	}
	if aux.GeminiBL != nil {
		cfg.GeminiBL = *aux.GeminiBL
	}
	if aux.AuthUser != nil {
		cfg.AuthUser = *aux.AuthUser
	}
	if aux.XSRFToken != nil {
		cfg.XSRFToken = *aux.XSRFToken
	}
	if aux.DefaultModel != nil {
		cfg.DefaultModel = *aux.DefaultModel
	}
	if aux.ModelMap != nil {
		cfg.ModelMap = *aux.ModelMap
	}
	if aux.LogRequests != nil {
		cfg.LogRequests = *aux.LogRequests
	}
	if aux.CookieFile != nil {
		cfg.CookieFile = *aux.CookieFile
	}
	if aux.CookieFiles != nil {
		cfg.CookieFiles = *aux.CookieFiles
	}
	if aux.CookieRefreshMin != nil && *aux.CookieRefreshMin >= 0 {
		cfg.CookieRefreshMin = *aux.CookieRefreshMin
	}
	if aux.Proxy != nil {
		cfg.Proxy = *aux.Proxy
	}
	if aux.APIKeys != nil {
		cfg.APIKeys = *aux.APIKeys
	}
	if aux.Impersonate != nil {
		cfg.Impersonate = *aux.Impersonate
	}
	if aux.TemporaryChats != nil {
		cfg.TemporaryChats = *aux.TemporaryChats
	}
	if aux.SmartToolBypass != nil {
		cfg.SmartToolBypass = *aux.SmartToolBypass
	}
	if aux.SessionEnabled != nil {
		cfg.SessionEnabled = *aux.SessionEnabled
	}
	if aux.MaxContextTokens != nil && *aux.MaxContextTokens > 0 {
		cfg.MaxContextTokens = *aux.MaxContextTokens
	}
	if aux.SessionRolloverRatio != nil && *aux.SessionRolloverRatio > 0 && *aux.SessionRolloverRatio <= 1 {
		cfg.SessionRolloverRatio = *aux.SessionRolloverRatio
	}
	if aux.CompressThresholdRatio != nil && *aux.CompressThresholdRatio > 0 && *aux.CompressThresholdRatio <= 1 {
		cfg.CompressThresholdRatio = *aux.CompressThresholdRatio
	}
	if cfg.CompressThresholdRatio >= cfg.SessionRolloverRatio {
		cfg.CompressThresholdRatio = cfg.SessionRolloverRatio * 0.75
	}
	if aux.KeepRecentMessages != nil && *aux.KeepRecentMessages > 0 {
		cfg.KeepRecentMessages = *aux.KeepRecentMessages
	}
	if aux.SessionTTLSec != nil && *aux.SessionTTLSec > 0 {
		cfg.SessionTTLSec = *aux.SessionTTLSec
	}
	if aux.MaxSessions != nil && *aux.MaxSessions > 0 {
		cfg.MaxSessions = *aux.MaxSessions
	}
	if aux.AIStudioAPIKeys != nil {
		cfg.AIStudioAPIKeys = *aux.AIStudioAPIKeys
	}
	if aux.AIStudioHaikuModels != nil && len(*aux.AIStudioHaikuModels) > 0 {
		cfg.AIStudioHaikuModels = *aux.AIStudioHaikuModels
	}
	if aux.AIStudioStripTools != nil {
		cfg.AIStudioStripTools = *aux.AIStudioStripTools
	}
	if aux.AIStudioGoogleSearch != nil {
		cfg.AIStudioGoogleSearch = *aux.AIStudioGoogleSearch
	}
	if aux.AIStudioCompactSystem != nil {
		cfg.AIStudioCompactSystem = *aux.AIStudioCompactSystem
	}
	if aux.AIStudioMaxHistory != nil && *aux.AIStudioMaxHistory > 0 {
		cfg.AIStudioMaxHistory = *aux.AIStudioMaxHistory
	}
	if aux.AIStudioFallbackToWeb != nil {
		cfg.AIStudioFallbackToWeb = *aux.AIStudioFallbackToWeb
	}
	if aux.AIStudioAttemptTimeoutSec != nil && *aux.AIStudioAttemptTimeoutSec > 0 {
		cfg.AIStudioAttemptTimeoutSec = *aux.AIStudioAttemptTimeoutSec
	}
	if aux.AIStudioGemmaTimeoutSec != nil && *aux.AIStudioGemmaTimeoutSec > 0 {
		cfg.AIStudioGemmaTimeoutSec = *aux.AIStudioGemmaTimeoutSec
	}
	if aux.AIStudioBaseURL != nil && strings.TrimSpace(*aux.AIStudioBaseURL) != "" {
		cfg.AIStudioBaseURL = strings.TrimRight(strings.TrimSpace(*aux.AIStudioBaseURL), "/")
	}

	return cfg, nil
}

// EffectiveCookieFiles returns the ordered list of configured cookie files,
// preferring cookie_files when set and falling back to cookie_file.
func (c Config) EffectiveCookieFiles() []string {
	var out []string
	seen := make(map[string]bool)
	for _, f := range c.CookieFiles {
		if f != "" && !seen[f] {
			seen[f] = true
			out = append(out, f)
		}
	}
	if len(out) == 0 && c.CookieFile != "" {
		out = append(out, c.CookieFile)
	}
	return out
}

// EffectiveAIStudioKeys returns cleaned, non-empty Google AI Studio API keys.
func (c Config) EffectiveAIStudioKeys() []string {
	var out []string
	seen := make(map[string]bool)
	for _, k := range c.AIStudioAPIKeys {
		k = strings.TrimSpace(k)
		if k == "" || strings.HasPrefix(k, "YOUR_") || seen[k] {
			continue
		}
		seen[k] = true
		out = append(out, k)
	}
	return out
}

func findFirstExisting(filename string) string {
	paths := []string{filepath.Join(".", filename)}
	if home, err := os.UserHomeDir(); err == nil {
		paths = append(paths, filepath.Join(home, ".config", "gemini-web2api", filename))
	}

	for _, p := range paths {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return ""
}

func Find() string {
	return findFirstExisting("config.json")
}

// FindCookie returns the default cookie.json path if present in standard locations.
func FindCookie() string {
	return findFirstExisting("cookie.json")
}
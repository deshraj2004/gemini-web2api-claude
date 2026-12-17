package server

import (
	"encoding/json"
	"log"
	"net/http"
	"net/url"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/aistudio"
	"github.com/ikhsan3adi/gemini-web2api/internal/config"
	"github.com/ikhsan3adi/gemini-web2api/internal/gemini"
	"github.com/ikhsan3adi/gemini-web2api/internal/multimodal"
)

type App struct {
	Cfg        config.Config
	Gem        *gemini.Client
	AIStudio   *aistudio.Client
	Tokens     *multimodal.TokenCache
	Sessions   *SessionManager
	HTTPClient *http.Client
	Logf       func(format string, args ...any)
	Version    string
}

func createHTTPClient(cfg config.Config) *http.Client {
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
	return &http.Client{
		Transport: transport,
		Timeout:   timeout,
	}
}

func New(cfg config.Config, version string) *App {
	gemClient := gemini.NewClient(cfg)

	logFn := func(format string, args ...any) {
		if cfg.LogRequests {
			log.Printf(format, args...)
		}
	}

	httpClient := createHTTPClient(cfg)

	app := &App{
		Cfg:        cfg,
		Gem:        gemClient,
		AIStudio:   aistudio.NewClient(cfg, logFn),
		Tokens:     multimodal.NewTokenCache(cfg, gemClient.Cookies, httpClient),
		Sessions:   NewSessionManager(cfg),
		HTTPClient: httpClient,
		Logf:       logFn,
		Version:    version,
	}

	return app
}

func (a *App) Handler() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("GET /{$}", a.handleHealth)
	mux.HandleFunc("GET /api/hello", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"message": "hello"})
	})
	mux.HandleFunc("HEAD /api/hello", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("GET /api/account/status", a.handleAccountStatus)
	mux.HandleFunc("POST /api/account/switch", a.handleAccountSwitch)
	mux.HandleFunc("GET /v1/models", a.handleModels)
	mux.HandleFunc("GET /v1/models/{id}", a.handleGetModel)
	mux.HandleFunc("POST /v1/messages", a.handleMessages)
	mux.HandleFunc("POST /v1/messages/count_tokens", a.handleCountTokens)

	handler := a.withAuthAndLogging(mux)
	handler = a.withCORS(handler)

	return handler
}

func (a *App) handleAccountStatus(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"active_index": a.Gem.ActiveAccountIndex(),
		"active_file":  a.Gem.ActiveAccountFile(),
		"total":        a.Gem.AccountCount(),
		"capacity":     a.Gem.AccountCapacity(),
		"ai_studio": map[string]any{
			"enabled": a.AIStudio != nil && a.AIStudio.Enabled(),
			"keys":    a.AIStudio.KeyCount(),
			"models":  a.AIStudio.Models(),
		},
	})
}

func (a *App) handleAccountSwitch(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Index *int `json:"index"`
	}
	_ = json.NewDecoder(r.Body).Decode(&body)
	target := (a.Gem.ActiveAccountIndex() + 1) % a.Gem.AccountCount()
	if body.Index != nil {
		target = *body.Index
	}
	file, err := a.Gem.SwitchAccount(target)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	a.Gem.EnsureModelsDiscovered()
	writeJSON(w, http.StatusOK, map[string]any{
		"active_index": a.Gem.ActiveAccountIndex(),
		"active_file":  file,
		"total":        a.Gem.AccountCount(),
		"capacity":     a.Gem.AccountCapacity(),
	})
}
package server

import (
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

func (a *App) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "not found"})
		return
	}

	modelNames := make([]string, 0, len(models.MODELS))
	for k := range models.MODELS {
		modelNames = append(modelNames, k)
	}
	for _, dm := range a.dynamicModels() {
		modelNames = append(modelNames, dm.Name)
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"status":  "ok",
		"version": a.Version,
		"models":  modelNames,
	})
}

func (a *App) handleGetModel(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimSpace(r.PathValue("id"))
	if id == "" {
		writeAnthropicError(w, http.StatusNotFound, "not_found_error", "model not found")
		return
	}
	mapped := a.mapModelName(id)
	displayNames := map[string]string{
		"claude-opus-4-6":   "Claude Opus 4.6",
		"claude-sonnet-4-6": "Claude Sonnet 4.6",
		"claude-haiku-4-5":  "Claude Haiku 4.5",
	}
	display := displayNames[id]
	if display == "" {
		display = id
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id":           id,
		"type":         "model",
		"object":       "model",
		"display_name": display,
		"created_at":   "2026-01-01T00:00:00Z",
		"created":      1700000000,
		"owned_by":     "anthropic",
		"description":  fmt.Sprintf("Mapped to %s", mapped),
	})
}

func (a *App) handleModels(w http.ResponseWriter, r *http.Request) {
	var data []map[string]any
	seen := make(map[string]bool)

	// Expose mapped Claude model aliases first when configured in model_map.
	if len(a.Cfg.ModelMap) > 0 {
		standardClaude := []struct {
			id      string
			keyword string
		}{
			{id: "claude-opus-4-6", keyword: "opus"},
			{id: "claude-sonnet-4-6", keyword: "sonnet"},
			{id: "claude-haiku-4-5", keyword: "haiku"},
		}
		for _, cm := range standardClaude {
			mapped := a.mapModelName(cm.id)
			if mapped != cm.id && !seen[cm.id] {
				seen[cm.id] = true
				data = append(data, map[string]any{
					"id":          cm.id,
					"object":      "model",
					"created":     1700000000,
					"owned_by":    "anthropic",
					"description": fmt.Sprintf("Mapped to %s", mapped),
				})
			}
		}

		keys := make([]string, 0, len(a.Cfg.ModelMap))
		for k := range a.Cfg.ModelMap {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			target := a.Cfg.ModelMap[k]
			if k == "" || target == "" || seen[k] || !strings.Contains(k, "-") {
				continue
			}
			seen[k] = true
			data = append(data, map[string]any{
				"id":          k,
				"object":      "model",
				"created":     1700000000,
				"owned_by":    "anthropic",
				"description": fmt.Sprintf("Mapped to %s", target),
			})
		}
	}

	for name, m := range models.MODELS {
		if seen[name] {
			continue
		}
		seen[name] = true
		data = append(data, map[string]any{
			"id":          name,
			"object":      "model",
			"created":     1700000000,
			"owned_by":    "google",
			"description": m.Desc,
		})
	}
	for _, dm := range a.dynamicModels() {
		if seen[dm.Name] {
			continue
		}
		seen[dm.Name] = true
		data = append(data, map[string]any{
			"id":          dm.Name,
			"object":      "model",
			"created":     1700000000,
			"owned_by":    "google",
			"description": dm.Desc,
		})
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
	})
}

func (a *App) handleGoogleModels(w http.ResponseWriter, r *http.Request) {
	var modelList []map[string]any
	for name, m := range models.MODELS {
		modelList = append(modelList, map[string]any{
			"name":                       "models/" + name,
			"displayName":                name,
			"description":                m.Desc,
			"supportedGenerationMethods": []string{"generateContent", "streamGenerateContent"},
		})
	}
	for _, dm := range a.dynamicModels() {
		modelList = append(modelList, map[string]any{
			"name":                       "models/" + dm.Name,
			"displayName":                dm.Name,
			"description":                dm.Desc,
			"supportedGenerationMethods": []string{"generateContent", "streamGenerateContent"},
		})
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"models": modelList,
	})
}

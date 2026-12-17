package server

import (
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/ikhsan3adi/gemini-web2api/internal/aistudio"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
)

const modelCreatedAt = "2026-01-01T00:00:00Z"

var claudeDisplayNames = map[string]string{
	"claude-opus-4-6":   "Claude Opus 4.6",
	"claude-sonnet-4-6": "Claude Sonnet 4.6",
	"claude-haiku-4-5":  "Claude Haiku 4.5",
}

func modelDisplayName(id string) string {
	if d, ok := claudeDisplayNames[id]; ok {
		return d
	}
	return id
}

func buildModelObject(id, display, ownedBy, desc string) map[string]any {
	if display == "" {
		display = modelDisplayName(id)
	}
	return map[string]any{
		"id":           id,
		"type":         "model",
		"object":       "model",
		"display_name": display,
		"created_at":   modelCreatedAt,
		"created":      1700000000,
		"owned_by":     ownedBy,
		"description":  desc,
	}
}

func (a *App) lookupKnownModel(id string) (ownedBy, desc string, ok bool) {
	baseID := id
	if idx := strings.LastIndex(id, "@think="); idx != -1 {
		baseID = id[:idx]
	}

	if m, exists := models.MODELS[baseID]; exists {
		return "google", m.Desc, true
	}
	for _, dm := range a.dynamicModels() {
		if strings.EqualFold(dm.Name, baseID) {
			return "google", dm.Desc, true
		}
	}
	if mapped := a.mapModelName(id); mapped != id {
		return "anthropic", fmt.Sprintf("Mapped to %s", mapped), true
	}
	if a.AIStudio != nil && a.AIStudio.Enabled() && aistudio.IsHaikuModel(id) {
		return "anthropic", "Routed to Google AI Studio", true
	}
	return "", "", false
}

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
	ownedBy, desc, ok := a.lookupKnownModel(id)
	if !ok {
		writeAnthropicError(w, http.StatusNotFound, "not_found_error", fmt.Sprintf("model: %s", id))
		return
	}
	writeJSON(w, http.StatusOK, buildModelObject(id, modelDisplayName(id), ownedBy, desc))
}

func (a *App) handleModels(w http.ResponseWriter, r *http.Request) {
	data := make([]map[string]any, 0)
	seen := make(map[string]bool)

	// Expose mapped Claude model aliases first when configured in model_map.
	if len(a.Cfg.ModelMap) > 0 {
		standardClaude := []string{
			"claude-opus-4-6",
			"claude-sonnet-4-6",
			"claude-haiku-4-5",
		}
		for _, id := range standardClaude {
			mapped := a.mapModelName(id)
			if mapped != id && !seen[id] {
				seen[id] = true
				data = append(data, buildModelObject(id, modelDisplayName(id), "anthropic", fmt.Sprintf("Mapped to %s", mapped)))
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
			data = append(data, buildModelObject(k, modelDisplayName(k), "anthropic", fmt.Sprintf("Mapped to %s", target)))
		}
	}

	staticNames := make([]string, 0, len(models.MODELS))
	for name := range models.MODELS {
		staticNames = append(staticNames, name)
	}
	sort.Strings(staticNames)
	for _, name := range staticNames {
		if seen[name] {
			continue
		}
		seen[name] = true
		data = append(data, buildModelObject(name, name, "google", models.MODELS[name].Desc))
	}
	for _, dm := range a.dynamicModels() {
		if seen[dm.Name] {
			continue
		}
		seen[dm.Name] = true
		data = append(data, buildModelObject(dm.Name, dm.Name, "google", dm.Desc))
	}

	var firstID, lastID any
	if len(data) > 0 {
		firstID = data[0]["id"]
		lastID = data[len(data)-1]["id"]
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"object":   "list",
		"data":     data,
		"has_more": false,
		"first_id": firstID,
		"last_id":  lastID,
	})
}
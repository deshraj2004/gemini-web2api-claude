package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/ikhsan3adi/gemini-web2api/internal/format"
	"github.com/ikhsan3adi/gemini-web2api/internal/gemini"
	"github.com/ikhsan3adi/gemini-web2api/internal/models"
	"github.com/ikhsan3adi/gemini-web2api/internal/multimodal"
)

func setModelHeaders(w http.ResponseWriter, resolved models.Resolved) {
	w.Header().Set("X-Resolved-Model", resolved.Name)
	if resolved.Fallback {
		w.Header().Set("X-Model-Fallback", "true")
	}
}

func (a *App) mapModelName(modelName string) string {
	if len(a.Cfg.ModelMap) == 0 || modelName == "" {
		return modelName
	}

	baseName := modelName
	thinkSuffix := ""
	if idx := strings.LastIndex(modelName, "@think="); idx != -1 {
		baseName = modelName[:idx]
		thinkSuffix = modelName[idx:]
	}

	// 1. Exact match first.
	if target, ok := a.Cfg.ModelMap[baseName]; ok && target != "" {
		if thinkSuffix != "" && !strings.Contains(target, "@think=") {
			return target + thinkSuffix
		}
		return target
	}

	// 2. Deterministic longest-key-first case-insensitive match.
	keys := make([]string, 0, len(a.Cfg.ModelMap))
	for k := range a.Cfg.ModelMap {
		if k != "" {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool {
		if len(keys[i]) != len(keys[j]) {
			return len(keys[i]) > len(keys[j])
		}
		return keys[i] < keys[j]
	})

	lower := strings.ToLower(baseName)
	for _, k := range keys {
		target := a.Cfg.ModelMap[k]
		if target == "" {
			continue
		}
		if strings.Contains(lower, strings.ToLower(k)) {
			if thinkSuffix != "" && !strings.Contains(target, "@think=") {
				return target + thinkSuffix
			}
			return target
		}
	}

	return modelName
}

// resolveModelQuiet resolves a requested model name without emitting mapping logs
// (used by lightweight endpoints like /v1/messages/count_tokens).
func (a *App) resolveModelQuiet(modelName string) (models.Resolved, error) {
	mapped := a.mapModelName(modelName)
	return models.Resolve(mapped, a.Cfg.DefaultModel, a.dynamicModels()...)
}

// resolveModel resolves a requested model name against configured model_map,
// the static registry, and the models discovered from the authenticated account roster.
func (a *App) resolveModel(modelName string) (models.Resolved, error) {
	mapped := a.mapModelName(modelName)
	res, err := models.Resolve(mapped, a.Cfg.DefaultModel, a.dynamicModels()...)
	if err == nil && mapped != modelName && a.Logf != nil {
		a.Logf("Model mapped: %s -> %s (mode=%d, think=%d, fallback=%v)", modelName, res.Name, res.Mode, res.Think, res.Fallback)
	}
	return res, err
}

// dynamicModels returns the models discovered from the account roster that are
// not already covered by the static registry. Static entries always win.
func (a *App) dynamicModels() []models.DynamicModel {
	if a.Gem == nil {
		return nil
	}
	return dynamicModelsFrom(a.Gem.DiscoveredModels())
}

func dynamicModelsFrom(discovered []gemini.DiscoveredModel) []models.DynamicModel {
	out := make([]models.DynamicModel, 0, len(discovered))
	seen := make(map[string]bool, len(discovered))
	for _, dm := range discovered {
		name, ok := models.DynamicNameFromDisplay(dm.Display)
		if !ok {
			continue
		}
		if _, exists := models.MODELS[name]; exists || seen[name] {
			continue
		}
		seen[name] = true
		desc := dm.Desc
		if desc == "" {
			desc = dm.Display
		}
		out = append(out, models.DynamicModel{
			Name:   name,
			Ticket: dm.ID,
			Desc:   desc,
			Mode:   dm.Number,
		})
	}
	return out
}

func writeJSON(w http.ResponseWriter, status int, data any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)

	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(data)
}

func marshalNoEscapeHTML(data any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(data); err != nil {
		return nil, err
	}
	b := buf.Bytes()
	if len(b) > 0 && b[len(b)-1] == '\n' {
		b = b[:len(b)-1]
	}
	return b, nil
}

func startSSE(w http.ResponseWriter) bool {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)

	flusher, ok := w.(http.Flusher)
	if ok {
		flusher.Flush()
	}
	return ok
}

func writeSSEData(w http.ResponseWriter, data any) error {
	enc, err := marshalNoEscapeHTML(data)
	if err != nil {
		return err
	}

	_, err = fmt.Fprintf(w, "data: %s\n\n", string(enc))
	if err != nil {
		return err
	}

	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
	return nil
}

func writeSSEEvent(w http.ResponseWriter, event string, data any) error {
	enc, err := marshalNoEscapeHTML(data)
	if err != nil {
		return err
	}

	_, err = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, string(enc))
	if err != nil {
		return err
	}

	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
	return nil
}

func writeSSEDone(w http.ResponseWriter) error {
	_, err := fmt.Fprintf(w, "data: [DONE]\n\n")
	if err != nil {
		return err
	}
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
	return nil
}

func (a *App) uploadImages(images []format.Image) ([]string, error) {
	if len(images) == 0 {
		return nil, nil
	}

	var tokens multimodal.PageTokens
	if a.Tokens != nil {
		tokens = a.Tokens.Get()
	}
	var fileRefs []string

	var requester gemini.Requester
	if a.Gem != nil {
		requester = a.Gem.HTTP
	}
	if requester == nil {
		if a.HTTPClient != nil {
			requester = a.HTTPClient
		} else {
			requester = createHTTPClient(a.Cfg)
		}
	}

	for i, img := range images {
		data := img.Data

		// If image has URL but no data, fetch the bytes first.
		if len(data) == 0 && img.URL != "" {
			fetched, err := multimodal.FetchImageBytes(requester, img.URL)
			if err != nil {
				return nil, fmt.Errorf("image %d fetch failed: %w", i, err)
			}
			if len(fetched) == 0 {
				return nil, fmt.Errorf("image %d fetch returned empty data", i)
			}
			data = fetched
		}

		if len(data) == 0 {
			return nil, fmt.Errorf("image %d has no data", i)
		}

		// Detect MIME from magic bytes if not set or generic.
		mime := img.MIME
		if mime == "" || mime == "image/png" {
			if len(data) >= 5 && string(data[:5]) == "%PDF-" {
				mime = "application/pdf"
			} else {
				mime = multimodal.DetectImageMime(data)
			}
		}

		var cookies *gemini.CookieCache
		if a.Gem != nil {
			cookies = a.Gem.Cookies
		}
		ref, err := multimodal.UploadImage(requester, tokens, data, mime, cookies, a.Cfg.AuthUser)
		if err != nil {
			return nil, fmt.Errorf("image %d upload failed: %w", i, err)
		}
		if ref == "" {
			return nil, fmt.Errorf("image %d upload returned empty reference", i)
		}
		fileRefs = append(fileRefs, ref)
	}

	if len(fileRefs) == 0 {
		return nil, nil
	}
	return fileRefs, nil
}
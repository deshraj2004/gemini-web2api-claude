package server

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
)

type sseFrame struct {
	Event string
	Data  map[string]any
}

func parseSSEFrames(t *testing.T, raw string) []sseFrame {
	t.Helper()
	var frames []sseFrame
	scanner := bufio.NewScanner(strings.NewReader(raw))
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	var curEvent string
	var curData strings.Builder
	flush := func() {
		if curEvent == "" && curData.Len() == 0 {
			return
		}
		var payload map[string]any
		dataStr := strings.TrimSpace(curData.String())
		if dataStr != "" {
			if err := json.Unmarshal([]byte(dataStr), &payload); err != nil {
				t.Fatalf("invalid SSE JSON for event %q: %v (raw=%q)", curEvent, err, dataStr)
			}
		}
		frames = append(frames, sseFrame{Event: curEvent, Data: payload})
		curEvent = ""
		curData.Reset()
	}

	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			flush()
			continue
		}
		if strings.HasPrefix(line, "event:") {
			curEvent = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
		} else if strings.HasPrefix(line, "data:") {
			if curData.Len() > 0 {
				curData.WriteByte('\n')
			}
			curData.WriteString(strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan SSE error: %v", err)
	}
	flush()
	return frames
}

func makeRealPNGBase64(t *testing.T) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 4, 4))
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			img.Set(x, y, color.RGBA{R: 220, G: 40, B: 80, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode png: %v", err)
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}

func makeRealPDFBase64() string {
	pdf := "%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n3 0 obj<</Type/Page/MediaBox[0 0 200 200]/Parent 2 0 R>>endobj\nxref\n0 4\n0000000000 65535 f \ntrailer<</Size 4/Root 1 0 R>>\nstartxref\n0\n%%EOF\n"
	return base64.StdEncoding.EncodeToString([]byte(pdf))
}

func doHTTPJSON(t *testing.T, method, url, body string, headers map[string]string) (*http.Response, []byte) {
	t.Helper()
	var reader io.Reader
	if body != "" {
		reader = strings.NewReader(body)
	}
	req, err := http.NewRequest(method, url, reader)
	if err != nil {
		t.Fatalf("new request %s %s: %v", method, url, err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("do request %s %s: %v", method, url, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response %s %s: %v", method, url, err)
	}
	return resp, raw
}

func TestLiveIntegrationPlainTextAndUtilityRoutes(t *testing.T) {
	origInterval := sseKeepAliveInterval
	sseKeepAliveInterval = 20 * time.Millisecond
	defer func() { sseKeepAliveInterval = origInterval }()

	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.RawQuery, "alt=sse") {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello \"}]}}]}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			time.Sleep(55 * time.Millisecond)
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"world!\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":12,\"candidatesTokenCount\":4}}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Plain reply"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":11,"candidatesTokenCount":3}}`))
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.APIKeys = []string{"sk-live-test"}
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaLiveKey"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioFallbackToWeb = false

	app := newTestApp(cfg)
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		f1 := `[["wrb.fr",null,"[null,[\"c_live\",\"r_live\"],null,null,[[\"rc_live\",[\"Web \"]]]]"]]`
		f2 := `[["wrb.fr",null,"[null,[\"c_live\",\"r_live\"],null,null,[[\"rc_live\",[\"Web reply\"]]]]"]]`
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + f1 + "\n" + f2 + "\n")),
		}, nil
	})

	ts := httptest.NewServer(app.Handler())
	defer ts.Close()

	authHdr := map[string]string{
		"x-api-key":         "sk-live-test",
		"anthropic-version": "2023-06-01",
	}

	// 1. GET /api/hello and HEAD /api/hello (unauthenticated health checks)
	resp, body := doHTTPJSON(t, http.MethodGet, ts.URL+"/api/hello", "", nil)
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(body), `"hello"`) {
		t.Fatalf("GET /api/hello failed: %d %s", resp.StatusCode, string(body))
	}
	respHead, bodyHead := doHTTPJSON(t, http.MethodHead, ts.URL+"/api/hello", "", nil)
	if respHead.StatusCode != http.StatusOK || len(bodyHead) != 0 {
		t.Fatalf("HEAD /api/hello failed: %d %q", respHead.StatusCode, string(bodyHead))
	}

	// 2. GET /v1/models and GET /v1/models/{id}
	respModels, bodyModels := doHTTPJSON(t, http.MethodGet, ts.URL+"/v1/models", "", authHdr)
	if respModels.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/models failed: %d %s", respModels.StatusCode, string(bodyModels))
	}
	var modelsList struct {
		Object  string           `json:"object"`
		Data    []map[string]any `json:"data"`
		HasMore bool             `json:"has_more"`
		FirstID string           `json:"first_id"`
		LastID  string           `json:"last_id"`
	}
	if err := json.Unmarshal(bodyModels, &modelsList); err != nil {
		t.Fatalf("unmarshal /v1/models: %v", err)
	}
	if modelsList.Object != "list" || modelsList.HasMore || len(modelsList.Data) == 0 || modelsList.FirstID == "" || modelsList.LastID == "" {
		t.Fatalf("unexpected /v1/models payload: %+v", modelsList)
	}

	respOneModel, bodyOneModel := doHTTPJSON(t, http.MethodGet, ts.URL+"/v1/models/claude-sonnet-4-6", "", authHdr)
	if respOneModel.StatusCode != http.StatusOK || !strings.Contains(string(bodyOneModel), `"claude-sonnet-4-6"`) {
		t.Fatalf("GET /v1/models/claude-sonnet-4-6 failed: %d %s", respOneModel.StatusCode, string(bodyOneModel))
	}
	respMissingModel, bodyMissingModel := doHTTPJSON(t, http.MethodGet, ts.URL+"/v1/models/does-not-exist", "", authHdr)
	if respMissingModel.StatusCode != http.StatusNotFound || !strings.Contains(string(bodyMissingModel), `"not_found_error"`) {
		t.Fatalf("GET /v1/models/does-not-exist expected 404 not_found_error, got %d %s", respMissingModel.StatusCode, string(bodyMissingModel))
	}

	// 3. POST /v1/messages/count_tokens
	countBody := `{"model":"claude-sonnet-4-6","system":[{"type":"text","text":"Be concise","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"Count these tokens please"}]}`
	respCount, bodyCount := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages/count_tokens", countBody, authHdr)
	if respCount.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/messages/count_tokens failed: %d %s", respCount.StatusCode, string(bodyCount))
	}
	var countJSON map[string]int
	if err := json.Unmarshal(bodyCount, &countJSON); err != nil || countJSON["input_tokens"] <= 0 {
		t.Fatalf("unexpected count_tokens body: %s (err=%v)", string(bodyCount), err)
	}

	// 4. Plain text stream: false (Gemini Web + AI Studio)
	nonStreamReq := `{"model":"claude-haiku-4-5","max_tokens":128,"stream":false,"messages":[{"role":"user","content":"Say hello"}]}`
	respNonStream, bodyNonStream := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", nonStreamReq, authHdr)
	if respNonStream.StatusCode != http.StatusOK {
		t.Fatalf("non-stream /v1/messages failed: %d %s", respNonStream.StatusCode, string(bodyNonStream))
	}
	var msgResp map[string]any
	if err := json.Unmarshal(bodyNonStream, &msgResp); err != nil {
		t.Fatalf("invalid message json: %v", err)
	}
	if !strings.HasPrefix(fmt.Sprint(msgResp["id"]), "msg_") || msgResp["type"] != "message" || msgResp["role"] != "assistant" || msgResp["stop_reason"] != "end_turn" {
		t.Fatalf("unexpected non-stream message shape: %v", msgResp)
	}
	contentArr, _ := msgResp["content"].([]any)
	if len(contentArr) != 1 || contentArr[0].(map[string]any)["text"] != "Plain reply" {
		t.Fatalf("unexpected non-stream content: %v", msgResp["content"])
	}

	nonStreamWebReq := `{"model":"claude-sonnet-4-6","max_tokens":128,"stream":false,"messages":[{"role":"user","content":"Say hello"}]}`
	respWeb, bodyWeb := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", nonStreamWebReq, authHdr)
	if respWeb.StatusCode != http.StatusOK || !strings.Contains(string(bodyWeb), `"Web reply"`) {
		t.Fatalf("non-stream Gemini Web failed: %d %s", respWeb.StatusCode, string(bodyWeb))
	}

	// 5. Plain text stream: true exact SSE event sequence + ping
	streamReq := `{"model":"claude-haiku-4-5","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"Stream hello"}]}`
	respStream, bodyStream := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", streamReq, authHdr)
	if respStream.StatusCode != http.StatusOK {
		t.Fatalf("stream /v1/messages failed: %d %s", respStream.StatusCode, string(bodyStream))
	}
	if ct := respStream.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("expected text/event-stream Content-Type, got %q", ct)
	}
	frames := parseSSEFrames(t, string(bodyStream))
	if len(frames) < 7 {
		t.Fatalf("expected at least 7 SSE frames (with ping), got %d: %s", len(frames), string(bodyStream))
	}
	if frames[0].Event != "message_start" {
		t.Fatalf("expected first event message_start, got %q", frames[0].Event)
	}
	if frames[1].Event != "content_block_start" {
		t.Fatalf("expected second event content_block_start, got %q", frames[1].Event)
	}
	var gotPing, gotStop, gotMsgDelta, gotMsgStop bool
	var streamedText strings.Builder
	var lastNonPing string
	for _, fr := range frames {
		switch fr.Event {
		case "ping":
			gotPing = true
		case "content_block_delta":
			if gotStop {
				t.Fatalf("content_block_delta appeared after content_block_stop")
			}
			delta, _ := fr.Data["delta"].(map[string]any)
			streamedText.WriteString(fmt.Sprint(delta["text"]))
			lastNonPing = fr.Event
		case "content_block_stop":
			gotStop = true
			lastNonPing = fr.Event
		case "message_delta":
			if !gotStop {
				t.Fatalf("message_delta appeared before content_block_stop")
			}
			delta, _ := fr.Data["delta"].(map[string]any)
			if delta["stop_reason"] != "end_turn" {
				t.Fatalf("expected stop_reason=end_turn, got %v", delta["stop_reason"])
			}
			gotMsgDelta = true
			lastNonPing = fr.Event
		case "message_stop":
			if !gotMsgDelta {
				t.Fatalf("message_stop appeared before message_delta")
			}
			gotMsgStop = true
			lastNonPing = fr.Event
		}
	}
	if !gotPing || !gotStop || !gotMsgDelta || !gotMsgStop || lastNonPing != "message_stop" {
		t.Fatalf("incomplete SSE sequence (ping=%v stop=%v msgDelta=%v msgStop=%v):\n%s",
			gotPing, gotStop, gotMsgDelta, gotMsgStop, string(bodyStream))
	}
	if streamedText.String() != "Hello world!" {
		t.Fatalf("expected streamed text 'Hello world!', got %q", streamedText.String())
	}
}

func TestLiveIntegrationMultimodalPNGAndPDF(t *testing.T) {
	pngB64 := makeRealPNGBase64(t)
	pdfB64 := makeRealPDFBase64()

	var (
		seenModels   []string
		seenPNGPart  bool
		seenPDFPart  bool
		uploadCounts atomic.Int32
	)
	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		parts := strings.Split(r.URL.Path, "/models/")
		if len(parts) == 2 {
			seenModels = append(seenModels, strings.Split(parts[1], ":")[0])
		}
		rawBody, _ := io.ReadAll(r.Body)
		bodyStr := string(rawBody)
		if strings.Contains(bodyStr, `"mimeType":"image/png"`) {
			seenPNGPart = true
		}
		if strings.Contains(bodyStr, `"mimeType":"application/pdf"`) {
			seenPDFPart = true
		}
		if strings.Contains(r.URL.RawQuery, "alt=sse") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"PNG+PDF stream ok\"}]},\"finishReason\":\"STOP\"}]}\n\n"))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"PNG+PDF json ok"}]},"finishReason":"STOP"}]}`))
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaLiveMedia"}
	cfg.AIStudioHaikuModels = []string{"gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-2.5-flash"}
	cfg.AIStudioFallbackToWeb = false

	app := newTestApp(cfg)
	// First verify Gemini Web uploads both PNG and PDF when healthy, then simulate failure -> AI Studio fallback.
	var webFail atomic.Bool
	app.Gem.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if webFail.Load() {
			return &http.Response{
				StatusCode: http.StatusBadGateway,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader("web multimodal error")),
			}, nil
		}
		if strings.Contains(req.URL.Host, "content-push") {
			if req.Header.Get("X-Goog-Upload-Command") == "start" {
				hdr := make(http.Header)
				hdr.Set("X-Goog-Upload-URL", "https://content-push.googleapis.com/upload/part")
				return &http.Response{StatusCode: http.StatusOK, Header: hdr, Body: io.NopCloser(strings.NewReader(""))}, nil
			}
			idx := uploadCounts.Add(1)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(fmt.Sprintf("/contrib_service/ref_%d", idx))),
			}, nil
		}
		raw, _ := io.ReadAll(req.Body)
		decoded, _ := url.QueryUnescape(string(raw))
		if !strings.Contains(decoded, "/contrib_service/ref_1") || !strings.Contains(decoded, "/contrib_service/ref_2") {
			t.Errorf("expected both PNG and PDF fileRefs in Gemini Web body, got: %s", decoded)
		}
		frame := `[["wrb.fr",null,"[null,[\"c_mm\",\"r_mm\"],null,null,[[\"rc_mm\",[\"Web PNG+PDF ok\"]]]]"]]`
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(")]}'\n\n" + frame + "\n")),
		}, nil
	})

	ts := httptest.NewServer(app.Handler())
	defer ts.Close()

	makePayload := func(model string, stream bool) string {
		return fmt.Sprintf(`{
			"model": %q,
			"max_tokens": 256,
			"stream": %v,
			"messages": [{
				"role": "user",
				"content": [
					{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": %q}},
					{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": %q}},
					{"type": "text", "text": "Inspect both PNG and PDF."}
				]
			}]
		}`, model, stream, pngB64, pdfB64)
	}

	// 1. Gemini Web direct success with PNG + PDF
	respWeb, bodyWeb := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", makePayload("claude-sonnet-4-6", false), nil)
	if respWeb.StatusCode != http.StatusOK || !strings.Contains(string(bodyWeb), "Web PNG+PDF ok") {
		t.Fatalf("Gemini Web PNG+PDF failed: %d %s", respWeb.StatusCode, string(bodyWeb))
	}
	if uploadCounts.Load() != 2 {
		t.Fatalf("expected 2 uploads (PNG+PDF) to Gemini Web, got %d", uploadCounts.Load())
	}

	// 2. Gemini Web fails -> AI Studio fallback (stream: false), skipping Gemma for PDF
	webFail.Store(true)
	seenModels = nil
	seenPNGPart, seenPDFPart = false, false
	respFB, bodyFB := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", makePayload("claude-sonnet-4-6", false), nil)
	if respFB.StatusCode != http.StatusOK || !strings.Contains(string(bodyFB), "PNG+PDF json ok") {
		t.Fatalf("non-stream fallback failed: %d %s", respFB.StatusCode, string(bodyFB))
	}
	if !seenPNGPart || !seenPDFPart {
		t.Fatalf("expected both PNG and PDF inlineData in AI Studio fallback (png=%v pdf=%v)", seenPNGPart, seenPDFPart)
	}
	for _, m := range seenModels {
		if strings.HasPrefix(m, "gemma") {
			t.Fatalf("PDF request must skip gemma models, saw %v", seenModels)
		}
	}

	// 3. Gemini Web fails -> AI Studio fallback (stream: true), skipping Gemma for PDF
	seenModels = nil
	seenPNGPart, seenPDFPart = false, false
	respFBS, bodyFBS := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", makePayload("claude-sonnet-4-6", true), nil)
	if respFBS.StatusCode != http.StatusOK || !strings.Contains(string(bodyFBS), "PNG+PDF stream ok") || !strings.Contains(string(bodyFBS), "event: message_stop") {
		t.Fatalf("stream fallback failed: %d %s", respFBS.StatusCode, string(bodyFBS))
	}
	if !seenPNGPart || !seenPDFPart {
		t.Fatalf("expected both PNG and PDF inlineData in AI Studio stream fallback (png=%v pdf=%v)", seenPNGPart, seenPDFPart)
	}
	for _, m := range seenModels {
		if strings.HasPrefix(m, "gemma") {
			t.Fatalf("PDF stream request must skip gemma models, saw %v", seenModels)
		}
	}
}

func TestLiveIntegrationComplexMCPToolsAndRoundTrip(t *testing.T) {
	pngB64 := makeRealPNGBase64(t)
	var turnCount atomic.Int32
	var turn1ReqBody, turn2ReqBody string

	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		n := turnCount.Add(1)
		if n == 1 {
			turn1ReqBody = string(raw)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"functionCall":{"name":"mcp_complex_tool","args":{"target":{"path":"/tmp/x.txt","mode":"read"}}},"thoughtSignature":"sig_mcp_turn1"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":15}}`))
			return
		}
		turn2ReqBody = string(raw)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Handled tool error and inspected image."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":140,"candidatesTokenCount":10}}`))
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaLiveTools"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioStripTools = false
	cfg.AIStudioFallbackToWeb = false

	app := newTestApp(cfg)
	ts := httptest.NewServer(app.Handler())
	defer ts.Close()

	// Build 36 tools including complex MCP schema keywords ($schema, additionalProperties, anyOf, $defs/$ref, nested objects).
	tools := make([]map[string]any, 0, 36)
	tools = append(tools, map[string]any{
		"name":        "mcp_complex_tool",
		"description": "Complex MCP schema test",
		"input_schema": map[string]any{
			"$schema":              "https://json-schema.org/draft/2020-12/schema",
			"type":                 "object",
			"additionalProperties": false,
			"$defs": map[string]any{
				"TargetSpec": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"properties": map[string]any{
						"path": map[string]any{"type": "string"},
						"mode": map[string]any{
							"anyOf": []any{
								map[string]any{"type": "string", "enum": []string{"read", "stat"}},
								map[string]any{"type": "null"},
							},
						},
					},
					"required": []string{"path"},
				},
			},
			"properties": map[string]any{
				"target": map[string]any{"$ref": "#/$defs/TargetSpec"},
				"meta":   map[string]any{"type": "object", "additionalProperties": true},
			},
			"required": []string{"target"},
		},
	})
	for i := 1; i < 36; i++ {
		tools = append(tools, map[string]any{
			"name":        fmt.Sprintf("mcp_extra_%02d", i),
			"description": "Extra MCP tool",
			"input_schema": map[string]any{
				"$schema":              "http://json-schema.org/draft-07/schema#",
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"id": map[string]any{"type": "string"},
				},
			},
		})
	}

	turn1Payload, _ := json.Marshal(map[string]any{
		"model":      "claude-haiku-4-5",
		"max_tokens": 512,
		"tools":      tools,
		"messages": []any{
			map[string]any{"role": "user", "content": "Inspect /tmp/x.txt"},
		},
	})

	resp1, body1 := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", string(turn1Payload), nil)
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("turn 1 failed: %d %s", resp1.StatusCode, string(body1))
	}

	// Verify schema sanitizer stripped rejected JSON Schema keywords across all 36 tools.
	for _, forbidden := range []string{`"$schema"`, `"additionalProperties"`, `"$defs"`, `"$ref"`} {
		if strings.Contains(turn1ReqBody, forbidden) {
			t.Fatalf("forbidden schema keyword %s leaked to AI Studio: %s", forbidden, turn1ReqBody)
		}
	}
	if !strings.Contains(turn1ReqBody, `"mcp_extra_35"`) || !strings.Contains(turn1ReqBody, `"mcp_complex_tool"`) {
		t.Fatalf("expected all 36 tools forwarded in functionDeclarations")
	}

	var parsedTurn1 struct {
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type  string         `json:"type"`
			ID    string         `json:"id"`
			Name  string         `json:"name"`
			Input map[string]any `json:"input"`
		} `json:"content"`
	}
	if err := json.Unmarshal(body1, &parsedTurn1); err != nil {
		t.Fatalf("unmarshal turn 1: %v", err)
	}
	if parsedTurn1.StopReason != "tool_use" || len(parsedTurn1.Content) == 0 || parsedTurn1.Content[0].Type != "tool_use" {
		t.Fatalf("expected tool_use response, got %s", string(body1))
	}
	toolID := parsedTurn1.Content[0].ID

	// Turn 2: send tool_result with is_error: true AND a real PNG image inside tool_result content.
	turn2Payload, _ := json.Marshal(map[string]any{
		"model":      "claude-haiku-4-5",
		"max_tokens": 512,
		"tools":      tools,
		"messages": []any{
			map[string]any{"role": "user", "content": "Inspect /tmp/x.txt"},
			map[string]any{
				"role": "assistant",
				"content": []any{
					map[string]any{
						"type":  "tool_use",
						"id":    toolID,
						"name":  "mcp_complex_tool",
						"input": parsedTurn1.Content[0].Input,
					},
				},
			},
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{
						"type":        "tool_result",
						"tool_use_id": toolID,
						"is_error":    true,
						"content": []any{
							map[string]any{"type": "text", "text": "permission denied reading /tmp/x.txt"},
							map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": pngB64}},
						},
					},
				},
			},
		},
	})

	resp2, body2 := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", string(turn2Payload), nil)
	if resp2.StatusCode != http.StatusOK || !strings.Contains(string(body2), "Handled tool error and inspected image.") {
		t.Fatalf("turn 2 failed: %d %s", resp2.StatusCode, string(body2))
	}
	if !strings.Contains(turn2ReqBody, `"thoughtSignature":"sig_mcp_turn1"`) {
		t.Fatalf("expected thoughtSignature preserved on turn 2, got: %s", turn2ReqBody)
	}
	if !strings.Contains(turn2ReqBody, `"functionResponse"`) || !strings.Contains(turn2ReqBody, `"is_error":true`) {
		t.Fatalf("expected functionResponse with is_error:true on turn 2, got: %s", turn2ReqBody)
	}
	if !strings.Contains(turn2ReqBody, `"mimeType":"image/png"`) {
		t.Fatalf("expected image/png inlineData from tool_result on turn 2, got: %s", turn2ReqBody)
	}
}

func TestLiveIntegrationAuthValidationAndUpstreamErrors(t *testing.T) {
	var upstreamMode atomic.Int32
	aiStudioSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch upstreamMode.Load() {
		case 1:
			w.Header().Set("Retry-After", "9")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"code":429,"message":"quota exceeded"}}`))
		case 2:
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":400,"message":"invalid argument: bad image"}}`))
		case 3:
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"code":503,"message":"backend overloaded"}}`))
		case 4:
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Partial chunk \"}]}}]}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			_, _ = w.Write([]byte("data: {\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"stream dropped mid-flight\"}}\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
		default:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"Auth ok"}]},"finishReason":"STOP"}]}`))
		}
	}))
	defer aiStudioSrv.Close()

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.APIKeys = []string{"sk-verify-123"}
	cfg.AIStudioBaseURL = aiStudioSrv.URL
	cfg.AIStudioAPIKeys = []string{"AIzaLiveErr"}
	cfg.AIStudioHaikuModels = []string{"gemini-2.5-flash"}
	cfg.AIStudioFallbackToWeb = false

	app := newTestApp(cfg)
	ts := httptest.NewServer(app.Handler())
	defer ts.Close()

	assertErrShape := func(t *testing.T, status int, body []byte, wantStatus int, wantErrType string) {
		t.Helper()
		if status != wantStatus {
			t.Fatalf("expected HTTP %d, got %d: %s", wantStatus, status, string(body))
		}
		var parsed map[string]any
		if err := json.Unmarshal(body, &parsed); err != nil {
			t.Fatalf("invalid error JSON: %v (%s)", err, string(body))
		}
		errObj, _ := parsed["error"].(map[string]any)
		if parsed["type"] != "error" || errObj["type"] != wantErrType {
			t.Fatalf("expected error type %q, got %v", wantErrType, parsed)
		}
	}

	validPayload := `{"model":"claude-haiku-4-5","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`

	// 1. Auth: missing, invalid x-api-key, invalid Bearer -> 401 authentication_error
	rMissing, bMissing := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, nil)
	assertErrShape(t, rMissing.StatusCode, bMissing, http.StatusUnauthorized, "authentication_error")

	rBadKey, bBadKey := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, map[string]string{"x-api-key": "wrong"})
	assertErrShape(t, rBadKey.StatusCode, bBadKey, http.StatusUnauthorized, "authentication_error")

	rBadBearer, bBadBearer := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, map[string]string{"Authorization": "Bearer wrong"})
	assertErrShape(t, rBadBearer.StatusCode, bBadBearer, http.StatusUnauthorized, "authentication_error")

	// Valid x-api-key and Authorization: Bearer both pass
	rGoodKey, _ := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, map[string]string{"x-api-key": "sk-verify-123"})
	if rGoodKey.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 with valid x-api-key, got %d", rGoodKey.StatusCode)
	}
	rGoodBearer, _ := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, map[string]string{"Authorization": "Bearer sk-verify-123"})
	if rGoodBearer.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 with valid Bearer token, got %d", rGoodBearer.StatusCode)
	}

	authHdr := map[string]string{"x-api-key": "sk-verify-123"}

	// 2. Validation 400 cases: empty prompt, missing max_tokens, malformed JSON
	rEmpty, bEmpty := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", `{"model":"claude-haiku-4-5","max_tokens":64,"messages":[{"role":"user","content":"   "}]}`, authHdr)
	assertErrShape(t, rEmpty.StatusCode, bEmpty, http.StatusBadRequest, "invalid_request_error")

	rNoMax, bNoMax := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", `{"model":"claude-haiku-4-5","messages":[{"role":"user","content":"hi"}]}`, authHdr)
	assertErrShape(t, rNoMax.StatusCode, bNoMax, http.StatusBadRequest, "invalid_request_error")

	rBadJSON, bBadJSON := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", `{"model":`, authHdr)
	assertErrShape(t, rBadJSON.StatusCode, bBadJSON, http.StatusBadRequest, "invalid_request_error")

	// 3. Upstream 429 -> rate_limit_error + Retry-After
	upstreamMode.Store(1)
	r429, b429 := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, authHdr)
	assertErrShape(t, r429.StatusCode, b429, http.StatusTooManyRequests, "rate_limit_error")
	if r429.Header.Get("Retry-After") != "9" {
		t.Fatalf("expected Retry-After=9, got %q", r429.Header.Get("Retry-After"))
	}

	// 4. Upstream 400 -> invalid_request_error
	upstreamMode.Store(2)
	r400, b400 := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, authHdr)
	assertErrShape(t, r400.StatusCode, b400, http.StatusBadRequest, "invalid_request_error")

	// 5. Upstream 503 -> 529 overloaded_error
	upstreamMode.Store(3)
	r503, b503 := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", validPayload, authHdr)
	assertErrShape(t, r503.StatusCode, b503, 529, "overloaded_error")

	// 6. Mid-stream SSE event: error
	upstreamMode.Store(4)
	streamPayload := `{"model":"claude-haiku-4-5","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`
	rSSE, bSSE := doHTTPJSON(t, http.MethodPost, ts.URL+"/v1/messages", streamPayload, authHdr)
	if rSSE.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 SSE start, got %d: %s", rSSE.StatusCode, string(bSSE))
	}
	frames := parseSSEFrames(t, string(bSSE))
	var sawDelta, sawErrorEvent bool
	for _, fr := range frames {
		if fr.Event == "content_block_delta" {
			sawDelta = true
		}
		if fr.Event == "error" {
			sawErrorEvent = true
			errObj, _ := fr.Data["error"].(map[string]any)
			if fr.Data["type"] != "error" || errObj["type"] != "overloaded_error" {
				t.Fatalf("expected mid-stream overloaded_error event, got %v", fr.Data)
			}
		}
	}
	if !sawDelta || !sawErrorEvent {
		t.Fatalf("expected both partial delta and mid-stream error event, got:\n%s", string(bSSE))
	}
}

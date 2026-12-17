package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) Do(req *http.Request) (*http.Response, error) {
	return f(req)
}

func makeResponse(status int, body string, headers ...string) *http.Response {
	h := make(http.Header)
	for i := 0; i+1 < len(headers); i += 2 {
		h.Add(headers[i], headers[i+1])
	}
	return &http.Response{
		StatusCode: status,
		Status:     http.StatusText(status),
		Header:     h,
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func makeWrbLine(cid, rid, rcid string, texts ...string) string {
	tArr := make([]any, 0, len(texts))
	for _, t := range texts {
		tArr = append(tArr, t)
	}
	inner := []any{
		nil,
		[]any{cid, rid},
		nil,
		nil,
		[]any{
			[]any{rcid, tArr},
		},
	}
	innerJSON, _ := json.Marshal(inner)
	outer := []any{
		[]any{"wrb.fr", nil, string(innerJSON)},
	}
	outerJSON, _ := json.Marshal(outer)
	return string(outerJSON)
}

func TestBuildBodyWithMetaMultimodalAndTemporaryChats(t *testing.T) {
	cfg := config.Default()
	cfg.TemporaryChats = true
	cfg.XSRFToken = "xsrf_tok"

	refs := []string{
		"/contrib_service/ttl_1d/img.png",
		"",
		"/contrib_service/ttl_1d/img.jpg",
		"/contrib_service/ttl_1d/img.webp",
		"/contrib_service/ttl_1d/img.gif",
		"/contrib_service/ttl_1d/doc.pdf",
	}
	meta := SessionMeta{CID: "c_1", RID: "r_1", RCID: "rc_1"}
	encoded := BuildBodyWithMeta("Describe these files", 3, 4, refs, nil, cfg, meta)

	vals, err := url.ParseQuery(encoded)
	if err != nil {
		t.Fatalf("failed to parse encoded form: %v", err)
	}
	if vals.Get("at") != "xsrf_tok" {
		t.Fatalf("expected XSRF token, got %q", vals.Get("at"))
	}

	var outer []any
	if err := json.Unmarshal([]byte(vals.Get("f.req")), &outer); err != nil || len(outer) < 2 {
		t.Fatalf("invalid outer f.req: %v", err)
	}
	innerStr, _ := outer[1].(string)
	var inner []any
	if err := json.Unmarshal([]byte(innerStr), &inner); err != nil {
		t.Fatalf("invalid inner json: %v", err)
	}

	// Verify all 5 non-empty file refs were attached in order without drops.
	part0, ok := inner[0].([]any)
	if !ok || len(part0) < 4 {
		t.Fatalf("unexpected inner[0]: %#v", inner[0])
	}
	gotRefs, ok := part0[3].([]any)
	if !ok || len(gotRefs) != 5 {
		t.Fatalf("expected 5 non-empty file refs, got %#v", part0[3])
	}
	wantRefs := []string{
		"/contrib_service/ttl_1d/img.png",
		"/contrib_service/ttl_1d/img.jpg",
		"/contrib_service/ttl_1d/img.webp",
		"/contrib_service/ttl_1d/img.gif",
		"/contrib_service/ttl_1d/doc.pdf",
	}
	for i, w := range wantRefs {
		entry, _ := gotRefs[i].([]any)
		if len(entry) != 3 || entry[2] != w {
			t.Fatalf("ref[%d] mismatch: got %#v want %q", i, entry, w)
		}
	}

	// Verify temporary_chats=true sets inner[41]=[1] and inner[45]=1.
	f41, _ := inner[41].([]any)
	if len(f41) != 1 || f41[0] != float64(1) || inner[45] != float64(1) {
		t.Fatalf("temporary_chats=true flags incorrect: inner[41]=%#v inner[45]=%#v", inner[41], inner[45])
	}

	// Verify temporary_chats=false sets inner[41]=[2] and leaves inner[45]=nil.
	cfg.TemporaryChats = false
	encoded2 := BuildBodyWithMeta("Hello", 1, 4, nil, nil, cfg, SessionMeta{})
	vals2, _ := url.ParseQuery(encoded2)
	var outer2 []any
	_ = json.Unmarshal([]byte(vals2.Get("f.req")), &outer2)
	var inner2 []any
	_ = json.Unmarshal([]byte(outer2[1].(string)), &inner2)
	f41_2, _ := inner2[41].([]any)
	if len(f41_2) != 1 || f41_2[0] != float64(2) || inner2[45] != nil {
		t.Fatalf("temporary_chats=false flags incorrect: inner[41]=%#v inner[45]=%#v", inner2[41], inner2[45])
	}
}

func TestParseAndStreamEdgeCases(t *testing.T) {
	// 1. Short response under 200 bytes must NOT be dropped.
	shortLine := makeWrbLine("c1", "r1", "rc1", "OK")
	if len(shortLine) >= 200 {
		t.Fatalf("expected short test line < 200 bytes, got %d", len(shortLine))
	}
	text, meta, err := ExtractResponseWithMeta(")]}'\n\n" + shortLine + "\n")
	if err != nil {
		t.Fatalf("unexpected error on short response: %v", err)
	}
	if text != "OK" || meta.CID != "c1" || meta.RID != "r1" || meta.RCID != "rc1" {
		t.Fatalf("unexpected short extract result: text=%q meta=%+v", text, meta)
	}

	// 2. Empty / HTML login / card-content-only responses must error (never silent empty).
	for _, raw := range []string{
		"",
		"<html><body>Sign in</body></html>",
		makeWrbLine("c1", "r1", "rc1", "http://googleusercontent.com/card_content/0\n"),
	} {
		if got, _, err := ExtractResponseWithMeta(raw); err == nil {
			t.Fatalf("expected error on empty/non-text response %q, got text=%q", raw, got)
		}
	}

	// 3. wrb.fr error frame (index 2 null, index 5 error code) must error.
	errFrame := `[["wrb.fr",null,null,null,null,[1050]]]`
	if _, _, err := ExtractResponseWithMeta(errFrame); err == nil || !strings.Contains(err.Error(), "1050") {
		t.Fatalf("expected wrb.fr error frame error, got %v", err)
	}

	// 4. BardErrorInfo positive and negative codes.
	for _, raw := range []string{`BardErrorInfo [3]`, `BardErrorInfo [-1]`} {
		if _, _, err := ExtractResponseWithMeta(raw); err == nil || !strings.Contains(err.Error(), "BardErrorInfo") {
			t.Fatalf("expected BardErrorInfo error for %q, got %v", raw, err)
		}
	}

	// 5. StreamParser delta calculation + Flush() when final line lacks trailing newline.
	p := NewStreamParser()
	d1, err := p.Feed(makeWrbLine("c2", "r2", "rc2", "Hello") + "\n")
	if err != nil || len(d1) != 1 || d1[0] != "Hello" {
		t.Fatalf("unexpected delta 1: %v, err=%v", d1, err)
	}
	// Final chunk WITHOUT trailing '\n'
	d2, err := p.Feed(makeWrbLine("c2", "r2", "rc2", "Hello world"))
	if err != nil || len(d2) != 0 {
		t.Fatalf("expected buffered line before newline, got %v err=%v", d2, err)
	}
	d3, err := p.Flush()
	if err != nil || len(d3) != 1 || d3[0] != " world" {
		t.Fatalf("expected Flush() to emit final delta, got %v err=%v", d3, err)
	}

	// 6. StreamParser rejects wrb.fr error frame mid-stream.
	pErr := NewStreamParser()
	if _, err := pErr.Feed(errFrame + "\n"); err == nil {
		t.Fatalf("expected StreamParser to fail on wrb.fr error frame")
	}
}

func TestClientEmptyAndErrorPropagationForFallback(t *testing.T) {
	// Verify both non-stream and stream return *UpstreamError on empty/HTML/BardErrorInfo
	// so internal/server triggers Gemini Web -> AI Studio multimodal fallback.
	cases := []struct {
		name string
		body string
	}{
		{"empty_body", ""},
		{"html_login", "<html>Sign in</html>"},
		{"bard_error", `BardErrorInfo [1050]`},
		{"wrb_error_frame", `[["wrb.fr",null,null,null,null,[3]]]`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config.Default()
			cfg.LogRequests = false
			cfg.RetryAttempts = 1
			cfg.RetryDelaySec = 0

			c := NewClient(cfg)
			c.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				return makeResponse(http.StatusOK, tc.body), nil
			})

			_, _, err := c.GenerateWithMeta("analyze pdf", ModelOptions{ModelID: 3}, []string{"/contrib/doc.pdf"}, SessionMeta{})
			var ue *UpstreamError
			if !errors.As(err, &ue) || ue.Kind != "bard" {
				t.Fatalf("GenerateWithMeta expected *UpstreamError(bard), got %T: %v", err, err)
			}

			var emitted []string
			_, sErr := c.GenerateStreamWithMeta("analyze pdf", ModelOptions{ModelID: 3}, []string{"/contrib/doc.pdf"}, SessionMeta{}, func(s string) error {
				emitted = append(emitted, s)
				return nil
			})
			if !errors.As(sErr, &ue) || ue.Kind != "bard" {
				t.Fatalf("GenerateStreamWithMeta expected *UpstreamError(bard), got %T: %v", sErr, sErr)
			}
			if len(emitted) != 0 {
				t.Fatalf("expected zero emitted deltas, got %v", emitted)
			}
		})
	}
}

func TestClientRetryZeroAttemptsAndFailoverErrorNeverNil(t *testing.T) {
	dir := t.TempDir()
	c1 := filepath.Join(dir, "c1.txt")
	c2 := filepath.Join(dir, "c2.txt")
	if err := os.WriteFile(c1, []byte("__Secure-1PSID=abc1; SAPISID=sap1"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(c2, []byte("__Secure-1PSID=abc2; SAPISID=sap2"), 0600); err != nil {
		t.Fatal(err)
	}

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.RetryAttempts = 0 // misconfigured 0 must still try once
	cfg.RetryDelaySec = 0
	cfg.CookieFiles = []string{c1, c2}

	var calls int
	c := NewClient(cfg)
	c.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if strings.Contains(req.URL.Path, "batchexecute") {
			return makeResponse(http.StatusOK, ""), nil
		}
		calls++
		return makeResponse(http.StatusTooManyRequests, "rate limited"), nil
	})

	_, _, err := c.GenerateWithMeta("hi", ModelOptions{ModelID: 1}, nil, SessionMeta{})
	if err == nil {
		t.Fatalf("expected non-nil error when all accounts return 429")
	}
	var ue *UpstreamError
	if !errors.As(err, &ue) || ue.Status != http.StatusTooManyRequests {
		t.Fatalf("expected 429 UpstreamError, got %v", err)
	}
	if calls != 2 {
		t.Fatalf("expected failover across both accounts (2 calls), got %d", calls)
	}

	// Same check for streaming: failover succeeds on account 2 if account 1 redirects to login.
	calls = 0
	cStream := NewClient(cfg)
	cStream.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if strings.Contains(req.URL.Path, "batchexecute") {
			return makeResponse(http.StatusOK, ""), nil
		}
		calls++
		if strings.Contains(req.Header.Get("Cookie"), "abc1") {
			return makeResponse(http.StatusFound, "", "Location", "https://accounts.google.com/ServiceLogin"), nil
		}
		return makeResponse(http.StatusOK, makeWrbLine("c1", "r1", "rc1", "Recovered")), nil
	})

	var got strings.Builder
	meta, err := cStream.GenerateStreamWithMeta("hi", ModelOptions{ModelID: 1}, nil, SessionMeta{}, func(s string) error {
		got.WriteString(s)
		return nil
	})
	if err != nil {
		t.Fatalf("expected stream failover recovery, got error: %v", err)
	}
	if got.String() != "Recovered" || meta.CID != "c1" {
		t.Fatalf("unexpected stream recovery output: %q meta=%+v", got.String(), meta)
	}
}

func TestStreamCancellationAndMidStreamError(t *testing.T) {
	// 1. Context cancellation unblocks hung streaming response body without hanging or retrying.
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.RetryAttempts = 3
	cfg.RetryDelaySec = 5

	pr, pw := io.Pipe()
	defer pw.Close()

	var attempts int
	c := NewClient(cfg)
	c.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		attempts++
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       pr,
		}, nil
	})

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()

	start := time.Now()
	_, err := c.GenerateStreamWithMetaContext(ctx, "hang", ModelOptions{ModelID: 1}, nil, SessionMeta{}, func(s string) error {
		return nil
	})
	elapsed := time.Since(start)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded, got %v", err)
	}
	if elapsed > time.Second {
		t.Fatalf("stream cancellation took too long (%v), expected immediate unblock", elapsed)
	}
	if attempts != 1 {
		t.Fatalf("expected 1 attempt without retry after ctx cancel, got %d", attempts)
	}

	// 2. Mid-stream failure AFTER chunks were emitted must NOT retry and corrupt stream.
	attempts = 0
	c2 := NewClient(cfg)
	c2.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		attempts++
		r, w := io.Pipe()
		go func() {
			_, _ = w.Write([]byte(makeWrbLine("c1", "r1", "rc1", "First chunk") + "\n"))
			_ = w.CloseWithError(errors.New("connection reset"))
		}()
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       r,
		}, nil
	})

	var chunks []string
	_, err = c2.GenerateStreamWithMetaContext(context.Background(), "hi", ModelOptions{ModelID: 1}, nil, SessionMeta{}, func(s string) error {
		chunks = append(chunks, s)
		return nil
	})
	if err == nil {
		t.Fatalf("expected mid-stream transport error")
	}
	if attempts != 1 {
		t.Fatalf("must not retry after already emitting chunks, got %d attempts", attempts)
	}
	if len(chunks) != 1 || chunks[0] != "First chunk" {
		t.Fatalf("unexpected chunks: %v", chunks)
	}
}

func TestMissingAndInvalidCookieFilesDoNotSilentlyDegrade(t *testing.T) {
	dir := t.TempDir()
	missingPath := filepath.Join(dir, "does-not-exist.json")
	emptyPath := filepath.Join(dir, "empty.json")
	emptyArrPath := filepath.Join(dir, "empty-arr.json")
	validPath := filepath.Join(dir, "valid.json")

	if err := os.WriteFile(emptyPath, []byte("   \n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(emptyArrPath, []byte(`[{"domain":".example.com","name":"x","value":"y"}]`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(validPath, []byte(`{"cookie":"__Secure-1PSID=ok; SAPISID=s1","auth_user":2}`), 0600); err != nil {
		t.Fatal(err)
	}

	// Empty and non-Google array cookie files must return load errors.
	for _, p := range []string{missingPath, emptyPath, emptyArrPath} {
		cc := NewCookieCache(p)
		if _, err := cc.Load(); err == nil {
			t.Fatalf("expected Load() error for %s", p)
		}
	}

	// Client configured with nonexistent cookie file must NOT send anonymous requests.
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.CookieFile = missingPath
	httpCalled := false
	c := NewClient(cfg)
	c.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		httpCalled = true
		return makeResponse(http.StatusOK, makeWrbLine("c1", "r1", "rc1", "anon")), nil
	})

	if c.HasValidCookies() {
		t.Fatalf("expected HasValidCookies=false for nonexistent cookie file")
	}
	if c.CookieLoadError() == nil {
		t.Fatalf("expected non-nil CookieLoadError for nonexistent cookie file")
	}
	_, _, err := c.GenerateWithMeta("hi", ModelOptions{ModelID: 1}, nil, SessionMeta{})
	var ue *UpstreamError
	if !errors.As(err, &ue) || ue.Status != http.StatusUnauthorized || ue.Kind != "auth" {
		t.Fatalf("expected 401 auth UpstreamError, got %v", err)
	}
	if httpCalled {
		t.Fatalf("must not silently fall back to anonymous HTTP request when configured cookie file is missing")
	}

	// Multi-account: invalid first account + valid second account picks valid account automatically.
	cfgMulti := config.Default()
	cfgMulti.LogRequests = false
	cfgMulti.CookieFiles = []string{missingPath, validPath}
	cMulti := NewClient(cfgMulti)
	if !cMulti.HasValidCookies() || cMulti.ActiveAccountIndex() != 1 {
		t.Fatalf("expected client to auto-select valid account index 1, got idx=%d valid=%v", cMulti.ActiveAccountIndex(), cMulti.HasValidCookies())
	}
}

func TestCookieParsingUpdateAndRotation(t *testing.T) {
	dir := t.TempDir()
	arrFile := filepath.Join(dir, "cookies.json")
	rawJSON := `[
		{"domain": ".google.com", "name": "__Secure-1PSID", "value": "psid1"},
		{"domain": ".google.com", "name": "SAPISID", "value": "sap1"},
		{"domain": ".other.com", "name": "ignore", "value": "nope"}
	]`
	if err := os.WriteFile(arrFile, []byte(rawJSON), 0600); err != nil {
		t.Fatal(err)
	}

	cc := NewCookieCache(arrFile)
	info, err := cc.Load()
	if err != nil {
		t.Fatalf("unexpected load error: %v", err)
	}
	if info.SAPISID != "sap1" || !strings.Contains(info.Cookie, "__Secure-1PSID=psid1") || strings.Contains(info.Cookie, "ignore=") {
		t.Fatalf("unexpected parsed cookie info: %+v", info)
	}

	// Rotate cookies via mock RotateCookies endpoint.
	req := roundTripFunc(func(r *http.Request) (*http.Response, error) {
		resp := makeResponse(http.StatusOK, "")
		resp.Header.Add("Set-Cookie", "__Secure-1PSIDTS=new_ts_val; Path=/; Secure")
		resp.Header.Add("Set-Cookie", "__Secure-1PSIDCC=new_cc_val; Path=/; Secure")
		return resp, nil
	})
	n, err := RotateAccountCookiesWithContext(context.Background(), req, cc)
	if err != nil || n != 2 {
		t.Fatalf("expected 2 rotated cookies, got n=%d err=%v", n, err)
	}

	// Re-load from disk to verify persistence.
	cc2 := NewCookieCache(arrFile)
	info2, err := cc2.Load()
	if err != nil {
		t.Fatalf("reload failed: %v", err)
	}
	if !strings.Contains(info2.Cookie, "__Secure-1PSIDTS=new_ts_val") || !strings.Contains(info2.Cookie, "__Secure-1PSIDCC=new_cc_val") {
		t.Fatalf("rotated cookies not persisted: %q", info2.Cookie)
	}

	// Rotation 429 & 401 return typed UpstreamError.
	n, err = RotateAccountCookiesWithContext(context.Background(), roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return makeResponse(http.StatusTooManyRequests, ""), nil
	}), cc)
	var ue *UpstreamError
	if n != 0 || !errors.As(err, &ue) || ue.Status != http.StatusTooManyRequests {
		t.Fatalf("expected 429 UpstreamError, got n=%d err=%v", n, err)
	}
}

func TestBLRefreshAndDiscovery(t *testing.T) {
	dir := t.TempDir()
	cookieFile := filepath.Join(dir, "cookie.txt")
	if err := os.WriteFile(cookieFile, []byte("__Secure-1PSID=p1; SAPISID=s1"), 0600); err != nil {
		t.Fatal(err)
	}

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.RetryAttempts = 1
	cfg.RetryDelaySec = 0
	cfg.CookieFile = cookieFile
	cfg.GeminiBL = "boq_assistant-bard-web-server_20260101.00_p0"

	var mu sync.Mutex
	var streamGenerateURLs []string

	c := NewClient(cfg)
	c.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if strings.Contains(req.URL.Path, "batchexecute") {
			// Return a minimal otAQ7b payload with tier=16 (capacity=3, fld=12) and one discovered model.
			rpcBody, _ := json.Marshal([]any{
				nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil,
				[]any{[]any{"56fdd199312815e2", "cat", "desc", nil, nil, nil, nil, nil, nil, float64(1), nil, "Gemini 4 Hydrogen", "desc2"}},
				[]any{float64(16)},
				[]any{},
			})
			frame, _ := json.Marshal([]any{[]any{"wrb.fr", "otAQ7b", string(rpcBody)}})
			return makeResponse(http.StatusOK, ")]}'\n"+string(frame)+"\n"), nil
		}
		if req.Method == "GET" && strings.HasSuffix(req.URL.Path, "/app") {
			return makeResponse(http.StatusOK, `{"SNlM0e":"new_xsrf_123"} boq_assistant-bard-web-server_20260801.01_p0`), nil
		}
		mu.Lock()
		streamGenerateURLs = append(streamGenerateURLs, req.URL.String())
		mu.Unlock()
		if strings.Contains(req.URL.RawQuery, "20260101") {
			return makeResponse(http.StatusBadRequest, "stale bl"), nil
		}
		return makeResponse(http.StatusOK, makeWrbLine("c9", "r9", "rc9", "OK after BL refresh")), nil
	})

	text, _, err := c.GenerateWithMeta("test bl refresh", ModelOptions{
		ModelName:   "gemini-4-hydrogen",
		ModelID:     1,
		ThinkMode:   4,
		ModelHeader: "56fdd199312815e2",
	}, nil, SessionMeta{})
	if err != nil {
		t.Fatalf("expected recovery after BL refresh, got %v", err)
	}
	if text != "OK after BL refresh" {
		t.Fatalf("unexpected text: %q", text)
	}
	if c.AccountCapacity() != 3 {
		t.Fatalf("expected discovered capacity=3, got %d", c.AccountCapacity())
	}
	if len(streamGenerateURLs) != 2 || !strings.Contains(streamGenerateURLs[1], "20260801") {
		t.Fatalf("expected second request to use refreshed BL, got %v", streamGenerateURLs)
	}
}
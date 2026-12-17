package gemini

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
)

type rewriteHostRequester struct {
	target *url.URL
	client *http.Client
}

func (r *rewriteHostRequester) Do(req *http.Request) (*http.Response, error) {
	cloned := req.Clone(req.Context())
	cloned.URL.Scheme = r.target.Scheme
	cloned.URL.Host = r.target.Host
	return r.client.Do(cloned)
}

func makeOtAQ7bResponse(tier []any, models ...[]any) string {
	rpcBody, _ := json.Marshal([]any{
		nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil,
		models,
		tier,
		[]any{},
	})
	frame, _ := json.Marshal([]any{[]any{"wrb.fr", "otAQ7b", string(rpcBody)}})
	return ")]}'\n" + string(frame) + "\n"
}

func makeDiscoveredModelRow(id, display string, mode int) []any {
	return []any{
		id, "cat", "desc", nil, nil, nil, nil, nil, nil,
		float64(mode), nil, display, "desc2",
	}
}

func TestStartupRefreshTriggersOnLowCapacityAndUpgradesToPro(t *testing.T) {
	dir := t.TempDir()
	cookieFile := filepath.Join(dir, "cookie.json")
	if err := os.WriteFile(cookieFile, []byte(`{"cookie":"__Secure-1PSID=psid1; __Secure-1PSIDTS=stale_ts; SAPISID=sap1"}`), 0600); err != nil {
		t.Fatal(err)
	}

	var appCalls atomic.Int32
	var rotateCalls atomic.Int32
	var discCalls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/RotateCookies"):
			rotateCalls.Add(1)
			if !strings.Contains(r.Header.Get("Cookie"), "__Secure-1PSID=psid1") {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			http.SetCookie(w, &http.Cookie{Name: "__Secure-1PSIDTS", Value: "fresh_ts", Path: "/", Secure: true})
			http.SetCookie(w, &http.Cookie{Name: "__Secure-1PSIDCC", Value: "fresh_cc", Path: "/", Secure: true})
			w.WriteHeader(http.StatusOK)

		case strings.HasSuffix(r.URL.Path, "/app"):
			appCalls.Add(1)
			if strings.Contains(r.Header.Get("Cookie"), "fresh_ts") {
				_, _ = w.Write([]byte(`{"SNlM0e":"xsrf_fresh"} boq_assistant-bard-web-server_20260801.01_p0`))
				return
			}
			_, _ = w.Write([]byte(`{"SNlM0e":"xsrf_initial"} boq_assistant-bard-web-server_20260716.08_p0`))

		case strings.Contains(r.URL.Path, "batchexecute"):
			discCalls.Add(1)
			_ = r.ParseForm()
			if strings.Contains(r.Header.Get("Cookie"), "fresh_ts") && r.FormValue("at") == "xsrf_fresh" {
				// Upgraded capacity=2 (tier=8) with Pro models.
				_, _ = w.Write([]byte(makeOtAQ7bResponse(
					[]any{float64(8)},
					makeDiscoveredModelRow("56fdd199312815e2", "Gemini 4 Hydrogen", 1),
					makeDiscoveredModelRow("e6fa609c3fa255c0", "Gemini 4 Neon", 3),
				)))
				return
			}
			// Initial stale cookie returns capacity=1 (tier=21).
			_, _ = w.Write([]byte(makeOtAQ7bResponse(
				[]any{float64(21)},
				makeDiscoveredModelRow("56fdd199312815e2", "Gemini 4 Hydrogen", 1),
			)))

		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	targetURL, _ := url.Parse(srv.URL)
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.CookieFile = cookieFile

	c := NewClient(cfg)
	c.HTTP = &rewriteHostRequester{target: targetURL, client: srv.Client()}

	if _, _, err := c.UpdateBLIfNeeded(); err != nil {
		t.Fatalf("initial UpdateBLIfNeeded failed: %v", err)
	}
	c.EnsureModelsDiscovered()

	if c.AccountCapacity() != 1 {
		t.Fatalf("expected initial capacity=1, got %d", c.AccountCapacity())
	}
	if !c.HasXSRF() {
		t.Fatalf("expected initial HasXSRF=true")
	}

	attempted, err := c.RefreshStartupIfNeeded(context.Background())
	if err != nil {
		t.Fatalf("RefreshStartupIfNeeded failed: %v", err)
	}
	if !attempted {
		t.Fatalf("expected RefreshStartupIfNeeded to attempt refresh when capacity=1")
	}
	if rotateCalls.Load() != 1 {
		t.Fatalf("expected exactly 1 RotateCookies call, got %d", rotateCalls.Load())
	}
	if discCalls.Load() != 2 {
		t.Fatalf("expected 2 otAQ7b calls (initial + 1 re-discovery), got %d", discCalls.Load())
	}
	if appCalls.Load() != 2 {
		t.Fatalf("expected 2 /app calls, got %d", appCalls.Load())
	}
	if c.AccountCapacity() != 2 {
		t.Fatalf("expected upgraded capacity=2 after startup refresh, got %d", c.AccountCapacity())
	}
	if len(c.DiscoveredModels()) != 2 {
		t.Fatalf("expected 2 discovered models after startup refresh, got %d", len(c.DiscoveredModels()))
	}
	if c.CurrentXSRF() != "xsrf_fresh" {
		t.Fatalf("expected refreshed XSRF token, got %q", c.CurrentXSRF())
	}

	// Verify rotated cookies were persisted to disk.
	cc2 := NewCookieCache(cookieFile)
	info, err := cc2.Load()
	if err != nil {
		t.Fatalf("failed to reload cookie file: %v", err)
	}
	if !strings.Contains(info.Cookie, "__Secure-1PSIDTS=fresh_ts") || !strings.Contains(info.Cookie, "__Secure-1PSIDCC=fresh_cc") {
		t.Fatalf("expected rotated cookies persisted on disk, got %q", info.Cookie)
	}

	// Calling RefreshStartupIfNeeded a second time must be a no-op since capacity=2 & has_xsrf=true.
	attempted2, err2 := c.RefreshStartupIfNeeded(context.Background())
	if err2 != nil || attempted2 {
		t.Fatalf("expected second RefreshStartupIfNeeded to be no-op, got attempted=%v err=%v", attempted2, err2)
	}
	if rotateCalls.Load() != 1 || discCalls.Load() != 2 {
		t.Fatalf("expected no extra calls on second invocation, got rotate=%d disc=%d", rotateCalls.Load(), discCalls.Load())
	}
}

func TestStartupRefreshTriggersOnMissingXSRFEvenIfCapacityHigh(t *testing.T) {
	dir := t.TempDir()
	cookieFile := filepath.Join(dir, "cookie.txt")
	if err := os.WriteFile(cookieFile, []byte("__Secure-1PSID=psid1; __Secure-1PSIDTS=stale_ts; SAPISID=sap1"), 0600); err != nil {
		t.Fatal(err)
	}

	var rotateCalls atomic.Int32
	var discCalls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/RotateCookies"):
			rotateCalls.Add(1)
			http.SetCookie(w, &http.Cookie{Name: "__Secure-1PSIDTS", Value: "fresh_ts", Path: "/", Secure: true})
			w.WriteHeader(http.StatusOK)

		case strings.HasSuffix(r.URL.Path, "/app"):
			if strings.Contains(r.Header.Get("Cookie"), "fresh_ts") {
				_, _ = w.Write([]byte(`{"SNlM0e":"xsrf_restored"} boq_assistant-bard-web-server_20260801.01_p0`))
				return
			}
			// Initial /app lacks SNlM0e -> has_xsrf == false.
			_, _ = w.Write([]byte(`<html>boq_assistant-bard-web-server_20260716.08_p0</html>`))

		case strings.Contains(r.URL.Path, "batchexecute"):
			discCalls.Add(1)
			_, _ = w.Write([]byte(makeOtAQ7bResponse(
				[]any{float64(8)},
				makeDiscoveredModelRow("e6fa609c3fa255c0", "Gemini 4 Neon", 3),
			)))

		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	targetURL, _ := url.Parse(srv.URL)
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.CookieFile = cookieFile

	c := NewClient(cfg)
	c.HTTP = &rewriteHostRequester{target: targetURL, client: srv.Client()}

	_, _, _ = c.UpdateBLIfNeeded()
	c.EnsureModelsDiscovered()

	if c.HasXSRF() {
		t.Fatalf("expected initial HasXSRF=false")
	}

	attempted, err := c.RefreshStartupIfNeeded(context.Background())
	if err != nil {
		t.Fatalf("RefreshStartupIfNeeded failed: %v", err)
	}
	if !attempted {
		t.Fatalf("expected RefreshStartupIfNeeded to run when has_xsrf=false")
	}
	if rotateCalls.Load() != 1 || discCalls.Load() != 2 {
		t.Fatalf("expected rotate=1 and disc=2, got rotate=%d disc=%d", rotateCalls.Load(), discCalls.Load())
	}
	if !c.HasXSRF() || c.CurrentXSRF() != "xsrf_restored" {
		t.Fatalf("expected restored XSRF after startup refresh, got has=%v val=%q", c.HasXSRF(), c.CurrentXSRF())
	}
}

func TestStartupRefreshTriggersWhenInitialDiscoveryAndBLFail(t *testing.T) {
	dir := t.TempDir()
	cookieFile := filepath.Join(dir, "cookie.txt")
	if err := os.WriteFile(cookieFile, []byte("__Secure-1PSID=psid1; __Secure-1PSIDTS=expired_ts; SAPISID=sap1"), 0600); err != nil {
		t.Fatal(err)
	}

	var rotateCalls atomic.Int32
	var discCalls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/RotateCookies"):
			rotateCalls.Add(1)
			http.SetCookie(w, &http.Cookie{Name: "__Secure-1PSIDTS", Value: "valid_ts", Path: "/", Secure: true})
			w.WriteHeader(http.StatusOK)

		case strings.HasSuffix(r.URL.Path, "/app"):
			if strings.Contains(r.Header.Get("Cookie"), "valid_ts") {
				_, _ = w.Write([]byte(`{"SNlM0e":"xsrf_ok"} boq_assistant-bard-web-server_20260801.01_p0`))
				return
			}
			w.Header().Set("Location", "https://accounts.google.com/ServiceLogin")
			w.WriteHeader(http.StatusFound)

		case strings.Contains(r.URL.Path, "batchexecute"):
			discCalls.Add(1)
			if strings.Contains(r.Header.Get("Cookie"), "valid_ts") {
				_, _ = w.Write([]byte(makeOtAQ7bResponse(
					[]any{float64(8)},
					makeDiscoveredModelRow("e6fa609c3fa255c0", "Gemini 4 Neon", 3),
				)))
				return
			}
			w.WriteHeader(http.StatusUnauthorized)

		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	targetURL, _ := url.Parse(srv.URL)
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.CookieFile = cookieFile

	c := NewClient(cfg)
	c.HTTP = &rewriteHostRequester{target: targetURL, client: srv.Client()}

	_, _, _ = c.UpdateBLIfNeeded()
	c.EnsureModelsDiscovered()

	if c.AccountCapacity() != 0 || c.HasXSRF() {
		t.Fatalf("expected initial capacity=0 and has_xsrf=false, got cap=%d xsrf=%v", c.AccountCapacity(), c.HasXSRF())
	}

	attempted, err := c.RefreshStartupIfNeeded(context.Background())
	if err != nil {
		t.Fatalf("RefreshStartupIfNeeded failed: %v", err)
	}
	if !attempted || rotateCalls.Load() != 1 || discCalls.Load() != 2 {
		t.Fatalf("expected attempted=true, rotate=1, disc=2; got attempted=%v rotate=%d disc=%d", attempted, rotateCalls.Load(), discCalls.Load())
	}
	if c.AccountCapacity() != 2 || !c.HasXSRF() {
		t.Fatalf("expected capacity=2 and has_xsrf=true, got cap=%d xsrf=%v", c.AccountCapacity(), c.HasXSRF())
	}
}

func TestStartupRefreshSkippedWhenHealthyOnFirstLoad(t *testing.T) {
	dir := t.TempDir()
	cookieFile := filepath.Join(dir, "cookie.txt")
	if err := os.WriteFile(cookieFile, []byte("__Secure-1PSID=psid1; __Secure-1PSIDTS=good_ts; SAPISID=sap1"), 0600); err != nil {
		t.Fatal(err)
	}

	var rotateCalls atomic.Int32
	var discCalls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/RotateCookies"):
			rotateCalls.Add(1)
			w.WriteHeader(http.StatusOK)
		case strings.HasSuffix(r.URL.Path, "/app"):
			_, _ = w.Write([]byte(`{"SNlM0e":"xsrf_good"} boq_assistant-bard-web-server_20260801.01_p0`))
		case strings.Contains(r.URL.Path, "batchexecute"):
			discCalls.Add(1)
			_, _ = w.Write([]byte(makeOtAQ7bResponse(
				[]any{float64(8)},
				makeDiscoveredModelRow("e6fa609c3fa255c0", "Gemini 4 Neon", 3),
			)))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	targetURL, _ := url.Parse(srv.URL)
	cfg := config.Default()
	cfg.LogRequests = false
	cfg.CookieFile = cookieFile

	c := NewClient(cfg)
	c.HTTP = &rewriteHostRequester{target: targetURL, client: srv.Client()}

	if _, _, err := c.UpdateBLIfNeeded(); err != nil {
		t.Fatalf("UpdateBLIfNeeded failed: %v", err)
	}
	c.EnsureModelsDiscovered()

	attempted, err := c.RefreshStartupIfNeeded(context.Background())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if attempted {
		t.Fatalf("expected no startup refresh when capacity>=2 and has_xsrf=true")
	}
	if rotateCalls.Load() != 0 || discCalls.Load() != 1 {
		t.Fatalf("expected rotate=0 and disc=1, got rotate=%d disc=%d", rotateCalls.Load(), discCalls.Load())
	}
}

func TestStartupRefreshGracefulErrorsAndNoCookieMode(t *testing.T) {
	// 1. Nil client / anonymous mode / missing cookie file never panic or call RotateCookies.
	var nilClient *Client
	if attempted, err := nilClient.RefreshStartupIfNeeded(context.Background()); attempted || err != nil {
		t.Fatalf("expected nil client no-op, got attempted=%v err=%v", attempted, err)
	}

	anonCfg := config.Default()
	anonCfg.LogRequests = false
	anonClient := NewClient(anonCfg)
	var rotateCalls atomic.Int32
	anonClient.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		rotateCalls.Add(1)
		return makeResponse(http.StatusOK, ""), nil
	})
	if attempted, err := anonClient.RefreshStartupIfNeeded(context.Background()); attempted || err != nil {
		t.Fatalf("expected anonymous client no-op, got attempted=%v err=%v", attempted, err)
	}
	if rotateCalls.Load() != 0 {
		t.Fatalf("expected 0 RotateCookies calls in anonymous mode, got %d", rotateCalls.Load())
	}

	// 2. Refresh endpoint error (429) returns non-fatal error without panicking or calling otAQ7b again.
	dir := t.TempDir()
	cookieFile := filepath.Join(dir, "cookie.txt")
	if err := os.WriteFile(cookieFile, []byte("__Secure-1PSID=psid1; SAPISID=sap1"), 0600); err != nil {
		t.Fatal(err)
	}

	cfg := config.Default()
	cfg.LogRequests = false
	cfg.CookieFile = cookieFile

	var discCalls atomic.Int32
	c := NewClient(cfg)
	c.HTTP = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if strings.HasSuffix(req.URL.Path, "/RotateCookies") {
			rotateCalls.Add(1)
			return makeResponse(http.StatusTooManyRequests, "rate limited"), nil
		}
		if strings.HasSuffix(req.URL.Path, "/app") {
			return makeResponse(http.StatusOK, `{"SNlM0e":"xsrf_1"} boq_assistant-bard-web-server_20260716.08_p0`), nil
		}
		discCalls.Add(1)
		return makeResponse(http.StatusOK, makeOtAQ7bResponse([]any{float64(21)})), nil
	})

	_, _, _ = c.UpdateBLIfNeeded()
	c.EnsureModelsDiscovered()

	attempted, err := c.RefreshStartupIfNeeded(context.Background())
	if !attempted || err == nil {
		t.Fatalf("expected attempted=true and non-nil error on RotateCookies 429, got attempted=%v err=%v", attempted, err)
	}
	if rotateCalls.Load() != 1 || discCalls.Load() != 1 {
		t.Fatalf("expected rotate=1 and disc=1 on failed rotation, got rotate=%d disc=%d", rotateCalls.Load(), discCalls.Load())
	}
}
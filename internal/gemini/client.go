package gemini

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/config"
)

type UpstreamError struct {
	Status int
	Kind   string
	Msg    string
}

func (e *UpstreamError) Error() string {
	return e.Msg
}

type Requester interface {
	Do(req *http.Request) (*http.Response, error)
}

type ModelOptions struct {
	ModelName   string
	ModelID     int
	ThinkMode   int
	ModelHeader string
	Extra       map[int]any
}

type Client struct {
	Cfg       config.Config
	HTTP      Requester
	Cookies   *CookieCache
	acctMu    sync.RWMutex
	accounts  []*CookieCache
	activeIdx int
	Logf      func(format string, args ...any)
	blMu      sync.Mutex
	bl        string
	xsrf      string

	modelsMu      sync.RWMutex
	discovered    []DiscoveredModel
	accountCap    int
	accountCapFld int
	discMu        sync.Mutex
	lastDiscFail  time.Time
}

func NewClient(cfg config.Config) *Client {
	var req Requester
	if cfg.Impersonate != "" && cfg.Proxy == "" {
		tlsAdapter, err := getTLSClient(cfg.Impersonate, cfg.RequestTimeoutSec)
		if err != nil {
			log.Printf("Failed to create TLS client for profile %s: %v, falling back to stdlib", cfg.Impersonate, err)
		} else {
			req = tlsAdapter
		}
	}

	if req == nil {
		transport := &http.Transport{
			DisableCompression: true,
		}

		if cfg.Proxy != "" {
			if proxyURL, err := url.Parse(cfg.Proxy); err == nil {
				transport.Proxy = http.ProxyURL(proxyURL)
			}
		} else {
			transport.Proxy = http.ProxyFromEnvironment
		}

		req = &http.Client{
			Transport: transport,
			Timeout:   time.Duration(cfg.RequestTimeoutSec) * time.Second,
			CheckRedirect: func(req *http.Request, via []*http.Request) error {
				return http.ErrUseLastResponse
			},
		}
	}

	logFn := func(format string, args ...any) {
		if cfg.LogRequests {
			log.Printf(format, args...)
		}
	}

	files := cfg.EffectiveCookieFiles()
	accounts := make([]*CookieCache, 0, len(files))
	activeIdx := 0
	foundValid := false
	for i, f := range files {
		cc := NewCookieCache(f)
		if info, err := cc.Load(); err != nil {
			logFn("WARNING: Failed to load cookie file %q: %v", f, err)
		} else if info.Cookie != "" && !foundValid {
			activeIdx = i
			foundValid = true
		}
		accounts = append(accounts, cc)
	}
	if len(accounts) == 0 {
		accounts = append(accounts, NewCookieCache(""))
	}

	return &Client{
		Cfg:       cfg,
		HTTP:      req,
		Cookies:   accounts[activeIdx],
		accounts:  accounts,
		activeIdx: activeIdx,
		Logf:      logFn,
		bl:        cfg.GeminiBL,
	}
}

func (c *Client) logf(format string, args ...any) {
	if c != nil && c.Logf != nil {
		c.Logf(format, args...)
	}
}

func (c *Client) activeCookieCache() *CookieCache {
	if c == nil {
		return nil
	}
	c.acctMu.RLock()
	cc := c.Cookies
	c.acctMu.RUnlock()
	return cc
}

// HasValidCookies reports whether the active cookie account has a non-empty,
// successfully loaded cookie file.
func (c *Client) HasValidCookies() bool {
	cc := c.activeCookieCache()
	if cc == nil || cc.File() == "" {
		return false
	}
	info, err := cc.Load()
	return err == nil && info.Cookie != ""
}

// HasXSRF reports whether an XSRF token (SNlM0e or configured override) is
// currently available for the active account.
func (c *Client) HasXSRF() bool {
	if c == nil {
		return false
	}
	var info CookieInfo
	if cc := c.activeCookieCache(); cc != nil {
		info, _ = cc.Load()
	}
	return c.resolveXSRF(info) != ""
}

// CookieLoadError returns the load error for the active configured cookie file,
// or nil when running anonymously or when the cookie file loaded successfully.
func (c *Client) CookieLoadError() error {
	cc := c.activeCookieCache()
	if cc == nil || cc.File() == "" {
		return nil
	}
	_, err := cc.Load()
	return err
}

func (c *Client) CurrentBL() string {
	c.blMu.Lock()
	defer c.blMu.Unlock()
	if c.bl != "" {
		return c.bl
	}
	return c.Cfg.GeminiBL
}

func (c *Client) SetBL(bl string) {
	c.blMu.Lock()
	defer c.blMu.Unlock()
	c.bl = bl
}

func (c *Client) allAccountCaches() []*CookieCache {
	c.acctMu.RLock()
	defer c.acctMu.RUnlock()
	if len(c.accounts) == 0 && c.Cookies != nil {
		return []*CookieCache{c.Cookies}
	}
	out := make([]*CookieCache, len(c.accounts))
	copy(out, c.accounts)
	return out
}

func (c *Client) AccountCount() int {
	c.acctMu.RLock()
	defer c.acctMu.RUnlock()
	if len(c.accounts) == 0 {
		return 1
	}
	return len(c.accounts)
}

func (c *Client) ActiveAccountIndex() int {
	c.acctMu.RLock()
	defer c.acctMu.RUnlock()
	return c.activeIdx
}

func (c *Client) ActiveAccountFile() string {
	c.acctMu.RLock()
	defer c.acctMu.RUnlock()
	if c.Cookies == nil {
		return ""
	}
	return c.Cookies.File()
}

func (c *Client) AccountCapacity() int {
	c.modelsMu.RLock()
	defer c.modelsMu.RUnlock()
	return c.accountCap
}

func (c *Client) SwitchAccount(idx int) (string, error) {
	c.acctMu.Lock()
	if idx < 0 || idx >= len(c.accounts) {
		c.acctMu.Unlock()
		return "", fmt.Errorf("account index %d out of range (0..%d)", idx, len(c.accounts)-1)
	}
	c.activeIdx = idx
	c.Cookies = c.accounts[idx]
	file := c.Cookies.File()
	c.acctMu.Unlock()

	c.blMu.Lock()
	c.xsrf = ""
	c.blMu.Unlock()

	c.modelsMu.Lock()
	c.discovered = nil
	c.accountCap = 0
	c.modelsMu.Unlock()

	return file, nil
}

func (c *Client) FailoverAccount(reason string) bool {
	c.acctMu.Lock()
	if len(c.accounts) < 2 {
		c.acctMu.Unlock()
		return false
	}
	oldIdx := c.activeIdx
	nextIdx := (c.activeIdx + 1) % len(c.accounts)
	oldFile := c.accounts[oldIdx].File()
	c.activeIdx = nextIdx
	c.Cookies = c.accounts[nextIdx]
	newFile := c.Cookies.File()
	c.acctMu.Unlock()

	c.blMu.Lock()
	c.xsrf = ""
	c.blMu.Unlock()

	c.modelsMu.Lock()
	c.discovered = nil
	c.accountCap = 0
	c.modelsMu.Unlock()

	c.logf("Account failover (%s): #%d (%s) -> #%d (%s)", reason, oldIdx+1, oldFile, nextIdx+1, newFile)
	return true
}

func (c *Client) failoverToUntriedAccount(tried map[int]bool, reason string) bool {
	total := c.AccountCount()
	if total < 2 {
		return false
	}
	for i := 0; i < total-1; i++ {
		if !c.FailoverAccount(reason) {
			return false
		}
		idx := c.ActiveAccountIndex()
		if tried[idx] {
			continue
		}
		tried[idx] = true
		c.acctMu.RLock()
		cc := c.Cookies
		c.acctMu.RUnlock()
		if cc != nil && cc.File() != "" {
			if _, err := cc.Load(); err != nil {
				c.logf("Skipping invalid cookie account #%d (%s): %v", idx+1, cc.File(), err)
				continue
			}
		}
		return true
	}
	return false
}

func isFailoverStatus(status int) bool {
	return status == http.StatusTooManyRequests || status == http.StatusUnauthorized || status == http.StatusForbidden
}

func (c *Client) CurrentXSRF() string {
	c.blMu.Lock()
	defer c.blMu.Unlock()
	return c.xsrf
}

func (c *Client) SetXSRF(xsrf string) {
	c.blMu.Lock()
	defer c.blMu.Unlock()
	c.xsrf = xsrf
}

func (c *Client) resolveXSRF(cookieInfo CookieInfo) string {
	if c.Cfg.XSRFToken != "" {
		return c.Cfg.XSRFToken
	}
	if cookieInfo.XSRFToken != "" {
		return cookieInfo.XSRFToken
	}
	return c.CurrentXSRF()
}

func (c *Client) UpdateBLIfNeeded() (string, bool, error) {
	if c.HTTP == nil {
		return "", false, fmt.Errorf("HTTP client is nil")
	}
	var cookieHeader string
	authUser := c.Cfg.AuthUser
	if cc := c.activeCookieCache(); cc != nil {
		if info, err := cc.Load(); err == nil {
			cookieHeader = info.Cookie
			if authUser == "" {
				authUser = info.AuthUser
			}
		} else if cc.File() != "" {
			c.logf("UpdateBLIfNeeded: cookie load failed for %q: %v", cc.File(), err)
		}
	}

	newBL, newXSRF, err := FetchSessionParams(c.HTTP, cookieHeader, authUser)
	if err != nil {
		return "", false, err
	}
	if newXSRF != "" {
		c.SetXSRF(newXSRF)
	}
	if newBL == "" {
		return "", false, fmt.Errorf("BL pattern not found in response")
	}
	oldBL := c.CurrentBL()
	if newBL == oldBL {
		return newBL, false, nil
	}
	c.SetBL(newBL)
	return newBL, true, nil
}

func (c *Client) buildHeaders() http.Header {
	var cookieInfo CookieInfo
	if c.Cookies != nil {
		cookieInfo, _ = c.Cookies.Load()
	}
	authUser := c.Cfg.AuthUser
	if authUser == "" && cookieInfo.AuthUser != "" {
		authUser = cookieInfo.AuthUser
	}

	prefix := AccountPrefix(authUser)
	h := make(http.Header)
	h.Set("Content-Type", "application/x-www-form-urlencoded")
	h.Set("Origin", "https://gemini.google.com")
	h.Set("Referer", fmt.Sprintf("https://gemini.google.com%s/app", prefix))
	h.Set("X-Same-Domain", "1")
	h.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

	if prefix != "" && authUser != "" {
		h.Set("X-Goog-AuthUser", authUser)
	}

	if cookieInfo.Cookie != "" {
		h.Set("Cookie", cookieInfo.Cookie)
	}
	if cookieInfo.SAPISID != "" {
		hash := SAPISIDHash(cookieInfo.SAPISID)
		if hash != "" {
			h.Set("Authorization", hash)
		}
	}

	if c.Cfg.Impersonate != "" {
		h.Set("Accept-Encoding", "identity")
	}

	return h
}

func (c *Client) triageStatus(resp *http.Response) error {
	if resp.StatusCode == http.StatusFound || resp.StatusCode == http.StatusMovedPermanently {
		loc := resp.Header.Get("Location")
		if strings.Contains(loc, "accounts.google.com") || strings.Contains(loc, "ServiceLogin") {
			return &UpstreamError{
				Status: http.StatusUnauthorized,
				Kind:   "auth",
				Msg:    fmt.Sprintf("upstream authentication required (redirected to %s); check or refresh cookies", loc),
			}
		}
		return &UpstreamError{
			Status: resp.StatusCode,
			Kind:   "http",
			Msg:    "upstream blocked (redirected to sorry/index); IP may be flagged - retry later or use a different proxy/IP",
		}
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return &UpstreamError{
			Status: resp.StatusCode,
			Kind:   "auth",
			Msg:    fmt.Sprintf("upstream authentication failed (HTTP %d); check or refresh cookies", resp.StatusCode),
		}
	}
	if resp.StatusCode == http.StatusTooManyRequests {
		return &UpstreamError{
			Status: resp.StatusCode,
			Kind:   "http",
			Msg:    "upstream rate limited (HTTP 429); retry later",
		}
	}
	if resp.StatusCode != http.StatusOK {
		return &UpstreamError{
			Status: resp.StatusCode,
			Kind:   "http",
			Msg:    fmt.Sprintf("upstream HTTP %d", resp.StatusCode),
		}
	}
	return nil
}

func (c *Client) ensureValidAccount() error {
	c.acctMu.RLock()
	cc := c.Cookies
	c.acctMu.RUnlock()
	if cc == nil || cc.File() == "" {
		return nil
	}
	_, firstErr := cc.Load()
	if firstErr == nil {
		return nil
	}

	tried := map[int]bool{c.ActiveAccountIndex(): true}
	if c.failoverToUntriedAccount(tried, "invalid cookie") {
		return nil
	}
	return &UpstreamError{
		Status: http.StatusUnauthorized,
		Kind:   "auth",
		Msg:    fmt.Sprintf("configured cookie file %q failed to load: %v", cc.File(), firstErr),
	}
}

func (c *Client) prepareRequestConfigChecked() (config.Config, CookieInfo, error) {
	var cookieInfo CookieInfo
	if c.Cookies != nil && c.Cookies.File() != "" {
		info, err := c.Cookies.Load()
		if err != nil {
			return config.Config{}, CookieInfo{}, &UpstreamError{
				Status: http.StatusUnauthorized,
				Kind:   "auth",
				Msg:    fmt.Sprintf("configured cookie file %q failed to load: %v", c.Cookies.File(), err),
			}
		}
		cookieInfo = info
	}
	cfg := c.Cfg
	cfg.XSRFToken = c.resolveXSRF(cookieInfo)
	if cfg.AuthUser == "" && cookieInfo.AuthUser != "" {
		cfg.AuthUser = cookieInfo.AuthUser
	}
	return cfg, cookieInfo, nil
}

func (c *Client) prepareRequestConfig() (config.Config, CookieInfo) {
	cfg, cookieInfo, err := c.prepareRequestConfigChecked()
	if err != nil {
		cfg = c.Cfg
		cfg.XSRFToken = c.resolveXSRF(CookieInfo{})
		return cfg, CookieInfo{}
	}
	return cfg, cookieInfo
}

func (c *Client) refreshSessionOnStatus(status int, cfg *config.Config, cookieInfo CookieInfo) bool {
	if status != http.StatusMethodNotAllowed && status != http.StatusBadRequest {
		return false
	}
	prevXSRF := cfg.XSRFToken
	_, changed, err := c.UpdateBLIfNeeded()
	if err != nil {
		return false
	}
	newXSRF := c.resolveXSRF(cookieInfo)
	if newXSRF != "" {
		cfg.XSRFToken = newXSRF
	}
	return changed || (newXSRF != "" && newXSRF != prevXSRF)
}

func (c *Client) buildRequestParts(prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta, reqUUID string, cfg config.Config) (string, string, http.Header) {
	extra := make(map[int]any, len(opt.Extra)+1)
	for k, v := range opt.Extra {
		extra[k] = v
	}
	extra[59] = reqUUID

	modelHdr, effectiveMode := c.resolveModelHeader(opt, reqUUID)
	bodyStr := BuildBodyWithMeta(prompt, effectiveMode, opt.ThinkMode, fileRefs, extra, cfg, meta)
	reqURL := BuildURL(cfg, c.CurrentBL())
	headers := c.buildHeaders()
	headers.Set(HeaderUUIDJspb, fmt.Sprintf(`["%s",1]`, reqUUID))
	if modelHdr != "" {
		headers.Set(ModelHeaderKey, modelHdr)
		headers.Set(HeaderJspb89, "[0]")
		headers.Set(HeaderJspb90, "[0,0,0]")
	}
	return bodyStr, reqURL, headers
}

func waitRetryDelay(ctx context.Context, delaySec int) error {
	if delaySec <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(time.Duration(delaySec) * time.Second)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

type requestAttemptState struct {
	cfg           config.Config
	cookieInfo    CookieInfo
	bodyStr       string
	reqURL        string
	headers       http.Header
	blRefreshed   bool
	triedAccounts map[int]bool
}

func (c *Client) recoverFromStatus(status int, st *requestAttemptState, prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta, reqUUID string) (bool, error) {
	if isFailoverStatus(status) && c.failoverToUntriedAccount(st.triedAccounts, fmt.Sprintf("HTTP %d", status)) {
		c.EnsureModelsDiscovered()
		cfg, cookieInfo, prepErr := c.prepareRequestConfigChecked()
		if prepErr != nil {
			return false, prepErr
		}
		st.cfg = cfg
		st.cookieInfo = cookieInfo
		st.bodyStr, st.reqURL, st.headers = c.buildRequestParts(prompt, opt, fileRefs, SessionMeta{}, reqUUID, cfg)
		return true, nil
	}
	if !st.blRefreshed && (status == http.StatusMethodNotAllowed || status == http.StatusBadRequest) {
		st.blRefreshed = true
		if c.refreshSessionOnStatus(status, &st.cfg, st.cookieInfo) {
			c.logf("Session params auto-updated, retrying request")
			st.bodyStr, st.reqURL, st.headers = c.buildRequestParts(prompt, opt, fileRefs, meta, reqUUID, st.cfg)
			return true, nil
		}
	}
	return false, nil
}

func (c *Client) Generate(prompt string, opt ModelOptions, fileRefs []string) (string, error) {
	text, _, err := c.GenerateWithMeta(prompt, opt, fileRefs, SessionMeta{})
	return text, err
}

func (c *Client) GenerateWithMeta(prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta) (string, SessionMeta, error) {
	return c.GenerateWithMetaContext(context.Background(), prompt, opt, fileRefs, meta)
}

func (c *Client) GenerateWithMetaContext(ctx context.Context, prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta) (string, SessionMeta, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if c.HTTP == nil {
		return "", SessionMeta{}, &UpstreamError{Kind: "transport", Msg: "HTTP client is nil"}
	}
	if err := ctx.Err(); err != nil {
		return "", SessionMeta{}, err
	}
	if err := c.ensureValidAccount(); err != nil {
		return "", SessionMeta{}, err
	}

	c.EnsureModelsDiscovered()

	cfg, cookieInfo, err := c.prepareRequestConfigChecked()
	if err != nil {
		return "", SessionMeta{}, err
	}

	reqUUID := strings.ToUpper(uuidV4())
	bodyStr, reqURL, headers := c.buildRequestParts(prompt, opt, fileRefs, meta, reqUUID, cfg)
	st := &requestAttemptState{
		cfg:           cfg,
		cookieInfo:    cookieInfo,
		bodyStr:       bodyStr,
		reqURL:        reqURL,
		headers:       headers,
		triedAccounts: map[int]bool{c.ActiveAccountIndex(): true},
	}

	retryAttempts := c.Cfg.RetryAttempts
	if retryAttempts < 1 {
		retryAttempts = 1
	}
	var lastErr error

	for attempt := 0; attempt < retryAttempts; {
		if err := ctx.Err(); err != nil {
			return "", SessionMeta{}, err
		}

		req, err := http.NewRequestWithContext(ctx, "POST", st.reqURL, strings.NewReader(st.bodyStr))
		if err != nil {
			return "", SessionMeta{}, err
		}
		req.Header = st.headers.Clone()

		resp, err := c.HTTP.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return "", SessionMeta{}, ctx.Err()
			}
			lastErr = &UpstreamError{Kind: "transport", Msg: err.Error()}
		} else {
			if err := c.triageStatus(resp); err != nil {
				_ = resp.Body.Close()
				lastErr = err
				effStatus := resp.StatusCode
				if ue, ok := err.(*UpstreamError); ok && ue.Status != 0 {
					effStatus = ue.Status
				}
				retryNow, recErr := c.recoverFromStatus(effStatus, st, prompt, opt, fileRefs, meta, reqUUID)
				if recErr != nil {
					lastErr = recErr
				} else if retryNow {
					continue
				}
			} else {
				rawBytes, err := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				if err != nil {
					if ctx.Err() != nil {
						return "", SessionMeta{}, ctx.Err()
					}
					lastErr = &UpstreamError{Kind: "transport", Msg: err.Error()}
				} else {
					text, newMeta, err := ExtractResponseWithMeta(string(rawBytes))
					if err != nil {
						lastErr = &UpstreamError{Kind: "bard", Msg: err.Error()}
					} else {
						return text, newMeta, nil
					}
				}
			}
		}

		attempt++
		if attempt < retryAttempts {
			c.logf("Retry %d/%d: %v", attempt, retryAttempts, lastErr)
			if err := waitRetryDelay(ctx, c.Cfg.RetryDelaySec); err != nil {
				return "", SessionMeta{}, err
			}
		}
	}

	return "", SessionMeta{}, lastErr
}

func (c *Client) GenerateStream(prompt string, opt ModelOptions, fileRefs []string, emit func(string) error) error {
	_, err := c.GenerateStreamWithMeta(prompt, opt, fileRefs, SessionMeta{}, emit)
	return err
}

func (c *Client) GenerateStreamWithMeta(prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta, emit func(string) error) (SessionMeta, error) {
	return c.GenerateStreamWithMetaContext(context.Background(), prompt, opt, fileRefs, meta, emit)
}

func (c *Client) GenerateStreamWithMetaContext(ctx context.Context, prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta, emit func(string) error) (SessionMeta, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if c.HTTP == nil {
		return SessionMeta{}, &UpstreamError{Kind: "transport", Msg: "HTTP client is nil"}
	}
	if err := ctx.Err(); err != nil {
		return SessionMeta{}, err
	}
	if err := c.ensureValidAccount(); err != nil {
		return SessionMeta{}, err
	}

	c.EnsureModelsDiscovered()

	cfg, cookieInfo, err := c.prepareRequestConfigChecked()
	if err != nil {
		return SessionMeta{}, err
	}

	reqUUID := strings.ToUpper(uuidV4())
	bodyStr, reqURL, headers := c.buildRequestParts(prompt, opt, fileRefs, meta, reqUUID, cfg)
	st := &requestAttemptState{
		cfg:           cfg,
		cookieInfo:    cookieInfo,
		bodyStr:       bodyStr,
		reqURL:        reqURL,
		headers:       headers,
		triedAccounts: map[int]bool{c.ActiveAccountIndex(): true},
	}

	retryAttempts := c.Cfg.RetryAttempts
	if retryAttempts < 1 {
		retryAttempts = 1
	}
	parser := NewStreamParser()
	var lastErr error

	for attempt := 0; attempt < retryAttempts; {
		if err := ctx.Err(); err != nil {
			return SessionMeta{}, err
		}
		parser.ResetBuffer()

		req, err := http.NewRequestWithContext(ctx, "POST", st.reqURL, strings.NewReader(st.bodyStr))
		if err != nil {
			return SessionMeta{}, err
		}
		req.Header = st.headers.Clone()

		resp, err := c.HTTP.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return SessionMeta{}, ctx.Err()
			}
			lastErr = &UpstreamError{Kind: "transport", Msg: err.Error()}
		} else {
			if err := c.triageStatus(resp); err != nil {
				_ = resp.Body.Close()
				lastErr = err
				effStatus := resp.StatusCode
				if ue, ok := err.(*UpstreamError); ok && ue.Status != 0 {
					effStatus = ue.Status
				}
				retryNow, recErr := c.recoverFromStatus(effStatus, st, prompt, opt, fileRefs, meta, reqUUID)
				if recErr != nil {
					lastErr = recErr
				} else if retryNow {
					continue
				}
			} else {
				emittedAny := false
				emitWrap := func(delta string) error {
					emittedAny = true
					if emit != nil {
						return emit(delta)
					}
					return nil
				}

				doneCh := make(chan struct{})
				if ctx.Done() != nil {
					go func() {
						select {
						case <-ctx.Done():
							_ = resp.Body.Close()
						case <-doneCh:
						}
					}()
				}
				err = c.streamAttempt(resp.Body, parser, emitWrap)
				close(doneCh)
				_ = resp.Body.Close()

				if err == nil && !emittedAny {
					err = &UpstreamError{Kind: "bard", Msg: "gemini upstream returned empty stream response"}
				}
				if err == nil {
					return parser.Meta(), nil
				}
				if ctx.Err() != nil {
					return SessionMeta{}, ctx.Err()
				}
				if isClientDisconnect(err) || emittedAny {
					return SessionMeta{}, err
				}
				parser = NewStreamParser()
				lastErr = err
			}
		}

		attempt++
		if attempt < retryAttempts {
			c.logf("Stream retry %d/%d: %v", attempt, retryAttempts, lastErr)
			if err := waitRetryDelay(ctx, c.Cfg.RetryDelaySec); err != nil {
				return SessionMeta{}, err
			}
		}
	}

	return SessionMeta{}, lastErr
}

func (c *Client) streamAttempt(body io.Reader, parser *StreamParser, emit func(string) error) error {
	reader := bufio.NewReader(body)
	for {
		lineBytes, err := reader.ReadBytes('\n')
		if len(lineBytes) > 0 {
			deltas, parseErr := parser.Feed(string(lineBytes))
			if parseErr != nil {
				return &UpstreamError{Kind: "bard", Msg: parseErr.Error()}
			}
			for _, delta := range deltas {
				if err := emit(delta); err != nil {
					return err
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				deltas, flushErr := parser.Flush()
				if flushErr != nil {
					return &UpstreamError{Kind: "bard", Msg: flushErr.Error()}
				}
				for _, delta := range deltas {
					if err := emit(delta); err != nil {
						return err
					}
				}
				return nil
			}
			return &UpstreamError{Kind: "transport", Msg: err.Error()}
		}
	}
}

func isClientDisconnect(err error) bool {
	if err == nil {
		return false
	}
	if _, ok := err.(*UpstreamError); ok {
		return false
	}
	return true
}
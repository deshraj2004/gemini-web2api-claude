package gemini

import (
	"bufio"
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
	for _, f := range files {
		accounts = append(accounts, NewCookieCache(f))
	}
	if len(accounts) == 0 {
		accounts = append(accounts, NewCookieCache(""))
	}

	return &Client{
		Cfg:       cfg,
		HTTP:      req,
		Cookies:   accounts[0],
		accounts:  accounts,
		activeIdx: 0,
		Logf:      logFn,
		bl:        cfg.GeminiBL,
	}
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
	nextIdx := (c.activeIdx + 1) % len(c.accounts)
	oldFile := c.accounts[c.activeIdx].File()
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

	if c.Logf != nil {
		c.Logf("Account failover (%s): #%d (%s) -> #%d (%s)", reason, (nextIdx+len(c.accounts)-1)%len(c.accounts)+1, oldFile, nextIdx+1, newFile)
	}
	return true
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
	var cookieHeader string
	authUser := c.Cfg.AuthUser
	if c.Cookies != nil {
		if info, err := c.Cookies.Load(); err == nil {
			cookieHeader = info.Cookie
			if authUser == "" {
				authUser = info.AuthUser
			}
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
	cookieInfo, _ := c.Cookies.Load()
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
		return &UpstreamError{
			Status: resp.StatusCode,
			Kind:   "http",
			Msg:    "upstream blocked (redirected to sorry/index); IP may be flagged - retry later or use a different proxy/IP",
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

func (c *Client) prepareRequestConfig() (config.Config, CookieInfo) {
	var cookieInfo CookieInfo
	if c.Cookies != nil {
		cookieInfo, _ = c.Cookies.Load()
	}
	cfg := c.Cfg
	cfg.XSRFToken = c.resolveXSRF(cookieInfo)
	if cfg.AuthUser == "" && cookieInfo.AuthUser != "" {
		cfg.AuthUser = cookieInfo.AuthUser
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

func (c *Client) Generate(prompt string, opt ModelOptions, fileRefs []string) (string, error) {
	text, _, err := c.GenerateWithMeta(prompt, opt, fileRefs, SessionMeta{})
	return text, err
}

func (c *Client) GenerateWithMeta(prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta) (string, SessionMeta, error) {
	c.EnsureModelsDiscovered()

	cfg, cookieInfo := c.prepareRequestConfig()

	reqUUID := strings.ToUpper(uuidV4())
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

	blRefreshed := false
	var lastErr error

	for attempt := 0; attempt < c.Cfg.RetryAttempts; attempt++ {
		req, err := http.NewRequest("POST", reqURL, strings.NewReader(bodyStr))
		if err != nil {
			return "", SessionMeta{}, err
		}
		req.Header = headers.Clone()

		resp, err := c.HTTP.Do(req)
		if err != nil {
			lastErr = &UpstreamError{Kind: "transport", Msg: err.Error()}
		} else {
			if err := c.triageStatus(resp); err != nil {
				_ = resp.Body.Close()
				if isFailoverStatus(resp.StatusCode) && c.FailoverAccount(fmt.Sprintf("HTTP %d", resp.StatusCode)) {
					c.EnsureModelsDiscovered()
					cfg, cookieInfo = c.prepareRequestConfig()
					modelHdr, effectiveMode = c.resolveModelHeader(opt, reqUUID)
					bodyStr = BuildBodyWithMeta(prompt, effectiveMode, opt.ThinkMode, fileRefs, extra, cfg, SessionMeta{})
					reqURL = BuildURL(cfg, c.CurrentBL())
					headers = c.buildHeaders()
					headers.Set(HeaderUUIDJspb, fmt.Sprintf(`["%s",1]`, reqUUID))
					if modelHdr != "" {
						headers.Set(ModelHeaderKey, modelHdr)
						headers.Set(HeaderJspb89, "[0]")
						headers.Set(HeaderJspb90, "[0,0,0]")
					}
					continue
				}
				if !blRefreshed && (resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusBadRequest) {
					blRefreshed = true
					if c.refreshSessionOnStatus(resp.StatusCode, &cfg, cookieInfo) {
						c.Logf("Session params auto-updated, retrying request")
						bodyStr = BuildBodyWithMeta(prompt, effectiveMode, opt.ThinkMode, fileRefs, extra, cfg, meta)
						reqURL = BuildURL(cfg, c.CurrentBL())
						attempt--
						continue
					}
				}
				lastErr = err
			} else {
				rawBytes, err := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				if err != nil {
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

		if attempt < c.Cfg.RetryAttempts-1 {
			c.Logf("Retry %d/%d: %v", attempt+1, c.Cfg.RetryAttempts, lastErr)
			time.Sleep(time.Duration(c.Cfg.RetryDelaySec) * time.Second)
		}
	}

	return "", SessionMeta{}, lastErr
}

func (c *Client) GenerateStream(prompt string, opt ModelOptions, fileRefs []string, emit func(string) error) error {
	_, err := c.GenerateStreamWithMeta(prompt, opt, fileRefs, SessionMeta{}, emit)
	return err
}

func (c *Client) GenerateStreamWithMeta(prompt string, opt ModelOptions, fileRefs []string, meta SessionMeta, emit func(string) error) (SessionMeta, error) {
	c.EnsureModelsDiscovered()

	cfg, cookieInfo := c.prepareRequestConfig()

	reqUUID := strings.ToUpper(uuidV4())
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

	blRefreshed := false
	parser := NewStreamParser()
	var lastErr error

	for attempt := 0; attempt < c.Cfg.RetryAttempts; attempt++ {
		parser.ResetBuffer()

		req, err := http.NewRequest("POST", reqURL, strings.NewReader(bodyStr))
		if err != nil {
			return SessionMeta{}, err
		}
		req.Header = headers.Clone()

		resp, err := c.HTTP.Do(req)
		if err != nil {
			lastErr = &UpstreamError{Kind: "transport", Msg: err.Error()}
		} else {
			if err := c.triageStatus(resp); err != nil {
				_ = resp.Body.Close()
				if isFailoverStatus(resp.StatusCode) && c.FailoverAccount(fmt.Sprintf("HTTP %d", resp.StatusCode)) {
					c.EnsureModelsDiscovered()
					cfg, cookieInfo = c.prepareRequestConfig()
					modelHdr, effectiveMode = c.resolveModelHeader(opt, reqUUID)
					bodyStr = BuildBodyWithMeta(prompt, effectiveMode, opt.ThinkMode, fileRefs, extra, cfg, SessionMeta{})
					reqURL = BuildURL(cfg, c.CurrentBL())
					headers = c.buildHeaders()
					headers.Set(HeaderUUIDJspb, fmt.Sprintf(`["%s",1]`, reqUUID))
					if modelHdr != "" {
						headers.Set(ModelHeaderKey, modelHdr)
						headers.Set(HeaderJspb89, "[0]")
						headers.Set(HeaderJspb90, "[0,0,0]")
					}
					continue
				}
				if !blRefreshed && (resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusBadRequest) {
					blRefreshed = true
					if c.refreshSessionOnStatus(resp.StatusCode, &cfg, cookieInfo) {
						c.Logf("Session params auto-updated, retrying stream request")
						bodyStr = BuildBodyWithMeta(prompt, effectiveMode, opt.ThinkMode, fileRefs, extra, cfg, meta)
						reqURL = BuildURL(cfg, c.CurrentBL())
						attempt--
						continue
					}
				}
				lastErr = err
			} else {
				err = c.streamAttempt(resp.Body, parser, emit)
				_ = resp.Body.Close()
				if err == nil {
					return parser.Meta(), nil
				}
				if isClientDisconnect(err) {
					return SessionMeta{}, err
				}
				lastErr = err
			}
		}

		if attempt < c.Cfg.RetryAttempts-1 {
			c.Logf("Stream retry %d/%d: %v", attempt+1, c.Cfg.RetryAttempts, lastErr)
			time.Sleep(time.Duration(c.Cfg.RetryDelaySec) * time.Second)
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

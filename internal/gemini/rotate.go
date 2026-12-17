package gemini

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const rotateCookiesURL = "https://accounts.google.com/RotateCookies"
const rotateCookiesPayload = `["000","-0000000000000000000"]`

var trackedRotateCookies = map[string]bool{
	"__Secure-1PSIDTS": true,
	"__Secure-3PSIDTS": true,
	"__Secure-1PSIDCC": true,
	"__Secure-3PSIDCC": true,
}

func RotateAccountCookies(requester Requester, cache *CookieCache) (int, error) {
	return RotateAccountCookiesWithContext(context.Background(), requester, cache)
}

func RotateAccountCookiesWithContext(ctx context.Context, requester Requester, cache *CookieCache) (int, error) {
	if requester == nil || cache == nil {
		return 0, nil
	}
	info, err := cache.Load()
	if err != nil || info.Cookie == "" {
		return 0, err
	}

	if ctx == nil {
		ctx = context.Background()
	}
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
	}

	req, err := http.NewRequestWithContext(ctx, "POST", rotateCookiesURL, strings.NewReader(rotateCookiesPayload))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Origin", "https://gemini.google.com")
	req.Header.Set("Referer", "https://gemini.google.com/")
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
	req.Header.Set("Cookie", info.Cookie)

	resp, err := requester.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))

	if resp.StatusCode == http.StatusTooManyRequests {
		return 0, &UpstreamError{Status: resp.StatusCode, Kind: "rate_limit", Msg: "RotateCookies rate limited (429)"}
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return 0, &UpstreamError{Status: resp.StatusCode, Kind: "auth", Msg: fmt.Sprintf("RotateCookies auth failed (%d)", resp.StatusCode)}
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return 0, fmt.Errorf("RotateCookies HTTP %d", resp.StatusCode)
	}

	updates := make(map[string]string)
	for _, sc := range resp.Cookies() {
		if trackedRotateCookies[sc.Name] && sc.Value != "" {
			updates[sc.Name] = sc.Value
		}
	}
	if len(updates) == 0 {
		return 0, nil
	}

	changed, err := cache.UpdateCookies(updates)
	if err != nil {
		return 0, err
	}
	if !changed {
		return 0, nil
	}
	return len(updates), nil
}

func (c *Client) StartCookieRefresher(ctx context.Context) {
	if c.Cfg.CookieRefreshMin <= 0 {
		return
	}
	caches := c.allAccountCaches()
	hasAny := false
	for _, cc := range caches {
		if cc != nil && cc.File() != "" {
			hasAny = true
			break
		}
	}
	if !hasAny {
		return
	}

	interval := time.Duration(c.Cfg.CookieRefreshMin) * time.Minute
	go func() {
		select {
		case <-ctx.Done():
			return
		case <-time.After(30 * time.Second):
			c.rotateAllOnce(ctx)
		}

		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				c.rotateAllOnce(ctx)
			}
		}
	}()
}

func (c *Client) rotateAllOnce(ctx context.Context) {
	for i, cc := range c.allAccountCaches() {
		if ctx.Err() != nil {
			return
		}
		if cc == nil || cc.File() == "" {
			continue
		}
		n, err := RotateAccountCookiesWithContext(ctx, c.HTTP, cc)
		if err != nil {
			c.logf("Cookie auto-refresh account #%d (%s): %v", i+1, cc.File(), err)
			continue
		}
		if n > 0 {
			c.logf("Cookie auto-refreshed account #%d (%s): updated %d token(s)", i+1, cc.File(), n)
		}
	}
}

// RefreshStartupIfNeeded synchronously rotates the active account's cookies,
// refreshes session params (BL + SNlM0e), and re-runs otAQ7b model discovery
// once at startup when cookies are loaded but account capacity <= 1 or no XSRF
// token is available. It returns whether a refresh was attempted and any
// non-fatal error encountered.
func (c *Client) RefreshStartupIfNeeded(ctx context.Context) (bool, error) {
	if c == nil || c.HTTP == nil {
		return false, nil
	}
	if !c.HasValidCookies() {
		return false, nil
	}
	if c.AccountCapacity() >= 2 && c.HasXSRF() {
		return false, nil
	}
	cc := c.activeCookieCache()
	if cc == nil || cc.File() == "" {
		return false, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}

	updated, err := RotateAccountCookiesWithContext(ctx, c.HTTP, cc)
	if err != nil {
		c.logf("Startup cookie refresh failed for %q: %v", cc.File(), err)
		return true, err
	}
	if updated > 0 {
		c.logf("Startup cookie refresh updated %d token(s) for %q", updated, cc.File())
	}

	var blErr error
	if _, _, err := c.UpdateBLIfNeeded(); err != nil {
		blErr = err
		c.logf("Startup session param refresh after cookie rotation failed (non-fatal): %v", err)
	}

	if err := c.ensureModelsDiscovered(true); err != nil {
		return true, err
	}
	if blErr != nil && !c.HasXSRF() {
		return true, blErr
	}
	return true, nil
}
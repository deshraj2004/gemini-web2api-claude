package gemini

import (
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"strings"
	"sync"
	"time"
)

type CookieInfo struct {
	Cookie    string
	SAPISID   string
	AuthUser  string
	XSRFToken string
	GeminiBL  string
}

const cookieVerifyInterval = time.Second

type CookieCache struct {
	mu          sync.Mutex
	file        string
	mtime       time.Time
	size        int64
	hash        [32]byte
	info        CookieInfo
	verifiedAt  time.Time
	verifyEvery time.Duration
}

func NewCookieCache(file string) *CookieCache {
	return &CookieCache{file: file, verifyEvery: cookieVerifyInterval}
}

func (c *CookieCache) Load() (CookieInfo, error) {
	if c == nil || c.file == "" {
		return CookieInfo{}, nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	stat, err := os.Stat(c.file)
	if err != nil {
		if c.info.Cookie != "" {
			log.Printf("Cookie load error: %v", err)
			return c.info, nil
		}
		return CookieInfo{}, err
	}

	if c.info.Cookie != "" && stat.ModTime().Equal(c.mtime) && stat.Size() == c.size &&
		c.verifyEvery > 0 && time.Since(c.verifiedAt) < c.verifyEvery {
		return c.info, nil
	}

	contentBytes, err := os.ReadFile(c.file)
	if err != nil {
		if c.info.Cookie != "" {
			log.Printf("Cookie load error: %v", err)
			return c.info, nil
		}
		return CookieInfo{}, err
	}

	sum := sha256.Sum256(contentBytes)
	if stat.ModTime().Equal(c.mtime) && stat.Size() == c.size && sum == c.hash && c.info.Cookie != "" {
		c.verifiedAt = time.Now()
		return c.info, nil
	}

	content := strings.TrimSpace(string(contentBytes))
	info, err := parseCookieContent(content)
	if err != nil {
		if c.info.Cookie != "" {
			log.Printf("Cookie load error: %v", err)
			return c.info, nil
		}
		return CookieInfo{}, err
	}

	c.mtime = stat.ModTime()
	c.size = stat.Size()
	c.hash = sum
	c.info = info
	c.verifiedAt = time.Now()

	return c.info, nil
}

type browserCookie struct {
	Domain string `json:"domain"`
	Name   string `json:"name"`
	Value  string `json:"value"`
}

func isGoogleCookieDomain(domain string) bool {
	d := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(domain)), ".")
	return d == "" || d == "google.com" || strings.HasSuffix(d, ".google.com")
}

func parseCookieContent(content string) (CookieInfo, error) {
	var info CookieInfo

	switch {
	case strings.HasPrefix(content, "{"):
		var data struct {
			Cookie    string          `json:"cookie"`
			SAPISID   string          `json:"sapisid"`
			AuthUser  json.RawMessage `json:"auth_user"`
			XSRFToken *string         `json:"xsrf_token"`
			GeminiBL  *string         `json:"gemini_bl"`
		}
		if err := json.Unmarshal([]byte(content), &data); err != nil {
			return CookieInfo{}, fmt.Errorf("invalid cookie JSON object: %w", err)
		}
		info.Cookie = data.Cookie
		info.SAPISID = data.SAPISID
		if len(data.AuthUser) > 0 {
			u := strings.Trim(strings.TrimSpace(string(data.AuthUser)), `"`)
			if u != "null" {
				info.AuthUser = u
			}
		}
		if data.XSRFToken != nil {
			info.XSRFToken = *data.XSRFToken
		}
		if data.GeminiBL != nil {
			info.GeminiBL = *data.GeminiBL
		}

	case strings.HasPrefix(content, "["):
		var cookies []browserCookie
		if err := json.Unmarshal([]byte(content), &cookies); err != nil {
			return CookieInfo{}, fmt.Errorf("invalid cookie JSON array: %w", err)
		}
		sanitizer := strings.NewReplacer("\r", "", "\n", "")
		pairs := make([]string, 0, len(cookies))
		idxByName := make(map[string]int, len(cookies))
		for _, bc := range cookies {
			if !isGoogleCookieDomain(bc.Domain) {
				continue
			}
			name := strings.TrimSpace(bc.Name)
			if name == "" {
				continue
			}
			val := sanitizer.Replace(bc.Value)
			pair := name + "=" + val
			if idx, exists := idxByName[name]; exists {
				pairs[idx] = pair
			} else {
				idxByName[name] = len(pairs)
				pairs = append(pairs, pair)
			}
		}
		info.Cookie = strings.Join(pairs, "; ")

	default:
		info.Cookie = content
	}

	if info.SAPISID == "" && info.Cookie != "" {
		for _, pair := range strings.Split(info.Cookie, ";") {
			parts := strings.SplitN(strings.TrimSpace(pair), "=", 2)
			if len(parts) == 2 && strings.TrimSpace(parts[0]) == "SAPISID" {
				info.SAPISID = strings.TrimSpace(parts[1])
				break
			}
		}
	}

	if strings.TrimSpace(info.Cookie) == "" {
		return CookieInfo{}, fmt.Errorf("cookie file contains no usable Google cookies")
	}

	return info, nil
}

func SAPISIDHash(sapisid string) string {
	if sapisid == "" {
		return ""
	}
	ts := time.Now().Unix()
	input := fmt.Sprintf("%d %s https://gemini.google.com", ts, sapisid)
	h := sha1.Sum([]byte(input))
	return fmt.Sprintf("SAPISIDHASH %d_%s", ts, hex.EncodeToString(h[:]))
}

func AccountPrefix(authUser string) string {
	if authUser == "" {
		return ""
	}
	return "/u/" + authUser
}

// File returns the configured cookie file path.
func (c *CookieCache) File() string {
	if c == nil {
		return ""
	}
	return c.file
}

// UpdateCookies merges updated cookie key/value pairs (such as rotated
// __Secure-1PSIDTS / __Secure-1PSIDCC) into the in-memory cookie string and
// persists them back to disk when the file is a plain cookie string or JSON object.
func (c *CookieCache) UpdateCookies(updates map[string]string) (bool, error) {
	if c == nil || len(updates) == 0 {
		return false, nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.info.Cookie == "" {
		return false, nil
	}

	parts := strings.Split(c.info.Cookie, ";")
	pairs := make([]string, 0, len(parts)+len(updates))
	idxByName := make(map[string]int, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		kv := strings.SplitN(p, "=", 2)
		if len(kv) != 2 {
			continue
		}
		name := strings.TrimSpace(kv[0])
		if idx, exists := idxByName[name]; exists {
			pairs[idx] = name + "=" + kv[1]
		} else {
			idxByName[name] = len(pairs)
			pairs = append(pairs, name+"="+kv[1])
		}
	}

	changed := false
	for k, v := range updates {
		if k == "" || v == "" {
			continue
		}
		newPair := k + "=" + v
		if idx, exists := idxByName[k]; exists {
			if pairs[idx] != newPair {
				pairs[idx] = newPair
				changed = true
			}
		} else {
			idxByName[k] = len(pairs)
			pairs = append(pairs, newPair)
			changed = true
		}
	}
	if !changed {
		return false, nil
	}

	newCookieStr := strings.Join(pairs, "; ")
	c.info.Cookie = newCookieStr

	if c.file == "" {
		return true, nil
	}

	rawBytes, err := os.ReadFile(c.file)
	if err != nil {
		return true, err
	}
	trimmed := strings.TrimSpace(string(rawBytes))
	var outBytes []byte
	switch {
	case strings.HasPrefix(trimmed, "{"):
		var obj map[string]any
		if err := json.Unmarshal(rawBytes, &obj); err != nil {
			return true, err
		}
		obj["cookie"] = newCookieStr
		outBytes, err = json.MarshalIndent(obj, "", "  ")
		if err != nil {
			return true, err
		}
		outBytes = append(outBytes, '\n')
	case strings.HasPrefix(trimmed, "["):
		// Cookie-Editor JSON array: update matching entries in place.
		var arr []map[string]any
		if err := json.Unmarshal(rawBytes, &arr); err != nil {
			return true, err
		}
		seen := make(map[string]bool)
		for _, item := range arr {
			if name, _ := item["name"].(string); name != "" {
				if v, ok := updates[name]; ok {
					item["value"] = v
					seen[name] = true
				}
			}
		}
		for k, v := range updates {
			if !seen[k] {
				arr = append(arr, map[string]any{
					"domain": ".google.com",
					"name":   k,
					"value":  v,
				})
			}
		}
		outBytes, err = json.MarshalIndent(arr, "", "  ")
		if err != nil {
			return true, err
		}
		outBytes = append(outBytes, '\n')
	default:
		outBytes = []byte(newCookieStr + "\n")
	}

	if err := os.WriteFile(c.file, outBytes, 0600); err != nil {
		return true, err
	}
	if stat, err := os.Stat(c.file); err == nil {
		c.mtime = stat.ModTime()
		c.size = stat.Size()
		c.hash = sha256.Sum256(outBytes)
		c.verifiedAt = time.Now()
	}
	return true, nil
}
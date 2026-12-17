package multimodal

import (
	"bytes"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/ikhsan3adi/gemini-web2api/internal/gemini"
)

const (
	// MaxAttachmentBytes is the maximum supported raw attachment size (32 MB).
	MaxAttachmentBytes  = 32 * 1024 * 1024
	DefaultFetchTimeout = 60 * time.Second
)

func UploadImage(client gemini.Requester, tokens PageTokens, imgBytes []byte, mime string, cookieCache *gemini.CookieCache, authUser string) (string, error) {
	if client == nil {
		return "", fmt.Errorf("upload failed: nil HTTP client")
	}
	if len(imgBytes) == 0 {
		return "", fmt.Errorf("upload failed: empty attachment data")
	}
	if len(imgBytes) > MaxAttachmentBytes {
		return "", fmt.Errorf("upload failed: attachment size %d exceeds %d byte limit", len(imgBytes), MaxAttachmentBytes)
	}
	if mime == "" {
		mime = DetectImageMime(imgBytes)
	}

	pushID := tokens.PushID
	if pushID == "" {
		pushID = DefaultPushID
	}
	pctx := tokens.Pctx
	if pctx == "" {
		pctx = DefaultPctx
	}

	var cookieInfo gemini.CookieInfo
	if cookieCache != nil {
		cookieInfo, _ = cookieCache.Load()
	}

	// Step 1: Initiate resumable upload
	startHeaders := make(http.Header)
	startHeaders.Set("Push-ID", pushID)
	startHeaders.Set("X-Tenant-Id", "bard-storage")
	startHeaders.Set("X-Client-Pctx", pctx)
	startHeaders.Set("X-Goog-Upload-Header-Content-Length", fmt.Sprintf("%d", len(imgBytes)))
	startHeaders.Set("X-Goog-Upload-Header-Content-Type", mime)
	startHeaders.Set("X-Goog-Upload-Protocol", "resumable")
	startHeaders.Set("X-Goog-Upload-Command", "start")
	startHeaders.Set("Content-Type", "application/x-www-form-urlencoded;charset=utf-8")
	startHeaders.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

	if cookieInfo.Cookie != "" {
		startHeaders.Set("Cookie", cookieInfo.Cookie)
	}
	if cookieInfo.SAPISID != "" {
		startHeaders.Set("Authorization", gemini.SAPISIDHash(cookieInfo.SAPISID))
	}

	startURL := "https://content-push.googleapis.com/upload/"
	req1, err := http.NewRequest("POST", startURL, bytes.NewReader(nil))
	if err != nil {
		return "", err
	}
	req1.Header = startHeaders

	resp1, err := client.Do(req1)
	if err != nil {
		return "", fmt.Errorf("upload step 1 failed: %w", err)
	}
	defer func() { _ = resp1.Body.Close() }()

	if resp1.StatusCode < 200 || resp1.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp1.Body, 1024))
		return "", fmt.Errorf("upload step 1 failed: HTTP %d: %s", resp1.StatusCode, strings.TrimSpace(string(errBody)))
	}

	uploadURL := resp1.Header.Get("X-Goog-Upload-URL")
	if uploadURL == "" {
		uploadURL = resp1.Header.Get("x-goog-upload-url")
	}
	if uploadURL == "" {
		return "", fmt.Errorf("no upload URL in response headers")
	}

	// Step 2: Upload file data + finalize
	uploadHeaders := make(http.Header)
	uploadHeaders.Set("X-Goog-Upload-Command", "upload, finalize")
	uploadHeaders.Set("X-Goog-Upload-Offset", "0")
	uploadHeaders.Set("Content-Type", "application/octet-stream")
	uploadHeaders.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

	req2, err := http.NewRequest("POST", uploadURL, bytes.NewReader(imgBytes))
	if err != nil {
		return "", err
	}
	req2.Header = uploadHeaders

	resp2, err := client.Do(req2)
	if err != nil {
		return "", fmt.Errorf("upload step 2 failed: %w", err)
	}
	defer func() { _ = resp2.Body.Close() }()

	bodyBytes, err := io.ReadAll(io.LimitReader(resp2.Body, 64*1024))
	if err != nil {
		return "", err
	}
	if resp2.StatusCode < 200 || resp2.StatusCode >= 300 {
		return "", fmt.Errorf("upload step 2 failed: HTTP %d: %s", resp2.StatusCode, strings.TrimSpace(string(bodyBytes)))
	}

	fileRef := strings.TrimSpace(string(bodyBytes))
	if fileRef == "" || !strings.HasPrefix(fileRef, "/") {
		return "", fmt.Errorf("invalid file reference: %s", fileRef)
	}

	return fileRef, nil
}

// FetchImageBytes downloads a remote image or document attachment from an http/https URL,
// enforcing HTTP 2xx status checks and the 32 MB MaxAttachmentBytes cap.
func FetchImageBytes(client gemini.Requester, imageURL string) ([]byte, error) {
	data, _, err := FetchAttachment(client, imageURL)
	return data, err
}

// FetchAttachment downloads a remote attachment and returns its bytes and Content-Type header (if any).
func FetchAttachment(client gemini.Requester, rawURL string) ([]byte, string, error) {
	trimmed := strings.TrimSpace(rawURL)
	// SSRF guard: only allow http/https schemes with a non-empty host.
	parsed, err := url.Parse(trimmed)
	if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
		return nil, "", fmt.Errorf("invalid attachment URL: only http/https URLs with host are allowed")
	}

	if client == nil {
		client = &http.Client{Timeout: DefaultFetchTimeout}
	}

	req, err := http.NewRequest("GET", trimmed, nil)
	if err != nil {
		return nil, "", err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

	resp, err := client.Do(req)
	if err != nil {
		log.Printf("Attachment fetch failed: %v", err)
		return nil, "", err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("attachment fetch failed: HTTP %d", resp.StatusCode)
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, MaxAttachmentBytes+1))
	if err != nil {
		return nil, "", err
	}
	if len(data) > MaxAttachmentBytes {
		return nil, "", fmt.Errorf("attachment exceeds %d byte (32 MB) limit", MaxAttachmentBytes)
	}
	if len(data) == 0 {
		return nil, "", fmt.Errorf("attachment fetch returned empty body")
	}

	contentType := strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0])
	return data, contentType, nil
}
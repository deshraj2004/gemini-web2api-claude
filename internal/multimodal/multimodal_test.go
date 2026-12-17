package multimodal

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ikhsan3adi/gemini-web2api/internal/gemini"
)

func TestDetectImageMime(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{"pdf short", []byte("%PDF-1.4\n"), "application/pdf"},
		{"png exact 8 bytes", []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A}, "image/png"},
		{"jpeg 3 bytes", []byte{0xFF, 0xD8, 0xFF}, "image/jpeg"},
		{"gif87a", []byte("GIF87a..."), "image/gif"},
		{"gif89a", []byte("GIF89a..."), "image/gif"},
		{"webp", []byte("RIFF\x00\x00\x00\x00WEBP"), "image/webp"},
		{"bmp", []byte("BM\x00"), "image/bmp"},
		{"tiff le", []byte{'I', 'I', 0x2A, 0x00}, "image/tiff"},
		{"heic", []byte{0, 0, 0, 0, 'f', 't', 'y', 'p', 'h', 'e', 'i', 'c'}, "image/heic"},
		{"avif", []byte{0, 0, 0, 0, 'f', 't', 'y', 'p', 'a', 'v', 'i', 'f'}, "image/avif"},
		{"unknown fallback", []byte("hello"), "image/png"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := DetectImageMime(tc.data); got != tc.want {
				t.Fatalf("DetectImageMime() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestDecodeBase64Raw(t *testing.T) {
	orig := []byte("hello multimodal world!")
	variants := []string{
		base64.StdEncoding.EncodeToString(orig),
		base64.URLEncoding.EncodeToString(orig),
		base64.RawStdEncoding.EncodeToString(orig),
		base64.RawURLEncoding.EncodeToString(orig),
		"  " + base64.StdEncoding.EncodeToString(orig[:10]) + "\n" + base64.StdEncoding.EncodeToString(orig[10:])[:0],
	}
	for i, v := range variants[:4] {
		got, err := DecodeBase64Raw(v)
		if err != nil {
			t.Fatalf("variant %d failed: %v", i, err)
		}
		if !bytes.Equal(got, orig) {
			t.Fatalf("variant %d = %q, want %q", i, got, orig)
		}
	}
	wrapped := base64.StdEncoding.EncodeToString(orig)
	wrapped = wrapped[:8] + "\r\n " + wrapped[8:]
	got, err := DecodeBase64Raw(wrapped)
	if err != nil || !bytes.Equal(got, orig) {
		t.Fatalf("wrapped base64 failed: got=%q err=%v", got, err)
	}
}

func makeTestImage(w, h int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: uint8(x % 255), G: uint8(y % 255), B: 128, A: 255})
		}
	}
	return img
}

func TestCompressIfNeededAndTranscodeGIF(t *testing.T) {
	img := makeTestImage(600, 400)

	var pngBuf, jpgBuf, gifBuf bytes.Buffer
	if err := png.Encode(&pngBuf, img); err != nil {
		t.Fatal(err)
	}
	if err := jpeg.Encode(&jpgBuf, img, &jpeg.Options{Quality: 95}); err != nil {
		t.Fatal(err)
	}
	if err := gif.Encode(&gifBuf, img, nil); err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name string
		raw  []byte
	}{
		{"png", pngBuf.Bytes()},
		{"jpeg", jpgBuf.Bytes()},
		{"gif", gifBuf.Bytes()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b64 := base64.StdEncoding.EncodeToString(tc.raw)
			out, err := CompressIfNeeded(b64, 100)
			if err != nil {
				t.Fatalf("CompressIfNeeded(%s) error: %v", tc.name, err)
			}
			dec, err := DecodeBase64Raw(out)
			if err != nil {
				t.Fatalf("decode output failed: %v", err)
			}
			if DetectImageMime(dec) != "image/jpeg" {
				t.Fatalf("expected compressed output to be JPEG, got %s", DetectImageMime(dec))
			}
		})
	}

	// Extreme aspect ratio must not produce 0px dimension.
	tall := makeTestImage(2, 1000)
	var tallBuf bytes.Buffer
	_ = png.Encode(&tallBuf, tall)
	out, err := CompressIfNeeded(base64.StdEncoding.EncodeToString(tallBuf.Bytes()), 10)
	if err != nil || out == "" {
		t.Fatalf("extreme aspect ratio failed: %v", err)
	}

	// GIF -> PNG transcode
	pngBytes, err := TranscodeToPNG(gifBuf.Bytes())
	if err != nil {
		t.Fatalf("TranscodeToPNG failed: %v", err)
	}
	if DetectImageMime(pngBytes) != "image/png" {
		t.Fatalf("expected PNG mime after transcode, got %s", DetectImageMime(pngBytes))
	}
}

func TestFetchImageBytesValidationAndLimits(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/ok.pdf":
			w.Header().Set("Content-Type", "application/pdf")
			_, _ = w.Write([]byte("%PDF-1.7\nbody"))
		case "/notfound":
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte("<html>404</html>"))
		case "/empty":
			w.WriteHeader(http.StatusOK)
		case "/toolarge":
			w.WriteHeader(http.StatusOK)
			chunk := bytes.Repeat([]byte("A"), 1024*1024)
			for i := 0; i < 33; i++ {
				_, _ = w.Write(chunk)
			}
		}
	}))
	defer srv.Close()

	// Valid PDF
	data, ct, err := FetchAttachment(srv.Client(), srv.URL+"/ok.pdf")
	if err != nil {
		t.Fatalf("expected 200 OK fetch, got %v", err)
	}
	if ct != "application/pdf" || DetectImageMime(data) != "application/pdf" {
		t.Fatalf("unexpected type: ct=%q sniff=%q", ct, DetectImageMime(data))
	}

	// HTTP 404 must error (not return HTML bytes)
	if _, err := FetchImageBytes(srv.Client(), srv.URL+"/notfound"); err == nil {
		t.Fatalf("expected error on HTTP 404")
	}

	// Empty body must error
	if _, err := FetchImageBytes(srv.Client(), srv.URL+"/empty"); err == nil {
		t.Fatalf("expected error on empty response")
	}

	// >32 MB must error
	if _, err := FetchImageBytes(srv.Client(), srv.URL+"/toolarge"); err == nil || !strings.Contains(err.Error(), "32 MB") {
		t.Fatalf("expected 32 MB limit error, got %v", err)
	}

	// Non-http/https scheme must error
	if _, err := FetchImageBytes(srv.Client(), "file:///etc/passwd"); err == nil {
		t.Fatalf("expected SSRF error on file:// URL")
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) Do(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestUploadImageLargeAndErrorHandling(t *testing.T) {
	// Reject nil client, empty data, >32MB
	if _, err := UploadImage(nil, PageTokens{}, []byte("x"), "image/png", nil, ""); err == nil {
		t.Fatalf("expected error on nil client")
	}
	mockOK := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Header.Get("X-Goog-Upload-Command") == "start" {
			h := make(http.Header)
			h.Set("X-Goog-Upload-URL", "https://upload.example.com/session1")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     h,
				Body:       io.NopCloser(strings.NewReader("")),
			}, nil
		}
		_, _ = io.Copy(io.Discard, req.Body)
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader("/contrib_service/ttl_1d/abc123")),
		}, nil
	})

	if _, err := UploadImage(mockOK, PageTokens{}, nil, "image/png", nil, ""); err == nil {
		t.Fatalf("expected error on empty payload")
	}
	overLimit := make([]byte, MaxAttachmentBytes+1)
	if _, err := UploadImage(mockOK, PageTokens{}, overLimit, "application/pdf", nil, ""); err == nil {
		t.Fatalf("expected error on >32MB payload")
	}

	// Exact 32 MB payload must succeed cleanly
	exact32MB := make([]byte, MaxAttachmentBytes)
	copy(exact32MB, []byte("%PDF-1.7\n"))
	ref, err := UploadImage(mockOK, PageTokens{}, exact32MB, "application/pdf", &gemini.CookieCache{}, "")
	if err != nil {
		t.Fatalf("32 MB UploadImage failed: %v", err)
	}
	if ref != "/contrib_service/ttl_1d/abc123" {
		t.Fatalf("unexpected ref: %q", ref)
	}

	// Step 1 HTTP 403 error propagation
	mockErr := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusForbidden,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader("forbidden")),
		}, nil
	})
	if _, err := UploadImage(mockErr, PageTokens{}, []byte("%PDF-1.7"), "", nil, ""); err == nil || !strings.Contains(err.Error(), "403") {
		t.Fatalf("expected HTTP 403 error, got %v", err)
	}
}
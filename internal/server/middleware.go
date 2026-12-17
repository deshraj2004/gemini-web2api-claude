package server

import (
	"crypto/subtle"
	"net"
	"net/http"
	"strings"
	"time"
)

type loggingResponseWriter struct {
	http.ResponseWriter
	statusCode int
}

func newLoggingResponseWriter(w http.ResponseWriter) *loggingResponseWriter {
	return &loggingResponseWriter{ResponseWriter: w, statusCode: http.StatusOK}
}

func (lrw *loggingResponseWriter) WriteHeader(code int) {
	lrw.statusCode = code
	lrw.ResponseWriter.WriteHeader(code)
}

func (lrw *loggingResponseWriter) Flush() {
	if flusher, ok := lrw.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

func authorize(r *http.Request, apiKeys []string) bool {
	hasConfiguredKey := false
	for _, k := range apiKeys {
		if k != "" {
			hasConfiguredKey = true
			break
		}
	}
	if !hasConfiguredKey {
		return true
	}

	matchKey := func(candidate string) bool {
		if candidate == "" {
			return false
		}
		for _, key := range apiKeys {
			if key != "" && subtle.ConstantTimeCompare([]byte(candidate), []byte(key)) == 1 {
				return true
			}
		}
		return false
	}

	authHeader := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(authHeader) > 7 && strings.EqualFold(authHeader[:7], "Bearer ") {
		if matchKey(strings.TrimSpace(authHeader[7:])) {
			return true
		}
	}

	for _, h := range []string{"x-api-key", "x-goog-api-key"} {
		if matchKey(strings.TrimSpace(r.Header.Get(h))) {
			return true
		}
	}

	if queryKey := strings.TrimSpace(r.URL.Query().Get("key")); queryKey != "" {
		if matchKey(queryKey) {
			return true
		}
	}

	return false
}

func (a *App) withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "*")

		if r.Method == "OPTIONS" {
			w.WriteHeader(http.StatusNoContent)
			return
		}

		next.ServeHTTP(w, r)
	})
}

// 64 MB limit accommodates 32 MB+ raw attachments encoded as ~43 MB base64 JSON plus schemas/history.
const maxRequestBodySize = 64 << 20

func (a *App) withAuthAndLogging(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Body != nil {
			r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodySize)
		}
		start := time.Now()
		lrw := newLoggingResponseWriter(w)

		if strings.HasPrefix(r.URL.Path, "/v1") && !authorize(r, a.Cfg.APIKeys) {
			writeAnthropicError(lrw, http.StatusUnauthorized, "authentication_error", "invalid api key")
			a.logRequest(r, lrw.statusCode, time.Since(start))
			return
		}

		next.ServeHTTP(lrw, r)
		a.logRequest(r, lrw.statusCode, time.Since(start))
	})
}

func (a *App) logRequest(r *http.Request, statusCode int, duration time.Duration) {
	if !a.Cfg.LogRequests {
		return
	}
	if statusCode < 400 {
		if (r.Method == http.MethodPost && r.URL.Path == "/v1/messages/count_tokens") ||
			(r.Method == http.MethodHead && r.URL.Path == "/api/hello") {
			return
		}
	}
	clientIP, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		clientIP = r.RemoteAddr
	}
	a.Logf("%s %s %s -> %d (%dms)", clientIP, r.Method, r.URL.Path, statusCode, duration.Milliseconds())
}
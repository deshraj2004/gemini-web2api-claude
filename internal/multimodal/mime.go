package multimodal

import (
	"bytes"
	"encoding/base64"
	"strings"
)

var base64WhitespaceReplacer = strings.NewReplacer("\r", "", "\n", "", " ", "", "\t", "")

// DecodeBase64Raw decodes a base64 string (standard or URL-safe, padded or unpadded,
// optionally containing whitespace/line breaks) into bytes.
func DecodeBase64Raw(s string) ([]byte, error) {
	cleaned := base64WhitespaceReplacer.Replace(strings.TrimSpace(s))
	// Try standard encoding first
	if data, err := base64.StdEncoding.DecodeString(cleaned); err == nil {
		return data, nil
	}
	// Try URL-safe encoding
	if data, err := base64.URLEncoding.DecodeString(cleaned); err == nil {
		return data, nil
	}
	// Try raw standard (no padding)
	if data, err := base64.RawStdEncoding.DecodeString(cleaned); err == nil {
		return data, nil
	}
	// Try raw URL-safe (no padding)
	return base64.RawURLEncoding.DecodeString(cleaned)
}

// DetectImageMime sniffs the MIME type from image or PDF data using magic bytes.
// Returns a MIME type string; falls back to "image/png" if unrecognized.
func DetectImageMime(data []byte) string {
	// PDF: %PDF-
	if len(data) >= 5 && bytes.HasPrefix(data, []byte("%PDF-")) {
		return "application/pdf"
	}

	// PNG: 89 50 4E 47 0D 0A 1A 0A
	if len(data) >= 8 && data[0] == 0x89 && data[1] == 0x50 && data[2] == 0x4E && data[3] == 0x47 &&
		data[4] == 0x0D && data[5] == 0x0A && data[6] == 0x1A && data[7] == 0x0A {
		return "image/png"
	}

	// JPEG: FF D8 FF
	if len(data) >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
		return "image/jpeg"
	}

	// GIF: GIF87a or GIF89a
	if len(data) >= 6 && data[0] == 'G' && data[1] == 'I' && data[2] == 'F' && data[3] == '8' &&
		(data[4] == '7' || data[4] == '9') && data[5] == 'a' {
		return "image/gif"
	}

	// WEBP: RIFF....WEBP
	if len(data) >= 12 && data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
		data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P' {
		return "image/webp"
	}

	// BMP: BM
	if len(data) >= 2 && data[0] == 'B' && data[1] == 'M' {
		return "image/bmp"
	}

	// TIFF: II (little-endian) or MM (big-endian)
	if len(data) >= 4 && ((data[0] == 'I' && data[1] == 'I' && data[2] == 0x2A && data[3] == 0x00) ||
		(data[0] == 'M' && data[1] == 'M' && data[2] == 0x00 && data[3] == 0x2A)) {
		return "image/tiff"
	}

	// AVIF/HEIC: ....ftyp
	if len(data) >= 12 && data[4] == 'f' && data[5] == 't' && data[6] == 'y' && data[7] == 'p' {
		brand := string(data[8:12])
		switch brand {
		case "avif", "avis":
			return "image/avif"
		case "heic", "heix", "mif1", "msf1":
			return "image/heic"
		}
		return "image/png" // fallback for unknown ftyp
	}

	// Upstream parity: unknown signatures fall back to image/png.
	return "image/png"
}
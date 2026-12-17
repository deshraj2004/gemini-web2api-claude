package multimodal

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"math"

	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"
)

const (
	MaxImageB64Size    = 50000
	MaxImageDimension  = 256
	DefaultJPEGQuality = 60
)

// CompressIfNeeded downscales and JPEG-compresses base64 images exceeding maxSize.
// Supports PNG, JPEG, GIF, and WebP inputs.
func CompressIfNeeded(b64 string, maxSize int) (string, error) {
	if maxSize <= 0 {
		maxSize = MaxImageB64Size
	}

	if len(b64) <= maxSize {
		return b64, nil
	}

	imgData, err := DecodeBase64Raw(b64)
	if err != nil {
		return "", fmt.Errorf("failed to decode base64 image: %w", err)
	}

	img, _, err := image.Decode(bytes.NewReader(imgData))
	if err != nil {
		return "", fmt.Errorf("failed to decode image format: %w", err)
	}

	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()
	if width <= 0 || height <= 0 {
		return "", fmt.Errorf("invalid image dimensions: %dx%d", width, height)
	}

	ratio := math.Min(float64(MaxImageDimension)/float64(width), float64(MaxImageDimension)/float64(height))

	dstImg := img
	if ratio < 1.0 {
		newWidth := int(math.Max(1, math.Round(float64(width)*ratio)))
		newHeight := int(math.Max(1, math.Round(float64(height)*ratio)))
		dst := image.NewRGBA(image.Rect(0, 0, newWidth, newHeight))
		draw.CatmullRom.Scale(dst, dst.Bounds(), img, bounds, draw.Over, nil)
		dstImg = dst
	}

	var buf bytes.Buffer
	err = jpeg.Encode(&buf, dstImg, &jpeg.Options{Quality: DefaultJPEGQuality})
	if err != nil {
		return "", fmt.Errorf("failed to encode jpeg: %w", err)
	}

	compressedB64 := base64.StdEncoding.EncodeToString(buf.Bytes())
	return compressedB64, nil
}

// TranscodeToPNG decodes an image (e.g. GIF) and re-encodes it as PNG.
func TranscodeToPNG(data []byte) ([]byte, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("failed to decode image for PNG transcode: %w", err)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("failed to encode PNG: %w", err)
	}
	return buf.Bytes(), nil
}
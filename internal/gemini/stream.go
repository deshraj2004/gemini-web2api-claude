package gemini

import (
	"errors"
	"fmt"
	"strings"
)

type StreamParser struct {
	prevText string
	buf      string
	meta     SessionMeta
}

func NewStreamParser() *StreamParser {
	return &StreamParser{}
}

func (p *StreamParser) Meta() SessionMeta {
	return p.meta
}

func (p *StreamParser) Text() string {
	return p.prevText
}

func (p *StreamParser) ResetBuffer() {
	p.buf = ""
}

func (p *StreamParser) Flush() ([]string, error) {
	if strings.TrimSpace(p.buf) == "" {
		p.buf = ""
		return nil, nil
	}
	return p.Feed("\n")
}

func (p *StreamParser) Feed(chunk string) ([]string, error) {
	p.buf += chunk

	if strings.Contains(p.buf, "BardErrorInfo") {
		if code, ok := IsBardError(p.buf); ok {
			return nil, fmt.Errorf("gemini upstream rejected request: BardErrorInfo [%s]", code)
		}
	}

	var deltas []string
	for strings.Contains(p.buf, "\n") {
		idx := strings.Index(p.buf, "\n")
		line := p.buf[:idx]
		p.buf = p.buf[idx+1:]

		texts, lineMeta, frameErr := extractLineResult(line)
		if frameErr != nil {
			return nil, frameErr
		}
		if lineMeta.CID != "" {
			p.meta.CID = lineMeta.CID
		}
		if lineMeta.RID != "" {
			p.meta.RID = lineMeta.RID
		}
		if lineMeta.RCID != "" {
			p.meta.RCID = lineMeta.RCID
		}
		for _, t := range texts {
			if t == p.prevText || strings.HasPrefix(p.prevText, t) {
				continue
			}

			if !strings.HasPrefix(t, p.prevText) {
				return nil, errors.New("gemini stream content changed during retry")
			}

			delta := CleanText(t[len(p.prevText):], false)
			p.prevText = t
			if delta != "" {
				deltas = append(deltas, delta)
			}
		}
	}

	return deltas, nil
}
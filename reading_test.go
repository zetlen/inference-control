package main

import (
	"bytes"
	"strings"
	"testing"
)

// TestWhatAnAnswerCostsToReadIsBounded would take many minutes if a piece of an answer were read again from
// its start each time some of it arrives.
func TestWhatAnAnswerCostsToReadIsBounded(t *testing.T) {
	piece := bytes.Repeat([]byte("x"), 4<<10)
	for _, c := range []struct {
		what, begin string
		r           *reader
	}{
		{"an endless line of a stream", `data: {"a":"`, &reader{format: formatAnthropic, stream: true, status: 200}},
		{"an endless plain answer", `{"a":"`, &reader{format: formatChat, status: 200}},
		{"an endless item of a Gemini answer", `[{"a":"`, &reader{format: formatGemini, status: 200}},
	} {
		c.r.Write([]byte(c.begin))
		for range (maxAnswerPart + 8<<20) / len(piece) {
			c.r.Write(piece)
			if len(c.r.buf) > maxAnswerPart {
				t.Fatalf("%s: %d bytes are kept", c.what, len(c.r.buf))
			}
		}
		if got := c.r.done(); got.hasUsage {
			t.Errorf("%s was believed: %+v", c.what, got)
		}
	}
}

func TestABodyThatTakesTooLongToReadIsRefused(t *testing.T) {
	many := func(value string, n int) string { return strings.Repeat(value+",", n-1) + value }
	inside := func(levels, bytes int) string {
		return strings.Repeat(`{"a":`, levels) + `"` + strings.Repeat("x", bytes) + `"` + strings.Repeat("}", levels)
	}
	small := `{"a":[` + many("0", 998) + `]}` // 1,000 parts with the comma after it
	for _, c := range []struct{ what, body, says string }{
		{"as many parts as allowed", `[` + many(small, maxParts/1000) + `]`, ""},
		{"too many parts in small arrays", `[` + many(small, maxParts/1000+1) + `]`, "commas"},
		{"too many numbers in one array", `[` + many("0", maxParts+1) + `]`, "commas"},
		{"commas and brackets in a text", `{"a":"` + strings.Repeat(`,[{\"`, maxParts) + `"}`, ""},
		{"as large an image as fits, in the result of a tool", inside(8, maxBody-1000), ""},
		{"a long text at every level", inside(60, maxBody/5), "too much text"},
	} {
		err := readable([]byte(c.body))
		if (err == nil) != (c.says == "") || (err != nil && !strings.Contains(err.Error(), c.says)) {
			t.Errorf("%s: got %v, want %q", c.what, err, c.says)
		}
	}
}

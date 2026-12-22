package main

import (
	"bytes"
	"errors"
	"fmt"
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

func TestARequestWithTooManyValuesIsRefused(t *testing.T) {
	many := func(value string) string { return strings.Repeat(value+",", maxItems) + value }
	var names strings.Builder
	for i := range maxItems + 1 {
		fmt.Fprintf(&names, `"%d":0,`, i)
	}
	group := `{"tools":[` + strings.Repeat("{},", maxItems/2) + `{}]}`
	for what, body := range map[string]string{
		"numbers in the input":      `"input":[` + many("0") + `]`,
		"messages":                  `"messages":[` + many("{}") + `]`,
		"numbers beside a message":  `"messages":[{"label":[` + many("0") + `]}]`,
		"names":                     `"messages":[{` + names.String() + `"a":0}]`,
		"names beside the content":  `"instructions":{` + names.String() + `"a":0}`,
		"tools before a search":     `"tools":[` + many("{}") + `,{"type":"openrouter:web_search"}]`,
		"tools in groups":           `"tools":[` + group + "," + group + `]`,
		"tools that cannot be read": `"tools":[` + strings.Replace(group, "{}", `{"a":1,"a":2}`, -1) + "," + group + `]`,
		"plugins before a search":   `"plugins":[` + many("{}") + `,{"id":"web"}]`,
	} {
		for _, format := range []string{formatChat, formatResponses, formatAnthropic} {
			if name := strings.Split(body, `"`)[1]; !isKnownField(format, name) {
				continue
			}
			if _, err := readRequest(format, []byte(`{"model":"m",`+body+`}`)); !errors.Is(err, errTooMany) {
				t.Errorf("%s in %s: got %v", what, format, err)
			}
		}
	}
}

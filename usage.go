package main

import (
	"bytes"
	"encoding/json"
)

// usage is the tokens of a call. Input leaves out the tokens read from or written to the cache.
type usage struct{ Input, CacheRead, CacheWrite, Output int64 }

func (u usage) total() int64 { return u.Input + u.CacheRead + u.CacheWrite + u.Output }

// reported is what a backend's answer says about the call.
type reported struct {
	usage
	cost     usd
	hasCost  bool
	hasUsage bool
	finished bool // the backend said the answer was complete
	model    string
}

// reader collects the usage out of an answer as it passes through, for a plain answer and a stream.
type reader struct {
	format string
	stream bool
	buf    []byte
	got    reported
	raw    rawUsage
}

// rawUsage has the names the three formats use. Each is nil until the backend states it.
type rawUsage struct {
	Cost         *json.Number `json:"cost"`
	InputTokens  *int64       `json:"input_tokens"`
	OutputTokens *int64       `json:"output_tokens"`

	// Anthropic Messages. input_tokens leaves these two out.
	CacheRead  *int64 `json:"cache_read_input_tokens"`
	CacheWrite *int64 `json:"cache_creation_input_tokens"`

	// OpenAI Responses. input_tokens includes the cached ones.
	InputDetails *details `json:"input_tokens_details"`

	// OpenAI Chat Completions. prompt_tokens includes the cached ones.
	PromptTokens     *int64   `json:"prompt_tokens"`
	CompletionTokens *int64   `json:"completion_tokens"`
	PromptDetails    *details `json:"prompt_tokens_details"`
}

type details struct {
	Cached *int64 `json:"cached_tokens"`
	Write  *int64 `json:"cache_write_tokens"`
}

func (r *reader) Write(p []byte) (int, error) {
	r.buf = append(r.buf, p...)
	if r.stream {
		for {
			i := bytes.IndexByte(r.buf, '\n')
			if i < 0 {
				break
			}
			r.line(r.buf[:i])
			r.buf = r.buf[i+1:]
		}
	}
	return len(p), nil
}

// done returns what the whole answer said.
func (r *reader) done() reported {
	if r.stream {
		r.line(r.buf)
	} else {
		r.event(r.buf)
		r.got.finished = true
	}
	r.buf = nil
	v := func(ps ...*int64) int64 {
		for _, p := range ps {
			if p != nil {
				return max(*p, 0)
			}
		}
		return 0
	}
	u, g := r.raw, &r.got
	g.Output = v(u.OutputTokens, u.CompletionTokens)
	if r.format == formatAnthropic {
		g.Input, g.CacheRead, g.CacheWrite = v(u.InputTokens), v(u.CacheRead), v(u.CacheWrite)
	} else {
		d := details{}
		for _, x := range []*details{u.InputDetails, u.PromptDetails} {
			if x != nil {
				d = *x
			}
		}
		g.CacheRead, g.CacheWrite = v(d.Cached), v(d.Write)
		g.Input = max(v(u.InputTokens, u.PromptTokens)-g.CacheRead-g.CacheWrite, 0)
	}
	g.hasUsage = (u.InputTokens != nil || u.PromptTokens != nil) && (u.OutputTokens != nil || u.CompletionTokens != nil)
	if u.Cost != nil {
		if c, err := parseUSD(u.Cost.String()); err == nil {
			g.cost, g.hasCost = c, true
		}
	}
	return *g
}

func (r *reader) line(l []byte) {
	if d, ok := bytes.CutPrefix(bytes.TrimSpace(l), []byte("data:")); ok {
		r.event(d)
	}
}

func (r *reader) event(b []byte) {
	type box struct {
		Model string          `json:"model"`
		Usage json.RawMessage `json:"usage"`
	}
	var e struct {
		box
		Type     string `json:"type"`
		Message  *box   `json:"message"`
		Response *box   `json:"response"`
	}
	if json.Unmarshal(b, &e) != nil {
		return
	}
	for _, x := range []*box{&e.box, e.Message, e.Response} {
		if x == nil {
			continue
		}
		if x.Model != "" {
			r.got.model = x.Model
		}
		if len(x.Usage) > 0 && string(x.Usage) != "null" {
			// A later event replaces the counts it states and keeps the others: Anthropic states the input at
			// the start of a stream and the output at its end.
			json.Unmarshal(x.Usage, &r.raw)
			// Chat Completions states the usage once, at the end.
			r.got.finished = r.got.finished || r.format == formatChat
		}
	}
	switch e.Type {
	case "message_stop", "response.completed", "response.incomplete", "response.failed":
		r.got.finished = true
	}
}

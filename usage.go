package main

import (
	"bytes"
	"encoding/json"
)

// usage is the tokens and billable tool use of a call. Input leaves out tokens read from or written to the
// cache. CacheWrite holds total cache write tokens; CacheWrite1h is the subset with a 1-hour TTL.
type usage struct {
	Input        int64
	CacheRead    int64
	CacheWrite   int64
	CacheWrite1h int64
	Output       int64
	WebSearches  int64
	Fast         bool
	USGeo        bool
}

func (u usage) promptTokens() int64 { return u.Input + u.CacheRead + u.CacheWrite }
func (u usage) total() int64        { return u.Input + u.CacheRead + u.CacheWrite + u.Output }

// reported is what a backend's answer says about the call.
type reported struct {
	usage
	cost           usd
	hasCost        bool
	hasUsage       bool
	unknownToolFee bool // a server_tool_use field with an unknown fee was non-zero
	finished       bool // the backend said the answer was complete
	model          string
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

	// Anthropic Messages. input_tokens leaves cache read and write tokens out.
	CacheRead     *int64            `json:"cache_read_input_tokens"`
	CacheWrite    *int64            `json:"cache_creation_input_tokens"`
	CacheCreation *rawCacheCreation `json:"cache_creation"`
	ServerToolUse map[string]*int64 `json:"server_tool_use"`
	Speed         *string           `json:"speed"`
	InferenceGeo  *string           `json:"inference_geo"`

	// OpenAI Responses. input_tokens includes the cached ones.
	InputDetails *details `json:"input_tokens_details"`

	// OpenAI Chat Completions. prompt_tokens includes the cached ones.
	PromptTokens     *int64   `json:"prompt_tokens"`
	CompletionTokens *int64   `json:"completion_tokens"`
	PromptDetails    *details `json:"prompt_tokens_details"`
}

type rawCacheCreation struct {
	Ephemeral5m *int64 `json:"ephemeral_5m_input_tokens"`
	Ephemeral1h *int64 `json:"ephemeral_1h_input_tokens"`
}

type details struct {
	Cached *int64 `json:"cached_tokens"`
	Write  *int64 `json:"cache_write_tokens"`
}

// merge keeps non-nil fields from next so an explicit null in a later stream event (such as Anthropic's
// message_delta) never wipes out counts already reported in message_start.
func (dst *rawUsage) merge(next rawUsage) {
	if next.Cost != nil {
		dst.Cost = next.Cost
	}
	if next.InputTokens != nil {
		dst.InputTokens = next.InputTokens
	}
	if next.OutputTokens != nil {
		dst.OutputTokens = next.OutputTokens
	}
	if next.CacheRead != nil {
		dst.CacheRead = next.CacheRead
	}
	if next.CacheWrite != nil {
		dst.CacheWrite = next.CacheWrite
	}
	if next.CacheCreation != nil {
		if dst.CacheCreation == nil {
			dst.CacheCreation = &rawCacheCreation{}
		}
		if next.CacheCreation.Ephemeral5m != nil {
			dst.CacheCreation.Ephemeral5m = next.CacheCreation.Ephemeral5m
		}
		if next.CacheCreation.Ephemeral1h != nil {
			dst.CacheCreation.Ephemeral1h = next.CacheCreation.Ephemeral1h
		}
	}
	for k, val := range next.ServerToolUse {
		if val != nil {
			if dst.ServerToolUse == nil {
				dst.ServerToolUse = map[string]*int64{}
			}
			dst.ServerToolUse[k] = val
		}
	}
	if next.Speed != nil {
		dst.Speed = next.Speed
	}
	if next.InferenceGeo != nil {
		dst.InferenceGeo = next.InferenceGeo
	}
	if next.InputDetails != nil {
		dst.InputDetails = next.InputDetails
	}
	if next.PromptTokens != nil {
		dst.PromptTokens = next.PromptTokens
	}
	if next.CompletionTokens != nil {
		dst.CompletionTokens = next.CompletionTokens
	}
	if next.PromptDetails != nil {
		dst.PromptDetails = next.PromptDetails
	}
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
		g.Input, g.CacheRead = v(u.InputTokens), v(u.CacheRead)
		cw := v(u.CacheWrite)
		if u.CacheCreation != nil {
			w5m := v(u.CacheCreation.Ephemeral5m)
			w1h := v(u.CacheCreation.Ephemeral1h)
			cw = max(cw, w5m+w1h)
			// Any cache write tokens not accounted for by the TTL breakdown are priced at the higher 1h rate.
			g.CacheWrite1h = w1h + (cw - w5m - w1h)
		} else {
			g.CacheWrite1h = cw
		}
		g.CacheWrite = cw
		for k, val := range u.ServerToolUse {
			n := v(val)
			switch k {
			case "web_search_requests":
				g.WebSearches = n
			case "web_fetch_requests":
				// Web fetch has no fee outside tokens.
			default:
				if n > 0 {
					g.unknownToolFee = true
				}
			}
		}
		g.Fast = u.Speed != nil && *u.Speed == "fast"
		g.USGeo = u.InferenceGeo != nil && *u.InferenceGeo != "" && *u.InferenceGeo != "global"
	} else {
		d := details{}
		for _, x := range []*details{u.InputDetails, u.PromptDetails} {
			if x != nil {
				d = *x
			}
		}
		g.CacheRead, g.CacheWrite = v(d.Cached), v(d.Write)
		g.CacheWrite1h = g.CacheWrite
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
			var next rawUsage
			if json.Unmarshal(x.Usage, &next) == nil {
				r.raw.merge(next)
			}
			// Chat Completions states the usage once, at the end.
			r.got.finished = r.got.finished || r.format == formatChat
		}
	}
	switch e.Type {
	case "message_stop", "response.completed", "response.incomplete", "response.failed":
		r.got.finished = true
	}
}

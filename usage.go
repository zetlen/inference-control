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
	Speed        string
	InferenceGeo string
}

func (u usage) promptTokens() int64 { return u.Input + u.CacheRead + u.CacheWrite }
func (u usage) total() int64        { return u.Input + u.CacheRead + u.CacheWrite + u.Output }

// iterationUsage is one sampling step reported in Anthropic's usage.iterations (such as compaction or
// server-side fallback).
type iterationUsage struct {
	Model string
	usage
}

// reported is what a backend's answer says about the call.
type reported struct {
	usage
	iterations     []iterationUsage
	cost           usd
	hasCost        bool
	hasUsage       bool
	corruptUsage   bool // a usage object could not be parsed; never settle below the held cost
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
	Iterations    []rawIteration    `json:"iterations"`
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

type rawIteration struct {
	Type          string            `json:"type"`
	Model         string            `json:"model"`
	InputTokens   *int64            `json:"input_tokens"`
	OutputTokens  *int64            `json:"output_tokens"`
	CacheRead     *int64            `json:"cache_read_input_tokens"`
	CacheWrite    *int64            `json:"cache_creation_input_tokens"`
	CacheCreation *rawCacheCreation `json:"cache_creation"`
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
	if len(next.Iterations) > 0 {
		dst.Iterations = next.Iterations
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
	u, g := r.raw, &r.got
	if g.corruptUsage {
		g.hasUsage = false
		return *g
	}
	v := func(ps ...*int64) int64 {
		for _, p := range ps {
			if p != nil {
				return max(*p, 0)
			}
		}
		return 0
	}
	splitCacheWrite := func(cw int64, cc *rawCacheCreation) (total, w1h int64) {
		if cc == nil {
			return cw, cw
		}
		w5m := v(cc.Ephemeral5m)
		e1h := v(cc.Ephemeral1h)
		total = max(cw, w5m+e1h)
		// Any cache write tokens not accounted for by the TTL breakdown are priced at the higher 1h rate.
		return total, e1h + (total - w5m - e1h)
	}
	g.Output = v(u.OutputTokens, u.CompletionTokens)
	if r.format == formatAnthropic {
		if u.Speed != nil {
			g.Speed = *u.Speed
			g.Fast = g.Speed == "fast"
		}
		if u.InferenceGeo != nil {
			g.InferenceGeo = *u.InferenceGeo
			switch g.InferenceGeo {
			case "", "global", "not_available":
			default:
				// "us" and any unknown region (other than "not_available") add the 1.1x multiplier.
				g.USGeo = true
			}
		}
		for k, val := range u.ServerToolUse {
			n := v(val)
			switch k {
			case "web_search_requests":
				g.WebSearches = n
			case "web_fetch_requests":
				// Web fetch is refused on Anthropic, and has no per-request fee outside tokens.
			default:
				if n > 0 {
					g.unknownToolFee = true
				}
			}
		}
		if len(u.Iterations) > 0 {
			g.Input, g.CacheRead, g.CacheWrite, g.CacheWrite1h, g.Output = 0, 0, 0, 0, 0
			for _, it := range u.Iterations {
				if it.InputTokens == nil || it.OutputTokens == nil {
					g.corruptUsage = true
					g.hasUsage = false
					return *g
				}
				cw, w1h := splitCacheWrite(v(it.CacheWrite), it.CacheCreation)
				iu := iterationUsage{
					Model: it.Model,
					usage: usage{
						Input:        v(it.InputTokens),
						CacheRead:    v(it.CacheRead),
						CacheWrite:   cw,
						CacheWrite1h: w1h,
						Output:       v(it.OutputTokens),
						Fast:         g.Fast,
						USGeo:        g.USGeo,
						Speed:        g.Speed,
						InferenceGeo: g.InferenceGeo,
					},
				}
				g.iterations = append(g.iterations, iu)
				g.Input += iu.Input
				g.CacheRead += iu.CacheRead
				g.CacheWrite += iu.CacheWrite
				g.CacheWrite1h += iu.CacheWrite1h
				g.Output += iu.Output
				if it.Type == "fallback_message" && it.Model != "" {
					g.model = it.Model
				}
			}
			g.hasUsage = true
		} else {
			g.Input, g.CacheRead = v(u.InputTokens), v(u.CacheRead)
			g.CacheWrite, g.CacheWrite1h = splitCacheWrite(v(u.CacheWrite), u.CacheCreation)
			g.hasUsage = u.InputTokens != nil && u.OutputTokens != nil
		}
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
		g.hasUsage = (u.InputTokens != nil || u.PromptTokens != nil) && (u.OutputTokens != nil || u.CompletionTokens != nil)
	}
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
		if bytes.Contains(b, []byte(`"usage"`)) {
			r.got.corruptUsage = true
		}
		return
	}
	for _, x := range []*box{&e.box, e.Message, e.Response} {
		if x == nil {
			continue
		}
		if x.Model != "" {
			r.got.model = x.Model
		}
		if len(x.Usage) > 0 && string(bytes.TrimSpace(x.Usage)) != "null" {
			var next rawUsage
			if json.Unmarshal(x.Usage, &next) != nil {
				r.got.corruptUsage = true
				continue
			}
			r.raw.merge(next)
			// Chat Completions states the usage once, at the end.
			r.got.finished = r.got.finished || r.format == formatChat
		}
	}
	switch e.Type {
	case "message_stop", "response.completed", "response.incomplete", "response.failed":
		r.got.finished = true
	}
}

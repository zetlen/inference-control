package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// ceiling is where the arithmetic of a hold stops: in tokens, searches and billionths of a dollar. It is far
// above any real call, and thousands of calls at it still add up within an int64.
const ceiling int64 = 1e15

// maxAnswerPart is the most of an answer that is kept to read its usage: a line of a stream, an item of a
// Gemini array or a whole plain answer. It leaves room for generated images.
const maxAnswerPart = 64 << 20

// usage is the tokens and billable tool use of a call. Input leaves out tokens read from or written to the
// cache. CacheWrite holds total cache write tokens; CacheWrite1h is the subset with a 1-hour TTL.
type usage struct {
	Input          int64
	AudioInput     int64
	AudioCacheRead int64
	ImageInput     int64
	CacheRead      int64
	CacheWrite     int64
	CacheWrite1h   int64
	Output         int64
	AudioOutput    int64
	ImageOutput    int64
	WebSearches    int64
	Fast           bool
	Flex           bool
	USGeo          bool
	Speed          string
	InferenceGeo   string
	GeminiSearch   bool
}

func (u usage) promptTokens() int64 { return satAdd(satAdd(u.Input, u.CacheRead), u.CacheWrite) }
func (u usage) total() int64        { return satAdd(u.promptTokens(), u.Output) }

// satAdd and satMul add and multiply numbers that are not below zero, and stop at the ceiling. A wrapped
// number is negative or small, and would hold less than the call can use.
func satAdd(a, b int64) int64 {
	if a > ceiling-b {
		return ceiling
	}
	return a + b
}

func satMul(a, b int64) int64 {
	if a > 0 && b > ceiling/a {
		return ceiling
	}
	return a * b
}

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
	format              string
	stream              bool
	status              int
	buf                 []byte
	at                  int // how much of buf was searched for the end of its line or item
	depth               int // where the search of a Gemini item stands
	inString, escaped   bool
	named               int // the bytes of the names and queries that are kept
	got                 reported
	raw                 rawUsage
	searches            int64 // web searches among the items of a Responses answer
	gem                 geminiUsage
	geminiFinished      bool
	geminiBlocked       bool
	geminiGrounded      bool
	geminiSearchQueries map[string]bool
	jsonArrayMode       int // 0=init, 1=single object, 2=in JSON array, 3=array done
}

// tally is a number of tokens or searches that a backend states. One below zero makes the usage unreadable,
// because it would make room under a limit, and one above the ceiling counts as the ceiling.
type tally int64

func (c *tally) UnmarshalJSON(b []byte) error {
	var n int64
	if err := json.Unmarshal(b, &n); err != nil {
		return err
	}
	if n < 0 {
		return fmt.Errorf("a count cannot be %d", n)
	}
	*c = tally(min(n, ceiling))
	return nil
}

// rawUsage has the names the three formats use. Each is nil until the backend states it.
type rawUsage struct {
	Cost         *json.Number `json:"cost"`
	InputTokens  *tally       `json:"input_tokens"`
	OutputTokens *tally       `json:"output_tokens"`

	// Anthropic Messages. input_tokens leaves cache read and write tokens out.
	CacheRead     *tally            `json:"cache_read_input_tokens"`
	CacheWrite    *tally            `json:"cache_creation_input_tokens"`
	CacheCreation *rawCacheCreation `json:"cache_creation"`
	Iterations    []rawIteration    `json:"iterations"`
	ServerToolUse map[string]*tally `json:"server_tool_use"`
	Speed         *string           `json:"speed"`
	InferenceGeo  *string           `json:"inference_geo"`

	// OpenAI Responses. input_tokens includes the cached ones.
	InputDetails *details `json:"input_tokens_details"`

	// OpenAI Chat Completions. prompt_tokens includes the cached ones.
	PromptTokens     *tally   `json:"prompt_tokens"`
	CompletionTokens *tally   `json:"completion_tokens"`
	PromptDetails    *details `json:"prompt_tokens_details"`

	// OpenRouter adds this to both OpenAI formats. It is read apart from the rest, so that a count in a
	// form this program does not know leaves the tokens and the cost readable.
	ToolDetails json.RawMessage `json:"server_tool_use_details"`

	// OpenRouter says with these what the owner's own key at the provider was charged, which cost leaves out.
	OwnKey      json.RawMessage `json:"is_byok"`
	CostDetails json.RawMessage `json:"cost_details"`
}

// providerCharge is what the provider charged the owner's own key. Zero means that the backend does not say. A model
// that is free also costs nothing when its price is applied to the tokens.
func (u rawUsage) providerCharge() (usd, error) {
	var d struct {
		Charge json.Number `json:"upstream_inference_cost"`
	}
	if isNullRaw(u.CostDetails) {
		return 0, nil
	}
	if err := json.Unmarshal(u.CostDetails, &d); err != nil || d.Charge == "" {
		return 0, err
	}
	return parseUSD(d.Charge.String())
}

type rawIteration struct {
	Type          string            `json:"type"`
	Model         string            `json:"model"`
	InputTokens   *tally            `json:"input_tokens"`
	OutputTokens  *tally            `json:"output_tokens"`
	CacheRead     *tally            `json:"cache_read_input_tokens"`
	CacheWrite    *tally            `json:"cache_creation_input_tokens"`
	CacheCreation *rawCacheCreation `json:"cache_creation"`
}

type rawCacheCreation struct {
	Ephemeral5m *tally `json:"ephemeral_5m_input_tokens"`
	Ephemeral1h *tally `json:"ephemeral_1h_input_tokens"`
}

type details struct {
	Cached *tally `json:"cached_tokens"`
	Write  *tally `json:"cache_write_tokens"`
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
				dst.ServerToolUse = map[string]*tally{}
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
	if !isNullRaw(next.ToolDetails) {
		dst.ToolDetails = next.ToolDetails
	}
	if !isNullRaw(next.OwnKey) {
		dst.OwnKey = next.OwnKey
	}
	if !isNullRaw(next.CostDetails) {
		dst.CostDetails = next.CostDetails
	}
}

func (r *reader) Write(p []byte) (int, error) {
	if r.got.corruptUsage {
		return len(p), nil // nothing that follows can be believed
	}
	r.buf = append(r.buf, p...)
	if r.stream {
		for {
			i := bytes.IndexByte(r.buf[r.at:], '\n')
			if i < 0 {
				r.at = len(r.buf)
				break
			}
			r.line(r.buf[:r.at+i])
			r.buf, r.at = r.buf[r.at+i+1:], 0
		}
	} else if r.format == formatGemini {
		r.scanGeminiArray()
	}
	if len(r.buf) > maxAnswerPart {
		r.got.corruptUsage = true
	}
	if r.got.corruptUsage {
		r.buf = nil
	}
	return len(p), nil
}

// keep counts a name that stays in memory until the answer ends, and reports whether there is room for it.
func (r *reader) keep(name string) bool {
	r.named += len(name)
	if r.named > maxAnswerPart {
		r.got.corruptUsage = true
	}
	return !r.got.corruptUsage
}

// done returns what the whole answer said.
func (r *reader) done() reported {
	if r.stream {
		r.line(r.buf)
	} else if r.format == formatGemini {
		r.scanGeminiArray()
		if r.jsonArrayMode == 1 {
			r.geminiEvent(r.buf)
			r.got.finished = true
		} else if r.jsonArrayMode == 3 {
			r.got.finished = r.geminiFinished
		}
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
	v := func(ps ...*tally) int64 {
		for _, p := range ps {
			if p != nil {
				return int64(*p)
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
				g.Input = satAdd(g.Input, iu.Input)
				g.CacheRead = satAdd(g.CacheRead, iu.CacheRead)
				g.CacheWrite = satAdd(g.CacheWrite, iu.CacheWrite)
				g.CacheWrite1h = satAdd(g.CacheWrite1h, iu.CacheWrite1h)
				g.Output = satAdd(g.Output, iu.Output)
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
	} else if r.format == formatGemini {
		r.finishGemini(g)
	} else {
		d := details{}
		for _, x := range []*details{u.InputDetails, u.PromptDetails} {
			if x != nil {
				d = *x
			}
		}
		g.CacheRead, g.CacheWrite = v(d.Cached), v(d.Write)
		g.CacheWrite1h = g.CacheWrite
		g.WebSearches = r.searches
		var tools struct {
			WebSearches int64 `json:"web_search_requests"`
		}
		if !isNullRaw(u.ToolDetails) && json.Unmarshal(u.ToolDetails, &tools) == nil {
			g.WebSearches = max(g.WebSearches, tools.WebSearches)
		}
		g.Input = max(v(u.InputTokens, u.PromptTokens)-g.CacheRead-g.CacheWrite, 0)
		if r.format == formatEmbeddings {
			g.hasUsage = u.InputTokens != nil || u.PromptTokens != nil
		} else {
			g.hasUsage = (u.InputTokens != nil || u.PromptTokens != nil) && (u.OutputTokens != nil || u.CompletionTokens != nil)
		}
	}
	if u.Cost != nil {
		c, err := parseUSD(u.Cost.String())
		if err != nil {
			g.corruptUsage, g.hasUsage = true, false
			return *g
		}
		g.cost, g.hasCost = c, true
		if string(bytes.TrimSpace(u.OwnKey)) == "true" {
			charge, err := u.providerCharge()
			if err != nil {
				g.corruptUsage, g.hasUsage, g.hasCost = true, false, false
				return *g
			}
			// Without the charge the cost is unknown, and is estimated from the tokens.
			g.cost, g.hasCost = addUSD(c, charge), charge > 0
		}
	}
	return *g
}

func (r *reader) line(l []byte) {
	if d, ok := bytes.CutPrefix(bytes.TrimSpace(l), []byte("data:")); ok {
		if r.format == formatGemini {
			r.geminiEvent(d)
			return
		}
		r.event(d)
	}
}

func (r *reader) event(b []byte) {
	type box struct {
		Model  string          `json:"model"`
		Usage  json.RawMessage `json:"usage"`
		Output json.RawMessage `json:"output"`
	}
	var e struct {
		box
		Type     string          `json:"type"`
		Message  *box            `json:"message"`
		Response *box            `json:"response"`
		Item     json.RawMessage `json:"item"`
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
		if r.format == formatResponses {
			var items []json.RawMessage
			json.Unmarshal(x.Output, &items)
			var n int64
			for _, it := range items {
				n += searchItem(it)
			}
			// The end of a stream repeats the items that it sent one by one.
			r.searches = max(r.searches, n)
		}
		if len(x.Usage) > 0 && string(bytes.TrimSpace(x.Usage)) != "null" {
			var next rawUsage
			if json.Unmarshal(x.Usage, &next) != nil {
				r.got.corruptUsage = true
				continue
			}
			for name := range next.ServerToolUse {
				if _, ok := r.raw.ServerToolUse[name]; !ok && !r.keep(name) {
					return
				}
			}
			r.raw.merge(next)
			// Chat Completions states the usage once, at the end.
			r.got.finished = r.got.finished || r.format == formatChat
		}
	}
	if r.format == formatResponses && e.Type == "response.output_item.done" {
		r.searches += searchItem(e.Item)
	}
	switch e.Type {
	case "message_stop", "response.completed", "response.incomplete", "response.failed":
		r.got.finished = true
	}
}

// searchItem returns 1 for an item of a Responses answer that is a billed search. Opening a page and
// finding text in it have the same type and no fee.
func searchItem(raw json.RawMessage) int64 {
	var item struct {
		Type   string `json:"type"`
		Action struct {
			Type string `json:"type"`
		} `json:"action"`
	}
	if json.Unmarshal(raw, &item) != nil || item.Type != "web_search_call" || item.Action.Type == "open_page" || item.Action.Type == "find_in_page" {
		return 0
	}
	return 1
}

type geminiModalityCount struct {
	Modality   string `json:"modality"`
	TokenCount *tally `json:"tokenCount"`
}

type geminiUsage struct {
	PromptTokenCount           *tally                `json:"promptTokenCount"`
	CachedContentTokenCount    *tally                `json:"cachedContentTokenCount"`
	CandidatesTokenCount       *tally                `json:"candidatesTokenCount"`
	ToolUsePromptTokenCount    *tally                `json:"toolUsePromptTokenCount"`
	ThoughtsTokenCount         *tally                `json:"thoughtsTokenCount"`
	TotalTokenCount            *tally                `json:"totalTokenCount"`
	ServiceTier                string                `json:"serviceTier"`
	PromptTokensDetails        []geminiModalityCount `json:"promptTokensDetails"`
	CacheTokensDetails         []geminiModalityCount `json:"cacheTokensDetails"`
	CandidatesTokensDetails    []geminiModalityCount `json:"candidatesTokensDetails"`
	ToolUsePromptTokensDetails []geminiModalityCount `json:"toolUsePromptTokensDetails"`
}

func (dst *geminiUsage) merge(next geminiUsage) {
	if next.PromptTokenCount != nil {
		dst.PromptTokenCount = next.PromptTokenCount
	}
	if next.CachedContentTokenCount != nil {
		dst.CachedContentTokenCount = next.CachedContentTokenCount
	}
	if next.CandidatesTokenCount != nil {
		dst.CandidatesTokenCount = next.CandidatesTokenCount
	}
	if next.ToolUsePromptTokenCount != nil {
		dst.ToolUsePromptTokenCount = next.ToolUsePromptTokenCount
	}
	if next.ThoughtsTokenCount != nil {
		dst.ThoughtsTokenCount = next.ThoughtsTokenCount
	}
	if next.TotalTokenCount != nil {
		dst.TotalTokenCount = next.TotalTokenCount
	}
	if next.ServiceTier != "" {
		dst.ServiceTier = next.ServiceTier
	}
	if next.PromptTokensDetails != nil {
		dst.PromptTokensDetails = next.PromptTokensDetails
	}
	if next.CacheTokensDetails != nil {
		dst.CacheTokensDetails = next.CacheTokensDetails
	}
	if next.CandidatesTokensDetails != nil {
		dst.CandidatesTokensDetails = next.CandidatesTokensDetails
	}
	if next.ToolUsePromptTokensDetails != nil {
		dst.ToolUsePromptTokensDetails = next.ToolUsePromptTokensDetails
	}
}

// scanGeminiArray incrementally extracts elements from a streamGenerateContent JSON array ([{...},{...}])
// without buffering already-processed chunks indefinitely.
func (r *reader) scanGeminiArray() {
	for {
		if r.jsonArrayMode == 0 {
			trimmed := bytes.TrimLeft(r.buf, " \t\r\n")
			if len(trimmed) == 0 {
				r.buf = r.buf[:0]
				return
			}
			switch trimmed[0] {
			case '[':
				r.buf = trimmed[1:]
				r.jsonArrayMode = 2
			default:
				r.jsonArrayMode = 1
				return
			}
		}
		if r.jsonArrayMode != 2 {
			return
		}
		if r.at == 0 {
			r.buf = bytes.TrimLeft(r.buf, " \t\r\n,")
			if len(r.buf) == 0 {
				return
			}
			if r.buf[0] == ']' {
				r.buf = r.buf[1:]
				r.jsonArrayMode = 3
				return
			}
			if r.buf[0] != '{' {
				r.got.corruptUsage = true
				r.jsonArrayMode = 3
				return
			}
		}
		end := r.itemEnd()
		if end < 0 {
			return
		}
		r.geminiEvent(r.buf[:end])
		r.buf, r.at = r.buf[end:], 0
	}
}

// itemEnd returns where the object at the start of buf ends, or -1 when the rest of it has not arrived. It
// goes on from where it stopped, so that an item that arrives in many pieces is read once.
func (r *reader) itemEnd() int {
	for ; r.at < len(r.buf); r.at++ {
		c := r.buf[r.at]
		switch {
		case r.escaped:
			r.escaped = false
		case r.inString:
			r.escaped, r.inString = c == '\\', c != '"'
		case c == '"':
			r.inString = true
		case c == '{':
			r.depth++
		case c == '}':
			if r.depth--; r.depth == 0 {
				return r.at + 1
			}
		}
	}
	return -1
}

func (r *reader) geminiEvent(b []byte) {
	b = bytes.TrimSpace(b)
	if len(b) == 0 {
		return
	}
	var e struct {
		Error          json.RawMessage `json:"error"`
		ModelVersion   string          `json:"modelVersion"`
		UsageMetadata  json.RawMessage `json:"usageMetadata"`
		PromptFeedback *struct {
			BlockReason string `json:"blockReason"`
		} `json:"promptFeedback"`
		Candidates []struct {
			FinishReason      string `json:"finishReason"`
			GroundingMetadata *struct {
				WebSearchQueries   []string          `json:"webSearchQueries"`
				ImageSearchQueries []string          `json:"imageSearchQueries"`
				GroundingChunks    []json.RawMessage `json:"groundingChunks"`
				GroundingSupports  []json.RawMessage `json:"groundingSupports"`
			} `json:"groundingMetadata"`
		} `json:"candidates"`
	}
	if json.Unmarshal(b, &e) != nil {
		if bytes.Contains(b, []byte(`"usageMetadata"`)) {
			r.got.corruptUsage = true
		}
		return
	}
	if len(e.Error) > 0 && string(bytes.TrimSpace(e.Error)) != "null" {
		if r.status < 300 {
			r.got.corruptUsage = true
		}
		return
	}
	if e.ModelVersion != "" {
		r.got.model = e.ModelVersion
	}
	if e.PromptFeedback != nil && e.PromptFeedback.BlockReason != "" && e.PromptFeedback.BlockReason != "BLOCK_REASON_UNSPECIFIED" {
		r.geminiBlocked = true
		r.geminiFinished = true
	}
	for _, cand := range e.Candidates {
		if cand.FinishReason != "" && cand.FinishReason != "FINISH_REASON_UNSPECIFIED" {
			r.geminiFinished = true
		}
		if gm := cand.GroundingMetadata; gm != nil {
			for _, queries := range [][]string{gm.WebSearchQueries, gm.ImageSearchQueries} {
				for _, q := range queries {
					if q = strings.TrimSpace(q); q == "" || r.geminiSearchQueries[q] {
						continue
					}
					if !r.keep(q) {
						return
					}
					if r.geminiSearchQueries == nil {
						r.geminiSearchQueries = map[string]bool{}
					}
					r.geminiSearchQueries[q] = true
				}
			}
			if len(gm.GroundingChunks) > 0 || len(gm.GroundingSupports) > 0 {
				r.geminiGrounded = true
			}
			for _, chunk := range gm.GroundingChunks {
				if bytes.Contains(chunk, []byte(`"maps"`)) {
					r.got.unknownToolFee = true
				}
			}
		}
	}
	if len(e.UsageMetadata) > 0 && string(bytes.TrimSpace(e.UsageMetadata)) != "null" {
		var next geminiUsage
		if json.Unmarshal(e.UsageMetadata, &next) != nil {
			r.got.corruptUsage = true
			return
		}
		for _, list := range [][]geminiModalityCount{next.PromptTokensDetails, next.CacheTokensDetails, next.CandidatesTokensDetails, next.ToolUsePromptTokensDetails} {
			for _, item := range list {
				if item.TokenCount == nil {
					r.got.corruptUsage = true
					return
				}
			}
		}
		r.gem.merge(next)
	}
	if r.stream {
		r.got.finished = r.geminiFinished
	}
}

func (r *reader) finishGemini(g *reported) {
	g.GeminiSearch = true
	if len(r.geminiSearchQueries) > 0 {
		g.WebSearches = int64(len(r.geminiSearchQueries))
	} else if r.geminiGrounded {
		g.WebSearches = 1
	}
	u := r.gem
	if u.PromptTokenCount == nil || (u.CandidatesTokenCount == nil && u.ThoughtsTokenCount == nil && !r.geminiBlocked) {
		g.hasUsage = false
		return
	}
	promptTotal := int64(*u.PromptTokenCount)
	if u.ToolUsePromptTokenCount != nil {
		promptTotal += int64(*u.ToolUsePromptTokenCount)
	}
	var cached int64
	if u.CachedContentTokenCount != nil {
		cached = int64(*u.CachedContentTokenCount)
	}
	if cached > promptTotal {
		g.corruptUsage = true
		g.hasUsage = false
		return
	}
	g.CacheRead = cached
	g.Input = promptTotal - cached
	if u.CandidatesTokenCount != nil {
		g.Output += int64(*u.CandidatesTokenCount)
	}
	if u.ThoughtsTokenCount != nil {
		g.Output += int64(*u.ThoughtsTokenCount)
	}
	if u.TotalTokenCount == nil || int64(*u.TotalTokenCount) > promptTotal+g.Output {
		g.corruptUsage = true
		g.hasUsage = false
		return
	}
	if u.ServiceTier != "" {
		switch u.ServiceTier {
		case "standard", "unspecified", "STANDARD", "UNSPECIFIED":
			g.Speed = "standard"
			g.Fast = false
			g.Flex = false
		case "flex", "FLEX":
			g.Speed = "flex"
			g.Fast = false
			g.Flex = true
		case "priority", "PRIORITY":
			g.Speed = "priority"
			g.Fast = true
			g.Flex = false
		default:
			g.corruptUsage = true
			g.hasUsage = false
			return
		}
	}
	sumMods := func(lists ...[]geminiModalityCount) (audio, image int64, bad bool) {
		for _, list := range lists {
			for _, m := range list {
				switch m.Modality {
				case "", "MODALITY_UNSPECIFIED", "TEXT", "VIDEO":
				case "AUDIO":
					audio = satAdd(audio, int64(*m.TokenCount))
				case "IMAGE", "DOCUMENT":
					image = satAdd(image, int64(*m.TokenCount))
				default:
					if *m.TokenCount > 0 {
						return 0, 0, true
					}
				}
			}
		}
		return audio, image, false
	}
	audioPrompt, imagePrompt, badIn := sumMods(u.PromptTokensDetails, u.ToolUsePromptTokensDetails)
	audioCache, imageCache, badCache := sumMods(u.CacheTokensDetails)
	audioOut, imageOut, badOut := sumMods(u.CandidatesTokensDetails)
	if badIn || badCache || badOut {
		g.corruptUsage = true
		g.hasUsage = false
		return
	}
	g.AudioCacheRead = min(audioCache, g.CacheRead)
	g.AudioInput = min(max(audioPrompt-g.AudioCacheRead, 0), g.Input)
	g.ImageInput = min(max(imagePrompt-imageCache, 0), g.Input-g.AudioInput)
	g.AudioOutput = min(audioOut, g.Output)
	g.ImageOutput = min(imageOut, g.Output-g.AudioOutput)
	g.hasUsage = true
}

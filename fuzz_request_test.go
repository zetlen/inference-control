package main

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

// requestFormats are the five formats a request can arrive in.
var requestFormats = []string{formatAnthropic, formatResponses, formatChat, formatEmbeddings, formatGemini}

func pickFormat(which int) string {
	return requestFormats[((which%len(requestFormats))+len(requestFormats))%len(requestFormats)]
}

// issueBody is the example in issue 23: a hold that overflowed.
func issueBody() []byte {
	tools := make([]map[string]any, 73)
	for i := range tools {
		tools[i] = map[string]any{"type": "web_search", "name": "web_search", "max_uses": 1000}
	}
	b, _ := json.Marshal(map[string]any{"model": "claude-opus-5-5", "max_tokens": 1000, "n_predict": int64(1e12), "n": 128,
		"messages": []any{map[string]any{"role": "user", "content": "hi"}}, "tools": tools})
	return b
}

func FuzzNoRequestHoldsLessThanNothing(f *testing.F) {
	f.Add(0, issueBody())
	f.Add(0, []byte(`{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`))
	f.Add(0, []byte(`{"model":"claude-opus-5-5","max_tokens":100,"speed":"fast","inference_geo":"us","tools":[{"type":"web_search_20250305","name":"web_search","max_uses":3}],"messages":[{"role":"user","content":"hi"}]}`))
	f.Add(1, []byte(`{"model":"gpt-6.1-terra","max_output_tokens":100,"tools":[{"type":"web_search"}],"input":"hi"}`))
	f.Add(1, []byte(`{"model":"gpt-6.1-terra","max_output_tokens":50,"stream":true,"input":"hi"}`))
	f.Add(2, []byte(`{"model":"gpt-6.1-terra","max_completion_tokens":100,"messages":[{"role":"user","content":"hi"}]}`))
	f.Add(2, []byte(`{"model":"gpt-6.1-terra","max_tokens":10,"n":2,"max_tool_calls":4,"messages":[{"role":"user","content":"hi"}]}`))
	f.Add(3, []byte(`{"model":"text-embedding-3-small","input":"hello"}`))
	f.Add(3, []byte(`{"model":"text-embedding-3-small","input":["a","b"]}`))
	f.Add(4, []byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`))
	f.Add(4, []byte(`{"model":"models/gemini-2.5-flash","contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64,"candidateCount":2}}`))
	f.Fuzz(func(t *testing.T, which int, body []byte) {
		format := pickFormat(which)
		if readable(body) != nil {
			return // the server refuses this before it is read
		}
		q, err := readRequest(format, body)
		if err != nil {
			return
		}
		conversationKey(1, format, q.model, q.fields)
		for _, model := range []string{"m", "claude-x"} {
			u := q.most(model)
			v := reflect.ValueOf(u)
			for i := range v.NumField() {
				if fv := v.Field(i); fv.Kind() == reflect.Int64 && fv.Int() < 0 {
					t.Fatalf("%s: most(%q).%s is %d", format, model, v.Type().Field(i).Name, fv.Int())
				}
			}
			if u.Input < 0 || u.total() < 0 || u.total() > ceiling {
				t.Fatalf("%s: most(%q) is %+v, with total %d above the ceiling %d or below zero", format, model, u, u.total(), ceiling)
			}
		}
	})
}

// knobs are the numbers that can raise the hold of a call, by format. Each is written into the body by
// bodyWith. An absent bound means no bound, so every knob takes a value of at least 1.
var knobs = map[string][]string{
	formatAnthropic:  {"max_tokens", "n", "n_predict", "max_uses", "fallback0", "fallback1", "fallback2"},
	formatResponses:  {"max_output_tokens", "n", "n_predict", "max_tool_calls", "fallback0", "fallback1", "fallback2"},
	formatChat:       {"max_completion_tokens", "max_tokens", "n", "n_predict", "max_tool_calls", "fallback0", "fallback1", "fallback2"},
	formatEmbeddings: {"n", "n_predict", "fallback0", "fallback1", "fallback2"},
	formatGemini:     {"maxOutputTokens", "candidateCount", "thinkingBudget"},
}

// bodyWith builds a request of the format with each knob set to its value.
func bodyWith(format string, v map[string]int64) []byte {
	body := map[string]any{"model": "m"}
	var fallbacks []map[string]any
	gen := map[string]any{}
	for name, n := range v {
		switch {
		case name == "max_uses":
			body["tools"] = []any{map[string]any{"type": "web_search_20250305", "name": "web_search", "max_uses": n}}
		case strings.HasPrefix(name, "fallback"):
			fallbacks = append(fallbacks, map[string]any{"model": "a", "max_tokens": n})
		case format == formatGemini && name == "thinkingBudget":
			gen["thinkingConfig"] = map[string]any{"thinkingBudget": n}
		case format == formatGemini:
			gen[name] = n
		default:
			body[name] = n
		}
	}
	if len(fallbacks) > 0 {
		body["fallbacks"] = fallbacks
	}
	if format == formatGemini {
		body = map[string]any{"contents": []any{map[string]any{"parts": []any{map[string]any{"text": "hi"}}}}, "generationConfig": gen}
	}
	b, _ := json.Marshal(body)
	return b
}

func FuzzARaisedBoundNeverLowersTheHold(f *testing.F) {
	f.Add(0, 0, uint32(100), uint32(50), uint8(0))       // max_tokens of Anthropic
	f.Add(0, 3, uint32(1), uint32(1), uint8(0))          // max_uses of a web search
	f.Add(0, 6, uint32(2), uint32(1), uint8(0))          // the third fallback's max_tokens
	f.Add(1, 0, uint32(7), uint32(1), uint8(2))          // max_output_tokens of Responses
	f.Add(2, 4, uint32(3), uint32(9), uint8(1))          // max_tool_calls of Chat
	f.Add(3, 1, uint32(128), uint32(1), uint8(3))        // n of embeddings, scaled up
	f.Add(4, 2, uint32(4), uint32(4), uint8(0))          // thinkingBudget of Gemini
	f.Add(0, 2, uint32(4000000000), uint32(1), uint8(3)) // n_predict near the largest count
	f.Fuzz(func(t *testing.T, which, pick int, base, raise uint32, scale uint8) {
		format := pickFormat(which)
		names := knobs[format]
		name := names[((pick%len(names))+len(names))%len(names)]
		mul := []int64{1, 10, 1000, 1_000_000}[scale%4]
		lo := max(int64(base)*mul, 1)
		hi := map[string]int64{}
		values := map[string]int64{}
		for _, k := range names {
			values[k] = lo
		}
		for k, v := range values {
			hi[k] = v
		}
		hi[name] = lo + int64(raise)*mul
		q1, err1 := readRequest(format, bodyWith(format, values))
		q2, err2 := readRequest(format, bodyWith(format, hi))
		if err1 != nil || err2 != nil {
			return
		}
		u1, u2 := q1.most("m"), q2.most("m")
		if u2.Input < u1.Input || u2.Output < u1.Output || u2.WebSearches < u1.WebSearches || u2.total() < u1.total() {
			t.Fatalf("%s: raising %s from %d to %d lowered the hold\nfrom %+v\nto   %+v", format, name, lo, hi[name], u1, u2)
		}
	})
}

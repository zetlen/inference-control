package main

import (
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
)

func TestABackendCannotMakeRoomUnderALimitWithFalseUsage(t *testing.T) {
	const huge = math.MaxInt64
	var body atomic.Value
	x, fg := startWithGoogle(t, func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, body.Load().(string)) })
	fg.onCall = func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, body.Load().(string)) }
	const chat = `{"model":"gpt-6.1-terra","max_tokens":100,"messages":[]}`
	const gem = `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":100}}`
	for _, c := range []struct {
		what, path, request, answer string
		held                        bool // the answer says nothing that can be believed
	}{
		{"counts that add up past an int64", pathMessages, opus, fmt.Sprintf(`{"usage":{"input_tokens":1,"output_tokens":1,"iterations":[{"input_tokens":%d,"output_tokens":%[1]d},{"input_tokens":%[1]d,"output_tokens":%[1]d}]}}`, huge), false},
		{"cache writes that add up past an int64", pathMessages, opus, fmt.Sprintf(`{"usage":{"input_tokens":1,"output_tokens":1,"cache_creation":{"ephemeral_5m_input_tokens":%d,"ephemeral_1h_input_tokens":%[1]d}}}`, huge), false},
		{"counts in Gemini that add up past an int64", pathGemini, gem, fmt.Sprintf(`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":%d,"toolUsePromptTokenCount":%[1]d,"candidatesTokenCount":%[1]d,"thoughtsTokenCount":%[1]d,"totalTokenCount":1}}`, huge), false},
		{"a cost near the end of an int64", pathChat, chat, `{"usage":{"prompt_tokens":1,"completion_tokens":1,"cost":9000000000}}`, false},
		{"counts below zero", pathMessages, opus, `{"usage":{"input_tokens":-1000000,"output_tokens":-1000000}}`, true},
		{"counts below zero in an iteration", pathMessages, opus, `{"usage":{"input_tokens":1,"output_tokens":1,"iterations":[{"input_tokens":-5,"output_tokens":1}]}}`, true},
		{"counts below zero in Chat", pathChat, chat, `{"usage":{"prompt_tokens":-5,"completion_tokens":-5}}`, true},
		{"cached tokens below zero in Chat", pathChat, chat, `{"usage":{"prompt_tokens":5,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":-5}}}`, true},
		{"a cost below zero", pathChat, chat, `{"usage":{"prompt_tokens":1,"completion_tokens":1,"cost":-1}}`, true},
		{"a model's name that the database refuses", pathMessages, opus, `{"model":"a\u0000b","usage":{"input_tokens":1,"output_tokens":1}}`, false},
	} {
		body.Store(c.answer)
		k := x.key(`{"name":"attacked","limits":[{"period":"total","usd":1000,"tokens":1000000}]}`)
		// Two calls, so that what the database adds up for the key could also pass an int64.
		for range 2 {
			x.do("POST", c.path, k, c.request)
		}
		got := x.calls()[0]
		if got.EndedAt == nil {
			t.Errorf("%s: the call never ended: %+v", c.what, got)
			continue
		}
		if got.Tokens < 1 || got.Tokens > ceiling || got.Cost < 1 || got.Cost > usd(ceiling) || got.Input < 0 || got.Output < 0 {
			t.Errorf("%s: recorded %+v", c.what, got)
		}
		if held := got.CostSource == costHeld; held != c.held {
			t.Errorf("%s: the source of the cost is %s", c.what, got.CostSource)
		}
		if resp, b := x.do("GET", "/v1/key", k, ""); resp.StatusCode != 200 || strings.Contains(b, `"spent_tokens":-`) {
			t.Errorf("%s: the key's status is %d %s", c.what, resp.StatusCode, b)
		}
	}
	// One backend's false counts must not take the metrics of the others away.
	x.scrapeMetrics()
}

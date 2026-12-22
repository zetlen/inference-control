package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"testing"
)

// TestACallSettlesForNoMoreThanItsHold bills each call as much as its request lets a backend bill.
func TestACallSettlesForNoMoreThanItsHold(t *testing.T) {
	const gemini = "/v1beta/models/gemini-3.1-pro-preview:generateContent"
	for _, c := range []struct{ what, path, request, answer string }{
		{"a fallback to a dearer model", pathMessages,
			`{"model":"gpt-6.1-terra","max_tokens":1000,"fallbacks":[{"model":"maker/unpriced"}],"messages":[{"role":"user","content":"hi"}]}`,
			`{"usage":{"input_tokens":10,"output_tokens":1000,"iterations":[{"type":"message","model":"openai/gpt-6.1-terra","input_tokens":10,"output_tokens":0},{"type":"fallback_message","model":"maker/unpriced","input_tokens":10,"output_tokens":1000}]}}`},
		{"a conversation that is summed up first", pathMessages,
			`{"model":"claude-opus-5-5","max_tokens":4000,"context_management":{"edits":[{"type":"compact_20260112"}]},"messages":[{"role":"user","content":"hi"}]}`,
			`{"usage":{"input_tokens":100,"output_tokens":4000,"iterations":[{"type":"compaction","input_tokens":150,"output_tokens":4000},{"type":"message","input_tokens":4100,"output_tokens":4000}]}}`},
		{"searches in Chat, which has no max_tool_calls", pathChat,
			`{"model":"gpt-6.1-terra","max_tokens":100,"max_tool_calls":0,"tools":[{"type":"openrouter:web_search"}],"messages":[]}`,
			`{"usage":{"prompt_tokens":10,"completion_tokens":100,"cost":0.30051,"server_tool_use_details":{"web_search_requests":30}}}`},
		{"a flex call whose answer names no tier", gemini,
			`{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"flex","generationConfig":{"maxOutputTokens":1000}}`,
			`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":1000,"totalTokenCount":1020},"modelVersion":"gemini-3.1-pro-preview"}`},
		{"a call with no maximum output", pathResponses,
			`{"model":"gpt-6.1-terra","input":"hi"}`,
			`{"usage":{"input_tokens":10,"output_tokens":128000,"cost":0.64001}}`},
	} {
		t.Run(c.what, func(t *testing.T) {
			var x *setup
			var held call
			backend := func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				if calls, err := x.s.store.calls(context.Background(), 0, 0, 1); err == nil && len(calls) == 1 {
					held = calls[0]
				}
				w.Header().Set("Content-Type", "application/json")
				io.WriteString(w, c.answer)
			}
			var fg *fakeGoogle
			x, fg = startWithGoogle(t, backend)
			fg.onCall = backend
			// A model that costs more than the estimate for the backend.
			x.admin("PUT", "/api/backends/fake", `{"base_url":"`+x.backURL+`","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic","responses","chat"],"check_models":{"anthropic":"claude-opus-5-5","responses":"gpt-6.1-terra","chat":"gpt-6.1-terra"},"estimate":{"input":10,"output":50},"prices":{"maker/unpriced":{"input":150,"output":600}}}`, 200)
			if resp, b := x.do("POST", c.path, x.key(roomy), c.request); resp.StatusCode != 200 {
				t.Fatalf("got %d %s", resp.StatusCode, b)
			}
			got := x.calls()[0]
			if got.CostSource == costHeld || got.Cost > held.Cost || got.Tokens > held.Tokens {
				t.Errorf("held %d tokens and $%s, settled %d tokens and $%s (%s)", held.Tokens, held.Cost, got.Tokens, got.Cost, got.CostSource)
			}
		})
	}
}

func TestSummingUpTheConversationCountsAgainstTheMostOutput(t *testing.T) {
	for edit, want := range map[string]int64{"compact_20260112": 200, "clear_thinking_20251015": 100} {
		q, err := readRequest(formatAnthropic, []byte(`{"model":"m","max_tokens":100,"context_management":{"edits":[{"type":"`+edit+`"}]},"messages":[]}`))
		if err != nil {
			t.Fatal(err)
		}
		if got := q.most("m").Output; got != want {
			t.Errorf("%s: held %d output tokens, want %d", edit, got, want)
		}
	}
}

func TestAHigherLimitOnSearchesNeverLowersTheHold(t *testing.T) {
	for format, body := range map[string]string{
		formatAnthropic: `{"model":"m","max_tokens":100,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":%s}]}`,
		formatResponses: `{"model":"m","max_output_tokens":100,"input":"hi","tools":[{"type":"web_search"}],"max_tool_calls":%s}`,
	} {
		var before usage
		for _, n := range []string{"1", "30", "500", "1000", "1001", "4294967296", "1099511627776", "1152921504606846976", "9223372036854775808", "1e300", "1e400"} {
			q, err := readRequest(format, fmt.Appendf(nil, body, n))
			if err != nil {
				t.Fatal(err)
			}
			got := q.most("m")
			if got.WebSearches < before.WebSearches || got.Output < before.Output {
				t.Errorf("%s: %s searches hold %d and %d output tokens, less than a lower limit's %d and %d", format, n, got.WebSearches, got.Output, before.WebSearches, before.Output)
			}
			before = got
		}
		if before.WebSearches < 1e12 {
			t.Errorf("%s: the highest limit holds only %d searches", format, before.WebSearches)
		}
	}
}

func TestLinkedAudioIsRefused(t *testing.T) {
	if _, err := readRequest(formatChat, []byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"https://example.com/a.mp3"}}]}]}`)); err == nil {
		t.Error("a link to audio, whose length is not known, was not refused")
	}
}

func TestASearchHoldsAShortAnswerAndCountsAWholeOneAgainstTheMostOutput(t *testing.T) {
	for _, c := range []struct {
		maxTokens, searches, hold, most int64
	}{
		{128_000, 8, 160_000, 1_152_000}, // a web search of Claude Code
		{100, 8, 900, 900},
	} {
		q, err := readRequest(formatAnthropic, fmt.Appendf(nil, `{"model":"m","max_tokens":%d,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":%d}]}`, c.maxTokens, c.searches))
		if err != nil {
			t.Fatal(err)
		}
		if got := q.most("m").Output; got != c.hold {
			t.Errorf("%d tokens and %d searches: held %d output tokens, want %d", c.maxTokens, c.searches, got, c.hold)
		}
		for limit, ok := range map[int64]bool{c.most: true, c.most - 1: false} {
			if err := (restrictions{MaxOutputTokens: &limit}).allowOutput(formatAnthropic, q); (err == nil) != ok {
				t.Errorf("%d tokens and %d searches under a max-output-tokens of %d: got %v", c.maxTokens, c.searches, limit, err)
			}
		}
	}
}

func TestUnboundedCallsHoldTheModelsListedOutputLimit(t *testing.T) {
	const body = `{"model":"gpt-6.1-terra","input":"hi"}`
	const modelsJSON = `{"data":[` +
		`{"id":"openai/gpt-6.1-terra","pricing":{"prompt":"0.000001","completion":"0.000005"},"top_provider":{"max_completion_tokens":200000}},` +
		`{"id":"openai/gpt-small","pricing":{"prompt":"0.000001","completion":"0.000005"},"top_provider":{"max_completion_tokens":8192}},` +
		`{"id":"openai/gpt-unlisted","pricing":{"prompt":"0.000001","completion":"0.000005"}},` +
		`{"id":"anthropic/claude-opus-5.5","pricing":{"prompt":"0.000004","completion":"0.00002"},"top_provider":{"max_completion_tokens":128000}}` +
		`]}`
	const anthropicModels = `{"data":[{"id":"claude-haiku-5-5","type":"model","max_tokens":64000}],"has_more":false}`

	var held call
	var x *setup
	onCall := func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if calls, err := x.s.store.calls(context.Background(), 0, 0, 1); err == nil && len(calls) == 1 {
			held = calls[0]
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"usage":{"input_tokens":10,"output_tokens":5}}`)
	}

	orBack := newFallbackBackend(t, modelsJSON, func(w http.ResponseWriter, r *http.Request, _ []byte) { onCall(w, r) })
	antBack := newFallbackBackend(t, anthropicModels, func(w http.ResponseWriter, r *http.Request, _ []byte) { onCall(w, r) })
	x = newCleanGateway(t)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic","responses","chat"],"check_models":{"anthropic":"claude-opus-5-5","responses":"gpt-6.1-terra","chat":"gpt-6.1-terra"},"estimate":{"input":10,"output":50},"position":0}`, orBack.server.URL), 200)
	x.admin("PUT", "/api/backends/anthropic", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-haiku-5-5"},"estimate":{"input":1,"output":5},"position":1}`, antBack.server.URL), 200)
	k := x.key(roomy)

	for _, c := range []struct {
		what, path, req string
		wantOut         int64
	}{
		{"OpenRouter top_provider.max_completion_tokens above default", pathResponses, body, 200_000},
		{"OpenRouter top_provider.max_completion_tokens below default never lowers hold", pathResponses, `{"model":"gpt-small","input":"hi"}`, defaultMaxOutput},
		{"explicit max_output_tokens overrides listed limit", pathResponses, `{"model":"gpt-6.1-terra","max_output_tokens":500,"input":"hi"}`, 500},
		{"OpenRouter listed limit multiplied by n", pathChat, `{"model":"gpt-6.1-terra","n":2,"messages":[{"role":"user","content":"hi"}]}`, 400_000},
		{"unlisted model falls back to defaultMaxOutput", pathResponses, `{"model":"gpt-unlisted","input":"hi"}`, defaultMaxOutput},
		{"Anthropic /v1/models max_tokens lowers hold below default", pathMessages, `{"model":"anthropic/claude-haiku-5-5","messages":[{"role":"user","content":"hi"}]}`, 64_000},
	} {
		t.Run(c.what, func(t *testing.T) {
			held = call{}
			if resp, b := x.do("POST", c.path, k, c.req); resp.StatusCode != 200 {
				t.Fatalf("got %d %s", resp.StatusCode, b)
			}
			wantTokens := int64(len(c.req)) + c.wantOut
			if held.Tokens != wantTokens {
				t.Errorf("held %d tokens, want %d (%d prompt bytes + %d output)", held.Tokens, wantTokens, len(c.req), c.wantOut)
			}
		})
	}

	t.Run("unbounded fallback uses fallback model listed output limit", func(t *testing.T) {
		req := `{"model":"gpt-small","fallbacks":[{"model":"openai/gpt-6.1-terra"}],"messages":[{"role":"user","content":"hi"}]}`
		held = call{}
		if resp, b := x.do("POST", pathMessages, k, req); resp.StatusCode != 200 {
			t.Fatalf("got %d %s", resp.StatusCode, b)
		}
		// Primary prompt + primary output (128,000; top_provider 8,192 does not lower) + fallback re-reads (prompt + 128,000) + fallback output (200,000).
		wantTokens := 2*int64(len(req)) + 2*defaultMaxOutput + 200_000
		if held.Tokens != wantTokens {
			t.Errorf("held %d tokens, want %d", held.Tokens, wantTokens)
		}
	})

	t.Run("default fallback holds at least defaultMaxOutput", func(t *testing.T) {
		req := `{"model":"anthropic/claude-haiku-5-5","fallbacks":"default","messages":[{"role":"user","content":"hi"}]}`
		held = call{}
		if resp, b := x.do("POST", pathMessages, k, req); resp.StatusCode != 200 {
			t.Fatalf("got %d %s", resp.StatusCode, b)
		}
		// Primary prompt + primary output (64,000) + fallback re-reads (prompt + 64,000) + fallback output (128,000).
		wantTokens := 2*int64(len(req)) + 2*64_000 + defaultMaxOutput
		if held.Tokens != wantTokens {
			t.Errorf("held %d tokens, want %d", held.Tokens, wantTokens)
		}
	})
}

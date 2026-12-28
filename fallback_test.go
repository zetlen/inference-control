package main

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeBackend struct {
	server *httptest.Server
	mu     sync.Mutex
	calls  []recordedReq
	handle func(w http.ResponseWriter, r *http.Request, body []byte)
}

type recordedReq struct {
	path string
	body string
}

func (fb *fakeBackend) recorded() []recordedReq {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	return append([]recordedReq{}, fb.calls...)
}

func (fb *fakeBackend) reset() {
	fb.mu.Lock()
	defer fb.mu.Unlock()
	fb.calls = nil
}

func newFallbackBackend(t *testing.T, modelsJSON string, h func(w http.ResponseWriter, r *http.Request, body []byte)) *fakeBackend {
	t.Helper()
	fc := newFakeChecks()
	fb := &fakeBackend{handle: h}
	fb.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, modelsJSON)
			return
		}
		if r.Header.Get("User-Agent") == checkProgram {
			fc.ServeHTTP(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		fb.mu.Lock()
		fb.calls = append(fb.calls, recordedReq{path: r.RequestURI, body: string(body)})
		fb.mu.Unlock()
		fb.handle(w, r, body)
	}))
	t.Cleanup(fb.server.Close)
	return fb
}

func newCleanGateway(t *testing.T) *setup {
	t.Helper()
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	return x
}

func putAnthropicBackend(x *setup, name, url, auth, estimate string, position int) {
	x.t.Helper()
	body := fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":%q,"formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":%s,"position":%d}`,
		url, auth, estimate, position)
	x.admin("PUT", "/api/backends/"+name, body, 200)
}

func writeAnthropicOK(w http.ResponseWriter, model string) {
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprintf(w, `{"model":%q,"usage":{"input_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":20}}`, model)
}

func TestFallbackSameModelBeforeDifferentModel(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5","pricing":{"prompt":"0.000005","completion":"0.000025"}},{"id":"claude-sonnet-5-5","pricing":{"prompt":"0.000003","completion":"0.000015"}}],"has_more":false}`
	anth := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.WriteHeader(529)
		io.WriteString(w, `{"error":{"message":"overloaded"}}`)
	})
	or := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", anth.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, or.server.URL), 200)
	x.admin("PUT", "/api/rules", `fallback claude-opus-5-5 { try claude-sonnet-5-5 }`, 200)

	k := x.key(roomy)
	resp, b := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 {
		t.Fatalf("got %d %s, want 200", resp.StatusCode, b)
	}
	if resp.Header.Get("X-Inference-Backend") != "openrouter" || resp.Header.Get("X-Inference-Model") != "claude-opus-5-5" {
		t.Fatalf("unexpected headers: backend=%q model=%q", resp.Header.Get("X-Inference-Backend"), resp.Header.Get("X-Inference-Model"))
	}
	if resp.Header.Get("X-Inference-Control-Call") == "" || resp.Header.Get("X-Inference-Control-Remaining-USD") == "" {
		t.Fatalf("missing call/remaining headers: %v", resp.Header)
	}
	calls := x.calls()
	var failed, ok *call
	for i := range calls {
		if calls[i].Backend == "anthropic" && calls[i].Status == 529 {
			failed = &calls[i]
		}
		if calls[i].Backend == "openrouter" && calls[i].Status == 200 {
			ok = &calls[i]
		}
	}
	if failed == nil || failed.Cost != 0 || failed.CostSource != costNone {
		t.Fatalf("expected anthropic 529 settled with cost=0 none, got %+v (all=%+v)", failed, calls)
	}
	if ok == nil || ok.ModelSent != "claude-opus-5-5" {
		t.Fatalf("expected openrouter 200 for claude-opus-5-5, got %+v", ok)
	}
}

func TestFallbackSpecificityAndBodyPreservation(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"},{"id":"claude-sonnet-5-5"},{"id":"claude-haiku-5-5"}],"has_more":false}`
	b := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		if strings.Contains(string(body), `"claude-opus-5-5"`) {
			w.WriteHeader(503)
			io.WriteString(w, `{"error":{"message":"down"}}`)
			return
		}
		writeAnthropicOK(w, "claude-sonnet-5-5")
	})
	putAnthropicBackend(x, "anthropic", b.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	// backend/model wins over model, backend/*, and default.
	x.admin("PUT", "/api/rules", `fallback "anthropic/claude-opus-5-5" { try claude-sonnet-5-5 }
fallback claude-opus-5-5 { try claude-haiku-5-5 }
fallback "anthropic/*" { try claude-haiku-5-5 }
fallback default { try claude-haiku-5-5 }`, 200)

	k := x.key(roomy)
	before, after := "{ \"model\" :  ", ", \"max_tokens\":1e2, \"messages\":[{\"role\":\"user\",\"content\":\"caf\\u00e9\"}]}\n"
	resp, body := x.do("POST", "/v1/messages", k, before+`"claude-opus-5-5"`+after)
	if resp.StatusCode != 200 {
		t.Fatalf("got %d %s, want 200", resp.StatusCode, body)
	}
	if resp.Header.Get("X-Inference-Model") != "claude-sonnet-5-5" {
		t.Fatalf("got model %q, want claude-sonnet-5-5", resp.Header.Get("X-Inference-Model"))
	}
	reqs := b.recorded()
	if len(reqs) != 2 {
		t.Fatalf("got %d requests, want 2", len(reqs))
	}
	if want := before + `"claude-sonnet-5-5"` + after; reqs[1].body != want {
		t.Fatalf("fallback body changed more than model:\ngot:  %q\nwant: %q", reqs[1].body, want)
	}

	// Removing backend/model lets model rule win over backend/* and default.
	b.reset()
	x.admin("PUT", "/api/rules", `fallback claude-opus-5-5 { try claude-sonnet-5-5 }
fallback "anthropic/*" { try claude-haiku-5-5 }
fallback default { try claude-haiku-5-5 }`, 200)
	resp, body = x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Model") != "claude-sonnet-5-5" {
		t.Fatalf("model rule: got %d model=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Model"), body)
	}

	// Removing model rule lets backend/* win over default.
	b.reset()
	x.admin("PUT", "/api/rules", `fallback "anthropic/*" { try claude-sonnet-5-5 }
fallback default { try claude-haiku-5-5 }`, 200)
	x.pass(time.Minute)
	resp, body = x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Model") != "claude-sonnet-5-5" {
		t.Fatalf("backend/* rule: got %d model=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Model"), body)
	}

	// Removing backend/* lets default win.
	b.reset()
	x.admin("PUT", "/api/rules", `fallback default { try claude-sonnet-5-5 }`, 200)
	x.pass(time.Minute)
	resp, body = x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Model") != "claude-sonnet-5-5" {
		t.Fatalf("default rule: got %d model=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Model"), body)
	}
}

func TestFallbackAllowModelFallbackFalse(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"},{"id":"claude-sonnet-5-5"}],"has_more":false}`
	anth := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.WriteHeader(503)
		io.WriteString(w, `{"error":{"message":"down"}}`)
	})
	or := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", anth.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/rules", `fallback claude-opus-5-5 { try claude-sonnet-5-5 }`, 200)

	k := x.key(`{"name":"no-model-swap","limits":[{"period":"month","usd":100}],"allow_model_fallback":false}`)
	// Only anthropic exists: must NOT fall back to claude-sonnet-5-5.
	resp, _ := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 503 {
		t.Fatalf("with only one backend and allow_model_fallback=false: got %d, want 503", resp.StatusCode)
	}

	// Adding openrouter with the same model allows same-model failover.
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, or.server.URL), 200)
	x.pass(time.Minute)
	resp, body := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" || resp.Header.Get("X-Inference-Model") != "claude-opus-5-5" {
		t.Fatalf("same-model failover with allow_model_fallback=false: got %d %s/%s %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), resp.Header.Get("X-Inference-Model"), body)
	}
}

func TestFallbackFreeToPaidGuard(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"}],"has_more":false}`
	local := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.WriteHeader(503)
		io.WriteString(w, `{"error":{"message":"local down"}}`)
	})
	paid := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	x.admin("PUT", "/api/backends/local", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{},"position":0}`, local.server.URL), 200)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, paid.server.URL), 200)

	kNoPaid := x.key(`{"name":"free-only","limits":[{"period":"month","usd":10,"tokens":100000}]}`)
	resp, _ := x.do("POST", "/v1/messages", kNoPaid, opus)
	if resp.StatusCode != 503 || len(paid.recorded()) != 0 {
		t.Fatalf("free->paid without allow_paid_fallback: status=%d paidCalls=%d, want 503 and 0", resp.StatusCode, len(paid.recorded()))
	}

	kPaidOK := x.key(`{"name":"paid-ok","limits":[{"period":"month","usd":10,"tokens":100000}],"allow_paid_fallback":true}`)
	resp, body := x.do("POST", "/v1/messages", kPaidOK, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" {
		t.Fatalf("free->paid with allow_paid_fallback=true: status=%d backend=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), body)
	}
	var paidCall *call
	for _, c := range x.calls() {
		if c.Backend == "openrouter" && c.Status == 200 {
			cc := c
			paidCall = &cc
			break
		}
	}
	if paidCall == nil || paidCall.Cost <= 0 {
		t.Fatalf("expected paid fallback call with cost > 0, got %+v", paidCall)
	}
}

func TestFallbackErrorClassificationAndBudgetRefusal(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"}],"has_more":false}`
	var primaryStatus int
	var primaryBody string
	p := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.WriteHeader(primaryStatus)
		io.WriteString(w, primaryBody)
	})
	s := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", p.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, s.server.URL), 200)

	k := x.key(roomy)
	// Non-retryable 400, 404, 413 are forwarded verbatim without trying fallback.
	for _, tc := range []struct {
		status int
		body   string
	}{
		{400, `{"error":{"message":"invalid parameter"}}`},
		{404, `{"error":{"message":"not found"}}`},
		{413, `{"error":{"message":"payload too large"}}`},
		// An error can quote the request, and a caller must not be able to put the backend in a cooldown with it.
		{400, `{"error":{"type":"invalid_request_error","message":"messages.0.role: unexpected value 'insufficient_quota'"}}`},
		{400, `{"error":{"code":400,"message":"messages.0.role: unexpected value 'your credit balance is too low'"}}`},
	} {
		s.reset()
		primaryStatus, primaryBody = tc.status, tc.body
		resp, body := x.do("POST", "/v1/messages", k, opus)
		if resp.StatusCode != tc.status || body != tc.body || len(s.recorded()) != 0 {
			t.Fatalf("status %d: got %d %q secondaryCalls=%d, want verbatim and 0 secondary", tc.status, resp.StatusCode, body, len(s.recorded()))
		}
	}

	// Out-of-credit 400 DOES trigger fallback.
	for _, primaryBody = range []string{
		`{"error":{"message":"Your credit balance is too low to access the Anthropic API."}}`,
		`{"error":{"code":"billing_hard_limit_reached","message":"Billing hard limit has been reached"}}`,
		`{"error":{"type":"insufficient_quota","code":null}}`,
	} {
		p.reset()
		primaryStatus = 400
		resp, body := x.do("POST", "/v1/messages", k, opus)
		if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" || len(p.recorded()) != 1 {
			t.Fatalf("%s: got %d backend=%q primaryCalls=%d body=%s", primaryBody, resp.StatusCode, resp.Header.Get("X-Inference-Backend"), len(p.recorded()), body)
		}
		x.pass(time.Minute) // the cooldown ends
	}

	// Primary 402 caller budget refusal does NOT trigger fallback.
	p.reset()
	s.reset()
	tiny := x.key(`{"name":"tiny","limits":[{"period":"total","usd":0.000001}]}`)
	resp, body := x.do("POST", "/v1/messages", tiny, opus)
	if resp.StatusCode != 402 || len(p.recorded()) != 0 || len(s.recorded()) != 0 {
		t.Fatalf("caller 402: got %d primary=%d secondary=%d body=%s", resp.StatusCode, len(p.recorded()), len(s.recorded()), body)
	}
}

func TestFallbackMidStreamDisconnectDoesNotRetry(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"}],"has_more":false}`
	p := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n")
		w.(http.Flusher).Flush()
		// Cut stream before message_delta/message_stop without usage.
	})
	s := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", p.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, s.server.URL), 200)

	k := x.key(roomy)
	resp, _ := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "anthropic" || len(s.recorded()) != 0 {
		t.Fatalf("mid-stream cut: status=%d backend=%q secondaryCalls=%d", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), len(s.recorded()))
	}
	var got *call
	for _, c := range x.calls() {
		if c.Backend == "anthropic" && c.Status == 200 {
			cc := c
			got = &cc
			break
		}
	}
	if got == nil || got.CostSource != costHeld {
		t.Fatalf("expected truncated stream settled with cost_source=held, got %+v", got)
	}
}

func TestFallbackRespectsKeyRestrictionsAndFormats(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"},{"id":"claude-sonnet-5-5"}],"has_more":false}`
	anth := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.WriteHeader(503)
		io.WriteString(w, `{"error":{"message":"down"}}`)
	})
	or := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", anth.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, or.server.URL), 200)
	x.admin("PUT", "/api/rules", `fallback claude-opus-5-5 { try claude-sonnet-5-5 }`, 200)

	// Key limited to backend anthropic and model claude-opus-5-5 cannot fail over to openrouter or sonnet.
	k := x.key(`{"name":"locked","limits":[{"period":"month","usd":100}],"backends":["anthropic"],"models":["claude-opus-*"]}`)
	resp, _ := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 503 || len(or.recorded()) != 0 {
		t.Fatalf("locked key: got %d orCalls=%d, want 503 and 0", resp.StatusCode, len(or.recorded()))
	}
}

func TestFallbackCooldownAndStickyAffinity(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"}],"has_more":false}`
	var anthDown bool
	var mu sync.Mutex
	anth := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		mu.Lock()
		down := anthDown
		mu.Unlock()
		if down {
			w.WriteHeader(503)
			io.WriteString(w, `{"error":{"message":"down"}}`)
			return
		}
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	or := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", anth.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, or.server.URL), 200)

	k := x.key(roomy)
	conv1Turn1 := `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"conv-one"}]}`
	conv1Turn2 := `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"conv-one"},{"role":"assistant","content":"hi"},{"role":"user","content":"follow-up"}]}`
	conv2 := `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"conv-two"}]}`

	// Turn 1 fails on anthropic -> falls back to openrouter and cools down anthropic for 30s.
	mu.Lock()
	anthDown = true
	mu.Unlock()
	resp, b := x.do("POST", "/v1/messages", k, conv1Turn1)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" {
		t.Fatalf("turn 1: got %d backend=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}

	// Within cooldown, even a new conversation goes straight to openrouter without hitting anthropic.
	mu.Lock()
	anthDown = false
	mu.Unlock()
	anth.reset()
	resp, b = x.do("POST", "/v1/messages", k, conv2)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" || len(anth.recorded()) != 0 {
		t.Fatalf("during cooldown conv2: status=%d backend=%q anthCalls=%d body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), len(anth.recorded()), b)
	}

	// After cooldown expires (31s), conv2 uses anthropic again, while conv1 stays sticky on openrouter.
	x.pass(31 * time.Second)
	anth.reset()
	resp, b = x.do("POST", "/v1/messages", k, conv1Turn2)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" || len(anth.recorded()) != 0 {
		t.Fatalf("sticky conv1 turn2: status=%d backend=%q anthCalls=%d body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), len(anth.recorded()), b)
	}
	resp, b = x.do("POST", "/v1/messages", k, conv2)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "anthropic" {
		t.Fatalf("recovered conv2: status=%d backend=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}

	// After 1h affinity TTL expires, conv1 returns to primary anthropic.
	x.pass(61 * time.Minute)
	resp, b = x.do("POST", "/v1/messages", k, conv1Turn2)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "anthropic" {
		t.Fatalf("expired affinity conv1: status=%d backend=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
}

func TestFallbackPostConnectDropKeepsHold(t *testing.T) {
	x := newCleanGateway(t)
	const models = `{"data":[{"id":"claude-opus-5-5"}],"has_more":false}`
	p := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		hj, ok := w.(http.Hijacker)
		if !ok {
			t.Error("response writer does not support hijack")
			return
		}
		conn, _, err := hj.Hijack()
		if err != nil {
			t.Errorf("hijack failed: %v", err)
			return
		}
		conn.Close()
	})
	s := newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, body []byte) {
		writeAnthropicOK(w, "claude-opus-5-5")
	})
	putAnthropicBackend(x, "anthropic", p.server.URL, "x-api-key", `{"input":5,"output":25}`, 0)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, s.server.URL), 200)

	k := x.key(roomy)
	resp, b := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" {
		t.Fatalf("post-connect drop fallback: got %d backend=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
	var dropped *call
	for _, c := range x.calls() {
		if c.Backend == "anthropic" && c.Status == 0 {
			cc := c
			dropped = &cc
			break
		}
	}
	if dropped == nil || dropped.CostSource != costHeld || dropped.Cost <= 0 {
		t.Fatalf("expected post-connect drop kept as cost_source=held with cost>0, got %+v", dropped)
	}
}

func TestFallbackGeminiChain(t *testing.T) {
	x := newCleanGateway(t)
	g1 := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED"}}`)
	})
	var g2Path string
	g2 := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		g2Path = r.RequestURI
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}`)
	})
	x.admin("PUT", "/api/backends/g1", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20},"position":0}`, g1.server.URL), 200)
	x.admin("PUT", "/api/backends/g2", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20},"position":1}`, g2.server.URL), 200)
	x.admin("PUT", "/api/rules", `fallback "g1/gemini-helium" { try "g2/gemini-argon" }`, 200)

	k := x.key(roomy)
	hdr := map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}
	resp, body := x.doRaw("POST", "/v1beta/models/g1/gemini-helium:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`)
	// Gemini paths do not contain slashes in model names; test via model name directly.
	if resp.StatusCode != 404 {
		t.Fatalf("slashed gemini model path should be 404, got %d %s", resp.StatusCode, body)
	}
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "g2" || resp.Header.Get("X-Inference-Model") != "gemini-helium" {
		t.Fatalf("gemini same-model fallback: status=%d backend=%q model=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), resp.Header.Get("X-Inference-Model"), body)
	}
	if g2Path != "/v1beta/models/gemini-helium:generateContent" {
		t.Fatalf("g2 path = %q, want /v1beta/models/gemini-helium:generateContent", g2Path)
	}

	// Test different-model fallback when g2 only serves gemini-argon.
	x.admin("DELETE", "/api/backends/g2", "", 200)
	g2Argon := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		g2Path = r.RequestURI
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-argon"}`)
	})
	g2Argon.pages = []string{`{"models":[{"name":"models/gemini-argon","outputTokenLimit":8192,"supportedGenerationMethods":["generateContent"]}]}`}
	x.admin("PUT", "/api/backends/g2", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-argon"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20},"position":1}`, g2Argon.server.URL), 200)
	x.admin("PUT", "/api/rules", `fallback "g1/gemini-helium" { try "g2/gemini-argon" }`, 200)
	x.pass(time.Minute)

	resp, body = x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "g2" || resp.Header.Get("X-Inference-Model") != "gemini-argon" {
		t.Fatalf("gemini different-model fallback: status=%d backend=%q model=%q body=%s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), resp.Header.Get("X-Inference-Model"), body)
	}
	if g2Path != "/v1beta/models/gemini-argon:generateContent" {
		t.Fatalf("g2 argon path = %q, want /v1beta/models/gemini-argon:generateContent", g2Path)
	}
}

const (
	opusOnly   = `{"data":[{"id":"claude-opus-5-5"}],"has_more":false}`
	opusPriced = `{"data":[{"id":"claude-opus-5-5","pricing":{"prompt":"0.000005","completion":"0.000025"}}],"has_more":false}`
	paidPrice  = `{"input":5,"output":25}`
)

func putOpenRouterBackend(x *setup, url, estimate string, position int) {
	x.t.Helper()
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":%s,"position":%d}`, url, estimate, position), 200)
}

func answersOpus(w http.ResponseWriter, r *http.Request, body []byte) {
	writeAnthropicOK(w, "claude-opus-5-5")
}

// newFailingBackend answers with status and body while down is set.
func newFailingBackend(t *testing.T, models string, down *atomic.Bool, status int, body string) *fakeBackend {
	t.Helper()
	return newFallbackBackend(t, models, func(w http.ResponseWriter, r *http.Request, b []byte) {
		if down.Load() {
			w.Header().Set("Retry-After", "5")
			w.WriteHeader(status)
			io.WriteString(w, body)
			return
		}
		answersOpus(w, r, b)
	})
}

func TestFallbackUnreadableFreeBackendDoesNotBecomePaid(t *testing.T) {
	x := newCleanGateway(t)
	local := newFallbackBackend(t, opusOnly, answersOpus)
	paid := newFallbackBackend(t, opusOnly, answersOpus)
	x.admin("PUT", "/api/backends/local", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{},"position":0}`, local.server.URL), 200)
	putOpenRouterBackend(x, paid.server.URL, paidPrice, 1)
	free := x.key(`{"name":"free-only","limits":[{"period":"month","usd":10,"tokens":100000}]}`)
	paidOK := x.key(`{"name":"paid-ok","limits":[{"period":"month","usd":10,"tokens":100000}],"allow_paid_fallback":true}`)
	local.server.Close()
	x.s.mu.Lock()
	x.s.lists = map[string]modelList{} // as after a restart
	x.s.mu.Unlock()

	for _, model := range []string{"claude-opus-5-5", "local/claude-opus-5-5"} {
		body := strings.Replace(opus, "claude-opus-5-5", model, 1)
		if resp, b := x.do("POST", "/v1/messages", free, body); resp.StatusCode != 502 || len(paid.recorded()) != 0 {
			t.Errorf("%s without allow_paid_fallback: got %d with %d paid calls, want 502 and none: %s", model, resp.StatusCode, len(paid.recorded()), b)
		}
		if resp, b := x.do("POST", "/v1/messages", paidOK, body); resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" {
			t.Errorf("%s with allow_paid_fallback: got %d from %q: %s", model, resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
		}
		paid.reset()
	}
}

func TestFallbackCountsUseReportedWithAnError(t *testing.T) {
	x := newCleanGateway(t)
	var down atomic.Bool
	down.Store(true)
	p := newFailingBackend(t, opusOnly, &down, 503, `{"error":{"message":"died"},"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":50}}`)
	s := newFallbackBackend(t, opusOnly, answersOpus)
	putAnthropicBackend(x, "anthropic", p.server.URL, "x-api-key", paidPrice, 0)
	putOpenRouterBackend(x, s.server.URL, paidPrice, 1)
	if resp, b := x.do("POST", "/v1/messages", x.key(roomy), opus); resp.StatusCode != 200 {
		t.Fatalf("got %d %s, want the fallback's 200", resp.StatusCode, b)
	}
	want, _ := parseUSD("0.00625") // 1000 tokens at $5 and 50 at $25 a million
	for _, c := range x.calls() {
		if c.Backend == "anthropic" && c.Status == 503 {
			if c.Cost != want || c.Input != 1000 || c.Output != 50 {
				t.Fatalf("recorded %+v, want cost %s", c, want)
			}
			return
		}
	}
	t.Fatal("the failed attempt has no record")
}

func TestFallbackCooldownDoesNotRefuseWhatThePrimaryAccepts(t *testing.T) {
	x := newCleanGateway(t)
	var down atomic.Bool
	or := newFailingBackend(t, opusPriced, &down, 503, `{}`)
	an := newFallbackBackend(t, opusOnly, answersOpus)
	putOpenRouterBackend(x, or.server.URL, paidPrice, 0)
	putAnthropicBackend(x, "anthropic", an.server.URL, "x-api-key", paidPrice, 1)
	k := x.key(roomy)
	down.Store(true)
	x.do("POST", "/v1/messages", k, opus)
	down.Store(false)
	// The gateway cannot bound this tool's cost on a backend that lists no prices.
	tool := `{"model":"claude-opus-5-5","max_tokens":100,"tools":[{"type":"code_execution_20250825","name":"code_execution"}],"messages":[{"role":"user","content":"hi"}]}`
	resp, b := x.do("POST", "/v1/messages", k, tool)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" {
		t.Fatalf("got %d from %q: %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
}

func TestFallbackConversationStaysWhenItsCacheMarkerMoves(t *testing.T) {
	x := newCleanGateway(t)
	var down atomic.Bool
	an := newFailingBackend(t, opusOnly, &down, 503, `{}`)
	or := newFallbackBackend(t, opusOnly, answersOpus)
	putAnthropicBackend(x, "anthropic", an.server.URL, "x-api-key", paidPrice, 0)
	putOpenRouterBackend(x, or.server.URL, paidPrice, 1)
	k := x.key(roomy)
	down.Store(true)
	x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":[{"type":"text","text":"one","cache_control":{"type":"ephemeral"}}]}]}`)
	down.Store(false)
	x.pass(31 * time.Second)
	resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":[{"type":"text","text":"one"}]},{"role":"assistant","content":"hi"},{"role":"user","content":[{"type":"text","text":"two","cache_control":{"type":"ephemeral"}}]}]}`)
	if got := resp.Header.Get("X-Inference-Backend"); got != "openrouter" {
		t.Fatalf("the second turn went to %q (%d %s), want openrouter", got, resp.StatusCode, b)
	}
}

func TestFallbackKeepsEmbeddingsOnTheirModel(t *testing.T) {
	x := newCleanGateway(t)
	fc := newFakeChecks()
	b := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/v1/models":
			io.WriteString(w, `{"data":[{"id":"gpt-6.1-terra"},{"id":"claude-sonnet-5-5"},{"id":"text-embedding-3-small"}]}`)
		case r.URL.Path == "/v1/embeddings/models":
			w.WriteHeader(404)
		case r.URL.Path == "/v1/embeddings" && r.Header.Get("User-Agent") == checkProgram:
			io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":"text-embedding-3-small","usage":{"prompt_tokens":5,"total_tokens":5}}`)
		case r.URL.Path == "/v1/embeddings":
			if body, _ := io.ReadAll(r.Body); !strings.Contains(string(body), "text-embedding-3-small") {
				t.Errorf("another model was asked for an embedding: %s", body)
			}
			w.WriteHeader(429)
		default:
			fc.ServeHTTP(w, r)
		}
	}))
	defer b.Close()
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["chat","embeddings"],"check_models":{"chat":"gpt-6.1-terra","embeddings":"text-embedding-3-small"},"estimate":{"input":1,"output":5}}`, b.URL), 200)
	x.admin("PUT", "/api/rules", `fallback default { try claude-sonnet-5-5 }`, 200)
	if resp, body := x.do("POST", "/v1/embeddings", x.key(roomy), `{"model":"text-embedding-3-small","input":["hi"]}`); resp.StatusCode != 429 {
		t.Fatalf("got %d %s, want the backend's 429", resp.StatusCode, body)
	}
}

func TestFallbackTooDearForTheKey(t *testing.T) {
	x := newCleanGateway(t)
	var down atomic.Bool
	const overloaded = `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`
	an := newFailingBackend(t, opusOnly, &down, 529, overloaded)
	or := newFallbackBackend(t, opusOnly, answersOpus)
	putAnthropicBackend(x, "anthropic", an.server.URL, "x-api-key", paidPrice, 0)
	putOpenRouterBackend(x, or.server.URL, `{"input":500,"output":2500}`, 1)
	k := x.key(`{"name":"small","limits":[{"period":"month","usd":0.05}]}`)

	// The caller learns of the outage, which it can retry, and not of a limit it has not reached.
	down.Store(true)
	resp, b := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 529 || b != overloaded || resp.Header.Get("Retry-After") != "5" || resp.Header.Get("X-Inference-Backend") != "anthropic" {
		t.Fatalf("got %d %q %v, want the first backend's own error", resp.StatusCode, b, resp.Header)
	}

	// While the first backend cools down, the dearer one is ahead of it and is skipped.
	down.Store(false)
	resp, b = x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "anthropic" {
		t.Fatalf("during the cooldown: got %d from %q: %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
}

func TestFallbackRevokedKeyBetweenAttemptsNotMasked(t *testing.T) {
	x := newCleanGateway(t)
	var keyID int64
	an := newFallbackBackend(t, opusOnly, func(w http.ResponseWriter, r *http.Request, body []byte) {
		x.admin("DELETE", fmt.Sprintf("/api/keys/%d", keyID), "", 200)
		w.WriteHeader(529)
		io.WriteString(w, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`)
	})
	or := newFallbackBackend(t, opusOnly, answersOpus)
	putAnthropicBackend(x, "anthropic", an.server.URL, "x-api-key", paidPrice, 0)
	putOpenRouterBackend(x, or.server.URL, paidPrice, 1)

	k := x.key(roomy)
	keyID = tokKeyID(t, x, k)
	resp, b := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 401 || !strings.Contains(b, "revoked") || len(or.recorded()) != 0 {
		t.Fatalf("revoked between attempts: got %d %q orCalls=%d, want 401 revoked and 0 fallback calls", resp.StatusCode, b, len(or.recorded()))
	}
}

func TestFallbackGeminiCooldownAndTooDear(t *testing.T) {
	x := newCleanGateway(t)
	var g1Down atomic.Bool
	const limited = `{"error":{"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED"}}`
	g1 := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if g1Down.Load() {
			w.Header().Set("Retry-After", "5")
			w.WriteHeader(429)
			io.WriteString(w, limited)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}`)
	})
	g2 := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}`)
	})
	x.admin("PUT", "/api/backends/g1", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20},"position":0}`, g1.server.URL), 200)
	x.admin("PUT", "/api/backends/g2", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":500,"cache_read":500,"cache_write":500,"output":2500},"position":1}`, g2.server.URL), 200)

	kSmall := x.key(`{"name":"gem-small","limits":[{"period":"month","usd":0.05}]}`)
	hdr := map[string]string{"x-goog-api-key": kSmall, "Content-Type": "application/json"}
	reqBody := `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`

	// When fallback is over budget, caller gets g1's own 429 error via passOn.
	g1Down.Store(true)
	resp, b := x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdr, reqBody)
	if resp.StatusCode != 429 || b != limited || resp.Header.Get("Retry-After") != "5" || resp.Header.Get("X-Inference-Backend") != "g1" {
		t.Fatalf("gemini passOn: got %d %q %v, want g1's 429", resp.StatusCode, b, resp.Header)
	}

	// During g1's cooldown, too-dear g2 is ordered first and skipped so g1 serves the call.
	g1Down.Store(false)
	resp, b = x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdr, reqBody)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "g1" {
		t.Fatalf("gemini cooldown skip too-dear: got %d from %q: %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
}

func TestAGeminiBackendWithoutAnOutputLimitIsSkippedInACooldown(t *testing.T) {
	x := newCleanGateway(t)
	const limited = `{"error":{"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED"}}`
	var g1Down atomic.Bool
	g1b := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if g1Down.Load() {
			w.WriteHeader(429)
			io.WriteString(w, limited)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}`)
	})
	g1b.pages = []string{`{"models":[{"name":"models/gemini-helium","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent"]},{"name":"models/gemini-check","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent"]}]}`}
	g2b := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}`)
	})
	g2b.pages = []string{`{"models":[{"name":"models/gemini-helium","supportedGenerationMethods":["generateContent"]},{"name":"models/gemini-check","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent"]}]}`}
	x.admin("PUT", "/api/backends/g1", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-check"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20},"position":0}`, g1b.server.URL), 200)
	x.admin("PUT", "/api/backends/g2", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-check"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20},"position":1}`, g2b.server.URL), 200)

	kRoomy := x.key(roomy)
	hdrRoomy := map[string]string{"x-goog-api-key": kRoomy, "Content-Type": "application/json"}
	// Cool down g1 via a bounded request that g2 can serve.
	g1Down.Store(true)
	reqBody := `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`
	resp, b := x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdrRoomy, reqBody)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "g2" {
		t.Fatalf("gemini cooldown seed: got %d from %q: %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
	// Restore g1 and omit maxOutputTokens so g2 is unsuitable; g1 (primary) must still serve.
	g1Down.Store(false)
	resp, b = x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdrRoomy, `{"contents":[{"parts":[{"text":"hi"}]}]}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "g1" {
		t.Fatalf("gemini cooldown skip unsuitable: got %d from %q: %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
}

func TestAStreamedCallLeavesABackendThatSendsNoHeaders(t *testing.T) {
	x := newCleanGateway(t)
	// The time is what is under test. The second backend has all of it to send its headers.
	x.s.headerWait = 2 * time.Second
	stalled := newFallbackBackend(t, opusOnly, func(w http.ResponseWriter, r *http.Request, body []byte) {
		<-r.Context().Done()
	})
	next := newFallbackBackend(t, opusOnly, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5-5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n")
		w.(http.Flusher).Flush()
		// The rest of the answer arrives after the bound has passed, which must not cut it off.
		<-time.After(x.s.headerWait)
		io.WriteString(w, "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":20}}\n\ndata: {\"type\":\"message_stop\"}\n\n")
	})
	putAnthropicBackend(x, "anthropic", stalled.server.URL, "x-api-key", paidPrice, 0)
	putOpenRouterBackend(x, next.server.URL, paidPrice, 1)

	k := x.key(roomy)
	streamed := strings.Replace(opus, `{`, `{"stream":true,`, 1)
	resp, b := x.do("POST", "/v1/messages", k, streamed)
	if resp.StatusCode != 200 || resp.Header.Get("X-Inference-Backend") != "openrouter" || !strings.Contains(b, "message_stop") {
		t.Fatalf("got %d from %q: %s", resp.StatusCode, resp.Header.Get("X-Inference-Backend"), b)
	}
	var calls []call // of the key, newest first
	for _, c := range x.calls() {
		if c.KeyID != nil {
			calls = append(calls, c)
		}
	}
	if len(calls) != 2 || calls[1].Backend != "anthropic" || calls[1].CostSource != costHeld || calls[1].Tokens < 100 || calls[1].Cost <= 0 {
		t.Fatalf("the abandoned call must count the most it could use: %+v", calls)
	}
	if calls[0].Output != 20 {
		t.Errorf("the answer of the second backend was cut off: %+v", calls[0])
	}
	// The stalled backend cools down.
	x.do("POST", "/v1/messages", k, streamed)
	if n := len(stalled.recorded()); n != 1 {
		t.Errorf("the stalled backend got %d calls, want 1", n)
	}
}

// A bound of a nanosecond has always passed before the headers arrive, so each call shows whether the
// bound applies to it.
func TestOnlyAStreamedCallHasABoundOnItsHeaders(t *testing.T) {
	x := start(t, answer)
	g := newFakeGoogle(t, nil)
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":4,"output":20}}`, g.server.URL), 200)
	x.s.headerWait = time.Nanosecond
	k := x.key(roomy)

	for _, tc := range []struct {
		path, body string
		want       int
	}{
		{"/v1/messages", opus, 200},
		{"/v1/messages", strings.Replace(opus, `{`, `{"stream":true,`, 1), 502},
		{"/v1/chat/completions", `{"model":"gpt-6.1-terra","stream":true,"messages":[]}`, 502},
		{"/v1/responses", `{"model":"gpt-6.1-terra","stream":true,"input":"hi"}`, 502},
		{"/v1beta/models/gemini-helium:generateContent", `{"contents":[]}`, 200},
		{"/v1beta/models/gemini-helium:streamGenerateContent", `{"contents":[]}`, 502},
	} {
		if resp, b := x.do("POST", tc.path, k, tc.body); resp.StatusCode != tc.want {
			t.Errorf("%s %s: got %d, want %d: %s", tc.path, tc.body, resp.StatusCode, tc.want, b)
		}
	}
}

func TestAConversationIsKnownByItsFirstMessageWithoutTheCacheMarkers(t *testing.T) {
	key := func(messages string) [32]byte {
		t.Helper()
		q, err := readRequest(formatAnthropic, []byte(`{"model":"m","max_tokens":1,"messages":`+messages+`}`))
		if err != nil {
			t.Fatal(err)
		}
		k, _, _ := conversationKey(1, formatAnthropic, q.model, q.fields)
		return k
	}
	first := key(`[{"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]}]`)
	for _, same := range []string{
		`[{"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]},{"role":"assistant","content":"hi"}]`,
		`[{"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":"two","cache_control":{"type":"ephemeral","ttl":"1h"}}]}]`,
		`[{"role":"user","content":[{"cache_control":null,"type":"text","text":"one"},{"type":"text","text":"two"}],"cache_control":[1,{"a":2}]}]`,
		`[ { "role" : "user", "content":[{"type":"text","text":"one"},{"type":"text", "text":"two"}] } ]`,
	} {
		if key(same) != first {
			t.Errorf("another conversation: %s", same)
		}
	}
	for _, other := range []string{
		`[{"role":"user","content":[{"type":"text","text":"one"},{"type":"text","text":"cache_control"}]}]`,
		`[{"role":"user","content":[{"type":"text","text":"one"}]}]`,
		`[{"role":"user","content":[{"type":"text","text":"one"},"type","text","text","two"]}]`,
		`[{"role":"user","content":[[{"type":"text","text":"one"},{"type":"text","text":"two"}]]}]`,
	} {
		if key(other) == first {
			t.Errorf("the same conversation: %s", other)
		}
	}
	if key(`[{"role":"user","content":["cache_control","a"]}]`) == key(`[{"role":"user","content":["cache_control","b"]}]`) {
		t.Error("a text that is cache_control hides the text after it")
	}
}

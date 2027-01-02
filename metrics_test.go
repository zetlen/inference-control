package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func (x *setup) scrapeMetrics() string {
	x.t.Helper()
	x.s.running.Wait()
	resp, body := x.do("GET", "/metrics", testAdmin, "")
	if resp.StatusCode != http.StatusOK {
		x.t.Fatalf("GET /metrics: got %d, want 200: %s", resp.StatusCode, body)
	}
	if got := resp.Header.Get("Content-Type"); got != prometheusContentType {
		x.t.Fatalf("GET /metrics Content-Type = %q, want %q", got, prometheusContentType)
	}
	return body
}

func assertMetricLine(t *testing.T, body, want string) {
	t.Helper()
	for line := range strings.SplitSeq(body, "\n") {
		if line == want {
			return
		}
	}
	t.Errorf("missing metric line %q\nfull output:\n%s", want, body)
}

func TestMetricsRequiresAdminToken(t *testing.T) {
	var upstreamCalls atomic.Int32
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls.Add(1)
		answer(w, r)
	})

	req, _ := http.NewRequest("GET", x.url+"/metrics", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("missing token: got %d, want 401", resp.StatusCode)
	}

	resp, _ = x.do("GET", "/metrics", "wrong-token", "")
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong token: got %d, want 401", resp.StatusCode)
	}

	req, _ = http.NewRequest("GET", x.url+"/metrics", nil)
	req.Header.Set("Authorization", testAdmin)
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("missing Bearer prefix: got %d, want 401", resp.StatusCode)
	}

	body := x.scrapeMetrics()
	if upstreamCalls.Load() != 0 {
		t.Fatalf("GET /metrics called upstream %d times, want 0", upstreamCalls.Load())
	}
	for _, header := range []string{
		"# TYPE inference_control_calls_total counter",
		"# TYPE inference_control_tokens_total counter",
		"# TYPE inference_control_cost_usd_total counter",
		"# TYPE inference_control_refusals_total counter",
		"# TYPE inference_control_backend_check_ok gauge",
		"# TYPE inference_control_backend_check_timestamp_seconds gauge",
	} {
		assertMetricLine(t, body, header)
	}
}

func TestMetricsHandlesEmptyTables(t *testing.T) {
	x := start(t, answer)
	if _, err := x.s.store.db.Exec(context.Background(), "DELETE FROM calls; DELETE FROM call_totals; DELETE FROM keys; DELETE FROM backends;"); err != nil {
		t.Fatal(err)
	}
	body := x.scrapeMetrics()
	for _, line := range strings.Split(strings.TrimSpace(body), "\n") {
		if !strings.HasPrefix(line, "# HELP ") && !strings.HasPrefix(line, "# TYPE ") {
			t.Fatalf("unexpected sample line on empty tables: %q", line)
		}
	}
}

func TestMetricsRecordsCallsTokensAndCosts(t *testing.T) {
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/chat/completions" {
			io.WriteString(w, `{"model":"gpt-6.1-terra","usage":{"prompt_tokens":100,"completion_tokens":50,"cost":0.0025}}`)
			return
		}
		io.WriteString(w, `{"model":"claude-opus-5.5","usage":{"input_tokens":10,"cache_read_input_tokens":1000,"cache_creation_input_tokens":150,"cache_creation":{"ephemeral_5m_input_tokens":100,"ephemeral_1h_input_tokens":50},"output_tokens":20}}`)
	})

	k := x.key(`{"name":"worker","limits":[{"period":"month","usd":100}]}`)

	// Anthropic call with listed (estimated) pricing; cache_write holds total cache creation tokens (150)
	// and cache_write_1h holds the 1h share (50, priced at 2x input = $8/M when unset).
	// Cost: 10*$4/M + 1000*$0.20/M + 100*$5/M + 50*$8/M + 20*$20/M = 1,540,000 nano ($0.001540000).
	resp, body := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("anthropic call failed: %d %s", resp.StatusCode, body)
	}

	// Chat call with backend-reported cost (estimated="false").
	resp, body = x.do("POST", "/v1/chat/completions", k, `{"model":"gpt-6.1-terra","max_tokens":50,"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat call failed: %d %s", resp.StatusCode, body)
	}

	out := x.scrapeMetrics()
	// Backend check calls from setup have key_id IS NULL -> key="".
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="anthropic",key="",status="200"} 2`)
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="anthropic",key="worker",status="200"} 1`)
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="chat",key="worker",status="200"} 1`)

	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="anthropic",key="worker",kind="cache_read"} 1000`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="anthropic",key="worker",kind="cache_write"} 150`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="anthropic",key="worker",kind="cache_write_1h"} 50`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="anthropic",key="worker",kind="input"} 10`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="anthropic",key="worker",kind="output"} 20`)

	assertMetricLine(t, out, `inference_control_cost_usd_total{backend="fake",format="anthropic",key="worker",estimated="true"} 0.001540000`)
	assertMetricLine(t, out, `inference_control_cost_usd_total{backend="fake",format="chat",key="worker",estimated="false"} 0.002500000`)

	// Output is deterministic across repeated scrapes.
	if second := x.scrapeMetrics(); second != out {
		t.Fatalf("metrics output changed between identical scrapes")
	}
}

func TestMetricsRecordsUpstreamErrorStatuses(t *testing.T) {
	statuses := []int{http.StatusUnauthorized, http.StatusPaymentRequired, http.StatusForbidden}
	var idx atomic.Int32
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		code := statuses[idx.Add(1)-1]
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		io.WriteString(w, `{"error":{"message":"upstream refused"}}`)
	})

	k := x.key(roomy)
	for _, want := range statuses {
		resp, _ := x.do("POST", "/v1/messages", k, opus)
		if resp.StatusCode != want {
			t.Fatalf("got status %d, want %d", resp.StatusCode, want)
		}
	}

	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="anthropic",key="roomy",status="401"} 1`)
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="anthropic",key="roomy",status="402"} 1`)
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="anthropic",key="roomy",status="403"} 1`)
}

func TestMetricsRecordsBudgetAndOtherRefusals(t *testing.T) {
	x := start(t, answer)

	// Spending limit refusal.
	lowUSD := x.key(`{"name":"usd-capped","limits":[{"period":"total","usd":0.0001}]}`)
	resp, _ := x.do("POST", "/v1/messages", lowUSD, opus)
	if resp.StatusCode != http.StatusPaymentRequired {
		t.Fatalf("usd-capped: got %d, want 402", resp.StatusCode)
	}

	// Token limit refusal.
	lowTok := x.key(`{"name":"tok-capped","limits":[{"period":"total","tokens":10}]}`)
	resp, _ = x.do("POST", "/v1/messages", lowTok, opus)
	if resp.StatusCode != http.StatusPaymentRequired {
		t.Fatalf("tok-capped: got %d, want 402", resp.StatusCode)
	}

	// Unauthenticated refusal has empty key label.
	resp, _ = x.do("POST", "/v1/messages", "ic-unknown", opus)
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unknown key: got %d, want 401", resp.StatusCode)
	}

	// Permission refusal for disallowed model.
	narrow := x.key(`{"name":"gpt-only","limits":[{"period":"month","usd":10}],"models":["gpt-*"]}`)
	resp, _ = x.do("POST", "/v1/messages", narrow, opus)
	if resp.StatusCode != http.StatusForbidden {
		t.Fatalf("disallowed model: got %d, want 403", resp.StatusCode)
	}

	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_refusals_total{key="",reason="auth"} 1`)
	assertMetricLine(t, out, `inference_control_refusals_total{key="gpt-only",reason="permission"} 1`)
	assertMetricLine(t, out, `inference_control_refusals_total{key="tok-capped",reason="budget"} 1`)
	assertMetricLine(t, out, `inference_control_refusals_total{key="usd-capped",reason="budget"} 1`)
}

func TestMetricsBackendCheckGauges(t *testing.T) {
	x := start(t, answer)

	initialTS := strconv.FormatInt(x.now().Unix(), 10)
	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_backend_check_ok{backend="fake"} 1`)
	assertMetricLine(t, out, `inference_control_backend_check_timestamp_seconds{backend="fake"} `+initialTS)

	// Advance past the 24-hour check interval and inject a check failure.
	x.checks.setFault(formatAnthropic, "http_500")
	x.pass(24 * time.Hour)
	x.s.checkDue(context.Background())

	failedTS := strconv.FormatInt(x.now().Unix(), 10)
	out = x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_backend_check_ok{backend="fake"} 0`)
	assertMetricLine(t, out, `inference_control_backend_check_timestamp_seconds{backend="fake"} `+failedTS)
}

func TestMetricsEscapesLabelValues(t *testing.T) {
	x := start(t, answer)

	rawName := "team\"one\\two\nthree"
	escapedName := `team\"one\\two\nthree`

	payload, err := json.Marshal(map[string]any{
		"name":   rawName,
		"limits": []map[string]any{{"period": "total", "tokens": 200}},
	})
	if err != nil {
		t.Fatal(err)
	}
	k := x.key(string(payload))

	// First call succeeds and records calls/tokens/cost under the special key name.
	resp, body := x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("first call: got %d %s", resp.StatusCode, body)
	}
	// Second call hits the token limit and records a refusal under the same key name.
	resp, _ = x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != http.StatusPaymentRequired {
		t.Fatalf("second call: got %d, want 402", resp.StatusCode)
	}

	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="anthropic",key="`+escapedName+`",status="200"} 1`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="anthropic",key="`+escapedName+`",kind="cache_read"} 1000`)
	assertMetricLine(t, out, `inference_control_cost_usd_total{backend="fake",format="anthropic",key="`+escapedName+`",estimated="true"} 0.001140000`)
	assertMetricLine(t, out, `inference_control_refusals_total{key="`+escapedName+`",reason="budget"} 1`)
}

func TestMetricsExcludesInFlightCalls(t *testing.T) {
	entered := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }

	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		close(entered)
		<-release
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"gpt-6.1-terra","usage":{"prompt_tokens":100,"completion_tokens":50,"cost":0.0025}}`)
	})

	k := x.key(`{"name":"inflight","limits":[{"period":"month","usd":100}]}`)

	var status int
	var respBody string
	var callErr error
	done := make(chan struct{})
	go func() {
		defer close(done)
		req, err := http.NewRequest("POST", x.url+"/v1/chat/completions", strings.NewReader(`{"model":"gpt-6.1-terra","max_tokens":50,"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			callErr = err
			return
		}
		req.Header.Set("Authorization", "Bearer "+k)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			callErr = err
			return
		}
		defer resp.Body.Close()
		b, err := io.ReadAll(resp.Body)
		if err != nil {
			callErr = err
			return
		}
		status, respBody = resp.StatusCode, string(b)
	}()
	defer func() {
		unblock()
		<-done
	}()

	<-entered

	// Scrape directly while the call is held so running.Wait() does not block on the in-flight request.
	resp, mid := x.do("GET", "/metrics", testAdmin, "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("mid-flight GET /metrics: got %d, want 200: %s", resp.StatusCode, mid)
	}
	if strings.Contains(mid, `key="inflight"`) {
		t.Fatalf("in-flight call leaked into /metrics before settling:\n%s", mid)
	}

	unblock()
	<-done
	if callErr != nil {
		t.Fatalf("chat call error: %v", callErr)
	}
	if status != http.StatusOK {
		t.Fatalf("chat call failed: %d %s", status, respBody)
	}
	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_calls_total{backend="fake",format="chat",key="inflight",status="200"} 1`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="chat",key="inflight",kind="input"} 100`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="fake",format="chat",key="inflight",kind="output"} 50`)
	assertMetricLine(t, out, `inference_control_cost_usd_total{backend="fake",format="chat",key="inflight",estimated="false"} 0.002500000`)
	if strings.Contains(out, `key="inflight",status="0"`) || strings.Contains(out, `key="inflight",estimated="true"`) {
		t.Fatalf("unexpected transient held series after call settled:\n%s", out)
	}
}

func TestMetricsCountCallsSettledBeforeTheUpgrade(t *testing.T) {
	x := start(t, answer)
	k := x.key(roomy)
	if resp, body := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != http.StatusOK {
		t.Fatalf("call: %d %s", resp.StatusCode, body)
	}
	ctx := context.Background()
	if _, err := x.s.store.startCall(ctx, call{Format: formatAnthropic, Backend: "fake"}, x.now()); err != nil {
		t.Fatal(err)
	}
	before := x.scrapeMetrics()
	// The database of a program at version 2.
	if _, err := x.s.store.db.Exec(ctx, "DROP TABLE call_totals; ALTER TABLE keys DROP COLUMN reset_at; DELETE FROM schema_versions WHERE version >= 3"); err != nil {
		t.Fatal(err)
	}
	if err := migrate(ctx, x.s.store.db); err != nil {
		t.Fatal(err)
	}
	if after := x.scrapeMetrics(); after != before {
		t.Errorf("metrics before the upgrade:\n%s\nafter it:\n%s", before, after)
	}
}

// settledAtOnce starts calls and makes settlements of them, going round the calls, all at the same time.
func settledAtOnce(x *setup, calls, settlements int) {
	x.t.Helper()
	ctx, end := context.Background(), x.now()
	ids := make([]int64, calls)
	for i := range ids {
		var err error
		if ids[i], err = x.s.store.startCall(ctx, call{Format: formatChat, Backend: "totals"}, end); err != nil {
			x.t.Fatal(err)
		}
	}
	var wg sync.WaitGroup
	for i := range settlements {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c := call{ID: ids[i%calls], EndedAt: &end, Status: 200, Input: 7, Cost: 5, CostSource: costReported}
			if err := x.s.store.settle(ctx, c); err != nil {
				x.t.Error(err)
			}
		}()
	}
	wg.Wait()
}

func TestMetricsAddUpCallsSettledAtOnce(t *testing.T) {
	x := start(t, answer)
	settledAtOnce(x, 20, 20)
	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_calls_total{backend="totals",format="chat",key="",status="200"} 20`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="totals",format="chat",key="",kind="input"} 140`)
	assertMetricLine(t, out, `inference_control_cost_usd_total{backend="totals",format="chat",key="",estimated="false"} 0.000000100`)
	// One total, though a check has no key, or the totals would grow with the calls.
	var rows int
	if err := x.s.store.db.QueryRow(context.Background(), "SELECT count(*) FROM call_totals WHERE backend = 'totals'").Scan(&rows); err != nil {
		t.Fatal(err)
	}
	if rows != 1 {
		t.Errorf("%d rows of totals for one set of labels, want 1", rows)
	}
}

func TestMetricsCountACallSettledTwiceOnce(t *testing.T) {
	x := start(t, answer)
	settledAtOnce(x, 1, 2)
	out := x.scrapeMetrics()
	assertMetricLine(t, out, `inference_control_calls_total{backend="totals",format="chat",key="",status="200"} 1`)
	assertMetricLine(t, out, `inference_control_tokens_total{backend="totals",format="chat",key="",kind="input"} 7`)
}

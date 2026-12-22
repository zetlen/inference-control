package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

type fakeEmbeddingsBackend struct {
	mu                sync.Mutex
	server            *httptest.Server
	checks            *fakeChecks
	modelsJSON        string
	modelsStatus      int
	embModelsJSON     string
	embModelsStatus   int
	checkFault        string
	onEmbed           func(w http.ResponseWriter, r *http.Request, body []byte)
	checkCalls        int
	lastModelsAuth    string
	lastEmbModelsAuth string
}

func newFakeEmbeddingsBackend(t *testing.T, onEmbed func(w http.ResponseWriter, r *http.Request, body []byte)) *fakeEmbeddingsBackend {
	t.Helper()
	fb := &fakeEmbeddingsBackend{
		checks:          newFakeChecks(),
		modelsStatus:    200,
		modelsJSON:      `{"data":[{"id":"anthropic/claude-opus-5.5","pricing":{"prompt":"0.000004","completion":"0.00002"}},{"id":"openai/gpt-6.1-terra","pricing":{"prompt":"0.000001","completion":"0.000005"}}]}`,
		embModelsStatus: 200,
		embModelsJSON: `{"data":[` +
			`{"id":"openai/text-embedding-3-small","pricing":{"prompt":"0.00000002","completion":"0"}},` +
			`{"id":"openai/text-embedding-3-large","pricing":{"prompt":"0.00000013"}},` +
			`{"id":"maker/unpriced-embed"}` +
			`]}`,
		onEmbed: onEmbed,
	}
	fb.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fb.mu.Lock()
			fb.lastModelsAuth = r.Header.Get("Authorization")
			status, body := fb.modelsStatus, fb.modelsJSON
			fb.mu.Unlock()
			w.WriteHeader(status)
			io.WriteString(w, body)
		case "/v1/embeddings/models":
			fb.mu.Lock()
			fb.lastEmbModelsAuth = r.Header.Get("Authorization")
			status, body := fb.embModelsStatus, fb.embModelsJSON
			fb.mu.Unlock()
			w.WriteHeader(status)
			io.WriteString(w, body)
		case "/v1/embeddings":
			body, _ := io.ReadAll(r.Body)
			if r.Header.Get("User-Agent") == checkProgram {
				fb.serveCheck(w, body)
				return
			}
			fb.mu.Lock()
			fn := fb.onEmbed
			fb.mu.Unlock()
			if fn != nil {
				fn(w, r, body)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3]}],"model":"openai/text-embedding-3-small","usage":{"prompt_tokens":8,"total_tokens":8}}`)
		default:
			if r.Header.Get("User-Agent") == checkProgram {
				fb.checks.ServeHTTP(w, r)
				return
			}
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(fb.server.Close)
	return fb
}

func (fb *fakeEmbeddingsBackend) serveCheck(w http.ResponseWriter, body []byte) {
	fb.mu.Lock()
	fb.checkCalls++
	fault := fb.checkFault
	fb.mu.Unlock()
	if fault == "http_500" {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"message":"boom"}}`)
		return
	}
	var req struct {
		Model string `json:"model"`
		Input any    `json:"input"`
	}
	if json.Unmarshal(body, &req) != nil || req.Model == "" || req.Input == nil {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"bad embedding check request"}}`)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	switch fault {
	case "empty_data":
		fmt.Fprintf(w, `{"object":"list","data":[],"model":%q,"usage":{"prompt_tokens":5,"total_tokens":5}}`, req.Model)
	case "empty_vector":
		fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[]}],"model":%q,"usage":{"prompt_tokens":5,"total_tokens":5}}`, req.Model)
	case "no_usage":
		fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":%q}`, req.Model)
	case "zero_tokens":
		fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":%q,"usage":{"prompt_tokens":0,"total_tokens":0}}`, req.Model)
	case "no_model":
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":5,"total_tokens":5}}`)
	default:
		fmt.Fprintf(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2,0.3]}],"model":%q,"usage":{"prompt_tokens":5,"total_tokens":5}}`, req.Model)
	}
}

func startEmbeddingsGateway(t *testing.T) *setup {
	t.Helper()
	// Each test has a schema of its own.
	t.Parallel()
	url := os.Getenv("IC_TEST_DATABASE_URL")
	if url == "" {
		t.Fatal("IC_TEST_DATABASE_URL is not set. `make test` starts a Postgres and sets it.")
	}
	ctx := context.Background()
	cfg, err := pgxpool.ParseConfig(url)
	if err != nil {
		t.Fatal(err)
	}
	name := schemaName(t)
	admin, err := pgxpool.New(ctx, url)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := admin.Exec(ctx, fmt.Sprintf(`DROP SCHEMA IF EXISTS %q CASCADE; CREATE SCHEMA %q`, name, name)); err != nil {
		t.Fatal(err)
	}
	cfg.ConnConfig.RuntimeParams["search_path"] = name
	cfg.ConnConfig.RuntimeParams["application_name"] = name
	cfg.MaxConns = 10
	db, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := migrate(ctx, db); err != nil {
		t.Fatal(err)
	}
	logs := &lockedBuffer{}
	x := &setup{t: t, logs: logs, time: time.Date(2026, 3, 10, 12, 0, 0, 0, time.UTC)}
	env := func(n string) string {
		return map[string]string{
			"IC_CREDENTIAL_OPENROUTER": "openrouter-secret",
			"IC_ADMIN_TOKEN":           testAdmin,
		}[n]
	}
	x.s = newServer(&store{db}, testAdmin, env, x.now, slog.New(slog.NewJSONHandler(logs, nil)))
	front := httptest.NewServer(x.s.handler())
	x.url = front.URL
	t.Cleanup(func() {
		front.Close()
		x.s.running.Wait()
		db.Close()
		admin.Exec(ctx, fmt.Sprintf(`DROP SCHEMA %q CASCADE`, name))
		admin.Close()
	})
	return x
}

func TestEmbeddingsPassthroughAndModelDiscovery(t *testing.T) {
	var gotBody []byte
	var gotHead http.Header
	var gotURI string
	fb := newFakeEmbeddingsBackend(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		gotBody = body
		gotHead = r.Header.Clone()
		gotURI = r.RequestURI
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.25,-0.5,0.75]}],"model":"openai/text-embedding-3-small","usage":{"prompt_tokens":9,"total_tokens":9,"cost":0.00000018}}`)
	})
	x := startEmbeddingsGateway(t)
	x.admin("PUT", "/api/backends/openrouter", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["chat","embeddings"],"check_models":{"chat":"gpt-6.1-terra","embeddings":"text-embedding-3-small"},"estimate":{"input":10,"output":50}}`, 200)

	k := x.key(roomy)
	resp, modelsBody := x.do("GET", "/v1/models", k, "")
	if resp.StatusCode != 200 {
		t.Fatalf("GET /v1/models: %d %s", resp.StatusCode, modelsBody)
	}
	for _, wantID := range []string{"openrouter/openai/gpt-6.1-terra", "openrouter/openai/text-embedding-3-small", "openrouter/openai/text-embedding-3-large", "openrouter/maker/unpriced-embed"} {
		if !strings.Contains(modelsBody, wantID) {
			t.Errorf("GET /v1/models missing %q in %s", wantID, modelsBody)
		}
	}

	// Open Mercato (@ai-sdk/openai) sends array input, encoding_format, and optional dimensions/user.
	before := "{\n\t\"encoding_format\": \"float\", \"model\" :  "
	after := ", \"input\": [\"hello \\u0077orld\"], \"dimensions\": 1536, \"user\": \"talaria-search\"}\n"
	req, _ := http.NewRequest("POST", x.url+"/v1/embeddings", strings.NewReader(before+`"text-embedding-3-small"`+after))
	req.Header.Set("Authorization", "Bearer "+k)
	req.Header.Set("Content-Type", "application/json")
	callResp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer callResp.Body.Close()
	respBytes, _ := io.ReadAll(callResp.Body)
	if callResp.StatusCode != 200 {
		t.Fatalf("POST /v1/embeddings: %d %s", callResp.StatusCode, respBytes)
	}
	if want := before + `"openai/text-embedding-3-small"` + after; string(gotBody) != want {
		t.Errorf("backend received\n%q\nwant\n%q", gotBody, want)
	}
	if gotURI != "/v1/embeddings" {
		t.Errorf("backend URI = %q, want /v1/embeddings", gotURI)
	}
	if gotHead.Get("Authorization") != "Bearer openrouter-secret" || strings.Contains(fmt.Sprint(gotHead), k) {
		t.Errorf("backend received wrong credential: %v", gotHead)
	}
	if callResp.Header.Get("X-Inference-Backend") != "openrouter" || callResp.Header.Get("X-Inference-Model") != "openai/text-embedding-3-small" || callResp.Header.Get("X-Inference-Control-Call") == "" {
		t.Errorf("missing X-Inference headers: %v", callResp.Header)
	}
	if remHdr := callResp.Header.Get("X-Inference-Control-Remaining-USD"); remHdr == "" {
		t.Errorf("missing X-Inference-Control-Remaining-USD header: %v", callResp.Header)
	} else if _, err := parseUSD(remHdr); err != nil {
		t.Errorf("bad X-Inference-Control-Remaining-USD %q: %v", remHdr, err)
	}
}

func TestEmbeddingsCostPrecedenceAndRecording(t *testing.T) {
	var handler func(w http.ResponseWriter, r *http.Request, body []byte)
	fb := newFakeEmbeddingsBackend(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		handler(w, r, body)
	})
	x := startEmbeddingsGateway(t)
	x.admin("PUT", "/api/backends/openrouter", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10,"output":50}}`, 200)
	k := x.key(roomy)

	try := func(model, wantCost, wantSource string, wantEst bool, wantInput, wantTokens int64, wantStatus int) {
		t.Helper()
		resp, b := x.do("POST", "/v1/embeddings", k, `{"model":"`+model+`","input":["hello"]}`)
		if resp.StatusCode != wantStatus {
			t.Fatalf("%s: got status %d %s, want %d", model, resp.StatusCode, b, wantStatus)
		}
		c := x.calls()[0]
		if c.Format != formatEmbeddings || c.Output != 0 || c.Input != wantInput || c.Tokens != wantTokens ||
			c.Cost.String() != wantCost || c.CostSource != wantSource || c.CostEstimated != wantEst {
			t.Errorf("%s: recorded %+v, want input=%d tokens=%d cost=%s source=%s est=%v",
				model, c, wantInput, wantTokens, wantCost, wantSource, wantEst)
		}
	}

	// 1. Reported cost (including scientific notation) wins over listed price.
	handler = func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":"openai/text-embedding-3-small","usage":{"prompt_tokens":8,"total_tokens":8,"cost":1.6e-7}}`)
	}
	try("text-embedding-3-small", "0.000000160", costReported, false, 8, 8, 200)

	// 2. Listed price with completion:"0" when backend omits cost.
	handler = func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":"openai/text-embedding-3-small","usage":{"prompt_tokens":1000,"total_tokens":1000}}`)
	}
	try("text-embedding-3-small", "0.000020000", costListed, true, 1000, 1000, 200)

	// 3. Listed price with omitted completion when backend omits cost.
	handler = func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":"openai/text-embedding-3-large","usage":{"prompt_tokens":1000,"total_tokens":1000}}`)
	}
	try("text-embedding-3-large", "0.000130000", costListed, true, 1000, 1000, 200)

	// 4. Backend blanket estimate when model has no listed price and backend omits cost.
	handler = func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"model":"maker/unpriced-embed","usage":{"prompt_tokens":1000,"total_tokens":1000}}`)
	}
	try("maker/unpriced-embed", "0.010000000", costBackend, true, 1000, 1000, 200)

	// 5. Upstream refusal costs nothing.
	handler = func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"message":"rate limit"}}`)
	}
	try("text-embedding-3-small", "0.000000000", costNone, false, 0, 0, 429)

	// 6. Missing usage on 200 falls back to held ceiling (input bytes only, no output tokens).
	handler = func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1]}]}`)
	}
	payload := `{"model":"text-embedding-3-small","input":["hello"]}`
	resp, _ := x.do("POST", "/v1/embeddings", k, payload)
	if resp.StatusCode != 200 {
		t.Fatalf("missing usage: got %d", resp.StatusCode)
	}
	c := x.calls()[0]
	if c.CostSource != costHeld || c.Output != 0 || c.Tokens != int64(len(payload)) {
		t.Errorf("missing usage recorded %+v, want costSource=held tokens=%d output=0", c, len(payload))
	}
}

func TestEmbeddingsHoldLimitsAndConcurrency(t *testing.T) {
	fb := newFakeEmbeddingsBackend(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}],"model":"openai/text-embedding-3-small","usage":{"prompt_tokens":10,"total_tokens":10}}`)
	})
	x := startEmbeddingsGateway(t)
	x.admin("PUT", "/api/backends/openrouter", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10,"output":50}}`, 200)

	// A tight token limit far below defaultMaxOutput (128,000) succeeds for embeddings.
	tight := x.key(`{"name":"tight-emb","limits":[{"period":"total","tokens":60}]}`)
	small := `{"model":"text-embedding-3-small","input":["hi"]}` // holds a token for each of its 49 bytes
	if resp, b := x.do("POST", "/v1/embeddings", tight, small); resp.StatusCode != 200 {
		t.Fatalf("tight embedding key got %d %s, want 200", resp.StatusCode, b)
	}
	// After settling at 10 tokens, 50 tokens remain; a larger body holding > 50 tokens is refused.
	big := `{"model":"text-embedding-3-small","input":["` + strings.Repeat("word ", 20) + `"]}`
	if resp, b := x.do("POST", "/v1/embeddings", tight, big); resp.StatusCode != 402 {
		t.Fatalf("over-limit embedding got %d %s, want 402", resp.StatusCode, b)
	}

	// Concurrent embedding calls cannot exceed the limit together.
	raceKey := x.key(`{"name":"race-emb","limits":[{"period":"total","tokens":58}]}`)
	ctx := context.Background()
	tx, err := x.s.store.db.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, "SELECT 1 FROM keys FOR UPDATE"); err != nil {
		t.Fatal(err)
	}
	const n = 3
	statuses := make(chan int, n)
	for range n {
		go func() {
			req, _ := http.NewRequest("POST", x.url+"/v1/embeddings", strings.NewReader(small))
			req.Header.Set("Authorization", "Bearer "+raceKey)
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				statuses <- 0
				return
			}
			resp.Body.Close()
			statuses <- resp.StatusCode
		}()
	}
	for deadline := time.After(30 * time.Second); ; {
		var waiting int
		// Other tests wait for locks too, so count the connections of this one. Not in tx, which would see
		// the same activity each time.
		if err := x.s.store.db.QueryRow(ctx, "SELECT count(*) FROM pg_stat_activity WHERE application_name = current_setting('application_name') AND wait_event_type = 'Lock'").Scan(&waiting); err != nil {
			t.Fatal(err)
		}
		if waiting == n {
			break
		}
		select {
		case <-deadline:
			t.Fatalf("%d of %d calls reached the key lock", waiting, n)
		case <-time.After(5 * time.Millisecond):
		}
	}
	tx.Rollback(ctx)
	got := map[int]int{}
	for range n {
		got[<-statuses]++
	}
	if got[200] != 1 || got[402] != n-1 {
		t.Errorf("concurrent embedding calls got %v, want one 200 and %d 402", got, n-1)
	}

	// Key restrictions and body safety rules apply to /v1/embeddings.
	narrow := x.key(`{"name":"narrow-emb","limits":[{"period":"day","usd":10}],"models":["openai/text-embedding-3-small"]}`)
	for _, tc := range []struct {
		what, body string
		want       int
	}{
		{"allowed model", small, 200},
		{"disallowed model", `{"model":"text-embedding-3-large","input":["hi"]}`, 403},
		{"background true", `{"model":"text-embedding-3-small","input":["hi"],"background":true}`, 400},
		{"previous_response_id", `{"model":"text-embedding-3-small","input":["hi"],"previous_response_id":"r1"}`, 400},
		{"models list", `{"model":"text-embedding-3-small","models":["openai/text-embedding-3-small"],"input":["hi"]}`, 400},
		{"file_id in input", `{"model":"text-embedding-3-small","input":[{"type":"file","file":{"file_id":"f1"}}]}`, 400},
	} {
		if resp, b := x.do("POST", "/v1/embeddings", narrow, tc.body); resp.StatusCode != tc.want {
			t.Errorf("%s: got %d %s, want %d", tc.what, resp.StatusCode, b, tc.want)
		}
	}

	// Free embedding model requires a token limit.
	x.admin("PUT", "/api/backends/local-emb", `{"base_url":"`+fb.server.URL+`","auth":"none","formats":["embeddings"],"check_models":{"embeddings":"maker/unpriced-embed"},"estimate":{},"position":1}`, 200)
	if resp, _ := x.do("POST", "/v1/embeddings", x.key(roomy), `{"model":"local-emb/maker/unpriced-embed","input":["hi"]}`); resp.StatusCode != 403 {
		t.Errorf("free embedding model without token limit got %d, want 403", resp.StatusCode)
	}
	if resp, b := x.do("POST", "/v1/embeddings", x.key(`{"name":"tok","limits":[{"period":"day","tokens":1000}]}`), `{"model":"local-emb/maker/unpriced-embed","input":["hi"]}`); resp.StatusCode != 200 {
		t.Errorf("free embedding model with token limit got %d %s, want 200", resp.StatusCode, b)
	}
}

func TestEmbeddingsBackendCheckAndModelListVariants(t *testing.T) {
	fb := newFakeEmbeddingsBackend(t, nil)
	x := startEmbeddingsGateway(t)

	// Invalid format and missing check_models.embeddings are refused.
	x.admin("PUT", "/api/backends/b", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["bogus"],"check_models":{"bogus":"m"},"estimate":{"input":1}}`, 400)
	x.admin("PUT", "/api/backends/b", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{},"estimate":{"input":1}}`, 400)

	// Check faults must refuse PUT /api/backends/{name}.
	for _, fault := range []string{"http_500", "empty_data", "empty_vector", "no_usage", "zero_tokens", "no_model"} {
		fb.mu.Lock()
		fb.checkFault = fault
		fb.mu.Unlock()
		resp, b := x.do("PUT", "/api/backends/b", testAdmin, `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10}}`)
		if resp.StatusCode != 400 {
			t.Errorf("fault %s: got %d %s, want 400", fault, resp.StatusCode, b)
		}
	}

	// Passing check succeeds and records a check call.
	fb.mu.Lock()
	fb.checkFault = ""
	fb.mu.Unlock()
	x.admin("PUT", "/api/backends/b", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10}}`, 200)
	calls := x.calls()
	if len(calls) == 0 || calls[0].Program != checkProgram || calls[0].Format != formatEmbeddings || calls[0].KeyID != nil {
		t.Errorf("expected recorded embeddings check call, got %+v", calls)
	}

	// Variant 1: embeddings-only backend that returns 404 on /v1/models and serves /v1/embeddings/models.
	fb.mu.Lock()
	fb.modelsStatus = 404
	fb.modelsJSON = `{"error":"not found"}`
	fb.mu.Unlock()
	x.admin("PUT", "/api/backends/or-only", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10}}`, 200)

	// Variant 2: OpenAI-compatible backend that lists all models (with prompt-only pricing) on /v1/models and returns 404 on /v1/embeddings/models.
	fb.mu.Lock()
	fb.modelsStatus = 200
	fb.modelsJSON = `{"data":[{"id":"text-embedding-3-small","pricing":{"prompt":"0.00000002"}}]}`
	fb.embModelsStatus = 404
	fb.embModelsJSON = `{"error":"not found"}`
	fb.mu.Unlock()
	x.admin("PUT", "/api/backends/openai-like", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10}}`, 200)
}

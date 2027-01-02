package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

const testAdmin = "the-administrator-token-of-the-tests"

// setup is a gateway on its own database schema, with one fake backend called "fake" that answers with h.
type setup struct {
	t       *testing.T
	s       *server
	url     string
	backURL string
	checks  *fakeChecks
	logs    *lockedBuffer

	mu   sync.Mutex
	time time.Time
}

type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

var (
	codeRe    = regexp.MustCompile(`code: (code-[0-9a-f]+)`)
	receiptRe = regexp.MustCompile(`receipt: (receipt-[0-9a-f]+)`)
)

// fakeChecks answers live backend checks and tracks exact prefix hashes to simulate prompt caching.
type fakeChecks struct {
	mu                sync.Mutex
	cached            map[string]bool
	fault             string
	faultFormat       string
	lastCall1CacheHit int64
	lastCodes         []string
}

func newFakeChecks() *fakeChecks {
	return &fakeChecks{cached: map[string]bool{}}
}

func (fc *fakeChecks) setFault(format, fault string) {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	fc.faultFormat = format
	fc.fault = fault
}

func (fc *fakeChecks) activeFault(format string) string {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	if fc.faultFormat == "" || fc.faultFormat == format {
		return fc.fault
	}
	return ""
}

func (fc *fakeChecks) recordCode(c string) {
	if c == "" {
		return
	}
	fc.mu.Lock()
	defer fc.mu.Unlock()
	fc.lastCodes = append(fc.lastCodes, c)
}

func (fc *fakeChecks) codes() []string {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	return append([]string{}, fc.lastCodes...)
}

func (fc *fakeChecks) cacheLookup(key string, eligible bool, callNum int, fault string) (readTokens, writeTokens int64) {
	fc.mu.Lock()
	defer fc.mu.Unlock()
	if !eligible {
		if callNum == 1 {
			fc.lastCall1CacheHit = 0
		}
		return 0, 0
	}
	if fc.cached[key] {
		readTokens = 4600
		if fault == "no_cache_read" {
			readTokens = 0
		} else if fault == "partial_cache" {
			readTokens = 930
		}
	} else {
		fc.cached[key] = true
		writeTokens = 4600
	}
	if callNum == 1 {
		fc.lastCall1CacheHit = readTokens
	}
	return readTokens, writeTokens
}

func prefixHash(parts ...[]byte) string {
	h := sha256.New()
	for _, p := range parts {
		h.Write(p)
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func (fc *fakeChecks) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var format string
	switch r.URL.Path {
	case "/v1/messages":
		format = formatAnthropic
	case "/v1/responses":
		format = formatResponses
	case "/v1/chat/completions":
		format = formatChat
	default:
		http.NotFound(w, r)
		return
	}
	fault := fc.activeFault(format)
	if fault == "http_500" {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"message":"boom"}}`)
		return
	}
	if fault == "not_sse" {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"m","usage":{"input_tokens":10,"output_tokens":5}}`)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	switch format {
	case formatAnthropic:
		fc.handleAnthropic(w, body, fault)
	case formatResponses:
		fc.handleResponses(w, body, fault)
	case formatChat:
		fc.handleChat(w, body, fault)
	}
}

func (fc *fakeChecks) handleAnthropic(w http.ResponseWriter, body []byte, fault string) {
	var req struct {
		Model    string            `json:"model"`
		Stream   bool              `json:"stream"`
		Tools    json.RawMessage   `json:"tools"`
		Messages []json.RawMessage `json:"messages"`
	}
	if json.Unmarshal(body, &req) != nil || !req.Stream || len(req.Messages) < 3 {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"bad request"}}`)
		return
	}
	var m2 struct {
		Content []struct {
			Type         string `json:"type"`
			Content      string `json:"content"`
			CacheControl *struct {
				Type string `json:"type"`
			} `json:"cache_control"`
		} `json:"content"`
	}
	json.Unmarshal(req.Messages[2], &m2)
	eligible := len(m2.Content) > 0 &&
		m2.Content[0].Type == "tool_result" &&
		m2.Content[0].CacheControl != nil &&
		m2.Content[0].CacheControl.Type == "ephemeral" &&
		len(strings.Fields(m2.Content[0].Content)) >= 4096
	key := prefixHash([]byte("anthropic"), req.Tools, req.Messages[0], req.Messages[1], req.Messages[2])
	callNum := 1
	if len(req.Messages) >= 5 {
		callNum = 2
	}
	cacheRead, cacheWrite := fc.cacheLookup(key, eligible, callNum, fault)
	model := req.Model
	if fault == "no_model" {
		model = ""
	}
	writeSSE := func(data string) {
		fmt.Fprintf(w, "data: %s\n\n", data)
	}
	usageStart := fmt.Sprintf(`"usage":{"input_tokens":50,"cache_read_input_tokens":%d,"cache_creation_input_tokens":%d,"output_tokens":1}`, cacheRead, cacheWrite)
	if fault == "no_usage" {
		usageStart = `"usage":null`
	}
	writeSSE(fmt.Sprintf(`{"type":"message_start","message":{"model":%q,%s}}`, model, usageStart))
	if fault == "failed_event" {
		writeSSE(`{"type":"error","error":{"type":"api_error","message":"failed"}}`)
		return
	}
	if callNum == 1 {
		code := ""
		if m := codeRe.FindStringSubmatch(m2.Content[0].Content); len(m) == 2 {
			code = m[1]
			fc.recordCode(code)
		}
		if fault == "wrong_code" {
			code = "wrong"
		}
		if fault != "no_tool_call" {
			writeSSE(`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_confirm_1","name":"confirm","input":{}}}`)
			args := fmt.Sprintf(`{"code":%q}`, code)
			if fault == "bad_tool_args" {
				args = `{"code":`
			}
			mid := len(args) / 2
			writeSSE(fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":%q}}`, args[:mid]))
			writeSSE(fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":%q}}`, args[mid:]))
			writeSSE(`{"type":"content_block_stop","index":0}`)
		}
	} else {
		var m4 struct {
			Content []struct {
				Type      string `json:"type"`
				ToolUseID string `json:"tool_use_id"`
				Content   string `json:"content"`
			} `json:"content"`
		}
		json.Unmarshal(req.Messages[4], &m4)
		reply := ""
		if len(m4.Content) > 0 && m4.Content[0].ToolUseID == "toolu_confirm_1" {
			if m := receiptRe.FindStringSubmatch(m4.Content[0].Content); len(m) == 2 {
				reply = m[1]
				fc.recordCode(reply)
			}
		}
		if fault == "wrong_receipt" {
			reply = "wrong"
		}
		mid := len(reply) / 2
		writeSSE(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)
		writeSSE(fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":%q}}`, reply[:mid]))
		writeSSE(fmt.Sprintf(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":%q}}`, reply[mid:]))
		writeSSE(`{"type":"content_block_stop","index":0}`)
	}
	if fault == "no_usage" {
		writeSSE(`{"type":"message_delta","usage":null}`)
	} else {
		writeSSE(`{"type":"message_delta","usage":{"output_tokens":15}}`)
	}
	if fault == "cut_stream" {
		return
	}
	writeSSE(`{"type":"message_stop"}`)
}

func (fc *fakeChecks) handleResponses(w http.ResponseWriter, body []byte, fault string) {
	var req struct {
		Model          string            `json:"model"`
		Stream         bool              `json:"stream"`
		PromptCacheKey string            `json:"prompt_cache_key"`
		Tools          json.RawMessage   `json:"tools"`
		Input          []json.RawMessage `json:"input"`
	}
	if json.Unmarshal(body, &req) != nil || !req.Stream || len(req.Input) < 3 {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"bad request"}}`)
		return
	}
	var item2 struct {
		Type   string `json:"type"`
		Output string `json:"output"`
	}
	json.Unmarshal(req.Input[2], &item2)
	eligible := req.PromptCacheKey != "" && item2.Type == "function_call_output" && len(strings.Fields(item2.Output)) >= 4096
	key := prefixHash([]byte("responses"), []byte(req.PromptCacheKey), req.Tools, req.Input[0], req.Input[1], req.Input[2])
	callNum := 1
	if len(req.Input) >= 5 {
		callNum = 2
	}
	cacheRead, _ := fc.cacheLookup(key, eligible, callNum, fault)
	model := req.Model
	if fault == "no_model" {
		model = ""
	}
	writeSSE := func(data string) {
		fmt.Fprintf(w, "data: %s\n\n", data)
	}
	writeSSE(`{"type":"response.created","response":{"usage":null}}`)
	if fault == "failed_event" {
		writeSSE(`{"type":"response.failed","response":{"status":"failed"}}`)
		return
	}
	if callNum == 1 {
		code := ""
		if m := codeRe.FindStringSubmatch(item2.Output); len(m) == 2 {
			code = m[1]
			fc.recordCode(code)
		}
		if fault == "wrong_code" {
			code = "wrong"
		}
		if fault != "no_tool_call" {
			args := fmt.Sprintf(`{"code":%q}`, code)
			if fault == "bad_tool_args" {
				args = `{"code":`
			}
			mid := len(args) / 2
			writeSSE(`{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_confirm_1","name":"confirm","arguments":""}}`)
			writeSSE(fmt.Sprintf(`{"type":"response.function_call_arguments.delta","output_index":0,"delta":%q}`, args[:mid]))
			writeSSE(fmt.Sprintf(`{"type":"response.function_call_arguments.delta","output_index":0,"delta":%q}`, args[mid:]))
			writeSSE(fmt.Sprintf(`{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"call_confirm_1","name":"confirm","arguments":%q}}`, args))
		}
	} else {
		var item4 struct {
			Type   string `json:"type"`
			CallID string `json:"call_id"`
			Output string `json:"output"`
		}
		json.Unmarshal(req.Input[4], &item4)
		reply := ""
		if item4.Type == "function_call_output" && item4.CallID == "call_confirm_1" {
			if m := receiptRe.FindStringSubmatch(item4.Output); len(m) == 2 {
				reply = m[1]
				fc.recordCode(reply)
			}
		}
		if fault == "wrong_receipt" {
			reply = "wrong"
		}
		mid := len(reply) / 2
		writeSSE(fmt.Sprintf(`{"type":"response.output_text.delta","delta":%q}`, reply[:mid]))
		writeSSE(fmt.Sprintf(`{"type":"response.output_text.delta","delta":%q}`, reply[mid:]))
	}
	if fault == "cut_stream" {
		return
	}
	usageJSON := fmt.Sprintf(`"usage":{"input_tokens":4650,"input_tokens_details":{"cached_tokens":%d},"output_tokens":15}`, cacheRead)
	if fault == "no_usage" {
		usageJSON = `"usage":null`
	}
	writeSSE(fmt.Sprintf(`{"type":"response.completed","response":{"model":%q,%s}}`, model, usageJSON))
}

func (fc *fakeChecks) handleChat(w http.ResponseWriter, body []byte, fault string) {
	var req struct {
		Model          string            `json:"model"`
		Stream         bool              `json:"stream"`
		PromptCacheKey string            `json:"prompt_cache_key"`
		Tools          json.RawMessage   `json:"tools"`
		Messages       []json.RawMessage `json:"messages"`
	}
	if json.Unmarshal(body, &req) != nil || !req.Stream || len(req.Messages) < 3 {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"bad request"}}`)
		return
	}
	var m2 struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	json.Unmarshal(req.Messages[2], &m2)
	eligible := req.PromptCacheKey != "" && m2.Role == "tool" && len(strings.Fields(m2.Content)) >= 4096
	key := prefixHash([]byte("chat"), []byte(req.PromptCacheKey), req.Tools, req.Messages[0], req.Messages[1], req.Messages[2])
	callNum := 1
	if len(req.Messages) >= 5 {
		callNum = 2
	}
	cacheRead, _ := fc.cacheLookup(key, eligible, callNum, fault)
	model := req.Model
	if fault == "no_model" {
		model = ""
	}
	writeSSE := func(data string) {
		fmt.Fprintf(w, "data: %s\n\n", data)
	}
	if fault == "failed_event" {
		writeSSE(`{"error":{"message":"boom"}}`)
		return
	}
	if callNum == 1 {
		code := ""
		if m := codeRe.FindStringSubmatch(m2.Content); len(m) == 2 {
			code = m[1]
			fc.recordCode(code)
		}
		if fault == "wrong_code" {
			code = "wrong"
		}
		if fault != "no_tool_call" {
			args := fmt.Sprintf(`{"code":%q}`, code)
			if fault == "bad_tool_args" {
				args = `{"code":`
			}
			mid := len(args) / 2
			writeSSE(fmt.Sprintf(`{"model":%q,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_confirm_1","type":"function","function":{"name":"confirm","arguments":%q}}]}}]}`, model, args[:mid]))
			writeSSE(fmt.Sprintf(`{"model":%q,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":%q}}]}}]}`, model, args[mid:]))
		}
		writeSSE(fmt.Sprintf(`{"model":%q,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`, model))
	} else {
		var m4 struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
			Content    string `json:"content"`
		}
		json.Unmarshal(req.Messages[4], &m4)
		reply := ""
		if m4.Role == "tool" && m4.ToolCallID == "call_confirm_1" {
			if m := receiptRe.FindStringSubmatch(m4.Content); len(m) == 2 {
				reply = m[1]
				fc.recordCode(reply)
			}
		}
		if fault == "wrong_receipt" {
			reply = "wrong"
		}
		mid := len(reply) / 2
		writeSSE(fmt.Sprintf(`{"model":%q,"choices":[{"index":0,"delta":{"content":%q}}]}`, model, reply[:mid]))
		writeSSE(fmt.Sprintf(`{"model":%q,"choices":[{"index":0,"delta":{"content":%q}}]}`, model, reply[mid:]))
		writeSSE(fmt.Sprintf(`{"model":%q,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, model))
	}
	if fault == "cut_stream" {
		return
	}
	if fault != "no_usage" {
		writeSSE(fmt.Sprintf(`{"model":%q,"choices":[],"usage":{"prompt_tokens":4650,"prompt_tokens_details":{"cached_tokens":%d},"completion_tokens":15}}`, model, cacheRead))
	}
	writeSSE(`[DONE]`)
}

func (x *setup) now() time.Time { x.mu.Lock(); defer x.mu.Unlock(); return x.time }

func (x *setup) pass(d time.Duration) { x.mu.Lock(); defer x.mu.Unlock(); x.time = x.time.Add(d) }

const testModels = `{"data":[
	{"id":"anthropic/claude-opus-5.5","pricing":{"prompt":"0.000004","completion":"0.00002","input_cache_read":"0.0000002","input_cache_write":"0.000005"}},
	{"id":"openai/gpt-6.1-terra","pricing":{"prompt":"0.000001","completion":"0.000005"}},
	{"id":"one/twin-1.0"},{"id":"two/twin-1.0"},
	{"id":"maker/unpriced"}]}`

var schemas atomic.Int64

// schemaName numbers the names, because Postgres cuts a name to 63 bytes and the names of two subtests can
// begin with the same 63.
func schemaName(t *testing.T) string {
	name := "test_" + strings.ToLower(strings.NewReplacer("/", "_", " ", "_").Replace(t.Name()))
	return fmt.Sprintf("%s_%d", name[:min(len(name), 50)], schemas.Add(1))
}

func start(t *testing.T, h http.HandlerFunc) *setup {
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

	fc := newFakeChecks()
	logs := &lockedBuffer{}
	back := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			if r.Header.Get("Anthropic-Version") != "" {
				io.WriteString(w, `{"data":[{"id":"anthropic/claude-opus-5.5[1m]","type":"model"},{"id":"openai/gpt-6.1-terra","type":"model"}],"has_more":false}`)
				return
			}
			io.WriteString(w, testModels)
			return
		}
		if r.Header.Get("User-Agent") == checkProgram {
			fc.ServeHTTP(w, r)
			return
		}
		h(w, r)
	}))
	x := &setup{t: t, backURL: back.URL, checks: fc, logs: logs, time: time.Date(2026, 3, 10, 12, 0, 0, 0, time.UTC)}
	env := func(n string) string {
		return map[string]string{
			"IC_CREDENTIAL_FAKE":       "backend-secret",
			"IC_CREDENTIAL_OPENROUTER": "openrouter-secret",
			"IC_CREDENTIAL_ANTHROPIC":  "anthropic-secret",
			"IC_CREDENTIAL_GOOGLE":     "google-secret",
			"IC_ADMIN_TOKEN":           testAdmin,
		}[n]
	}
	x.s = newServer(&store{db}, testAdmin, env, x.now, slog.New(slog.NewJSONHandler(logs, nil)))
	front := httptest.NewServer(x.s.handler())
	x.url = front.URL
	t.Cleanup(func() {
		front.Close()
		x.s.running.Wait()
		back.Close()
		db.Close()
		admin.Exec(ctx, fmt.Sprintf(`DROP SCHEMA %q CASCADE`, name))
		admin.Close()
	})
	x.admin("PUT", "/api/backends/fake", `{"base_url":"`+back.URL+`","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic","responses","chat"],"check_models":{"anthropic":"claude-opus-5-5","responses":"gpt-6.1-terra","chat":"gpt-6.1-terra"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50}}`, 200)
	return x
}

func (x *setup) do(method, path, token, body string) (*http.Response, string) {
	x.t.Helper()
	req, _ := http.NewRequest(method, x.url+path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		x.t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

func (x *setup) admin(method, path, body string, want int) string {
	x.t.Helper()
	resp, b := x.do(method, path, testAdmin, body)
	if resp.StatusCode != want {
		x.t.Fatalf("%s %s: %d %s", method, path, resp.StatusCode, b)
	}
	return b
}

func (x *setup) key(body string) string {
	x.t.Helper()
	var k struct{ Secret string }
	json.Unmarshal([]byte(x.admin("POST", "/api/keys", body, 201)), &k)
	return k.Secret
}

// calls returns the records of every call, newest first, once each has ended.
func (x *setup) calls() []call {
	x.t.Helper()
	x.s.running.Wait()
	c, err := x.s.store.calls(context.Background(), 0, 0, 100)
	if err != nil {
		x.t.Fatal(err)
	}
	return c
}

const opus = `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`

func answer(w http.ResponseWriter, r *http.Request) {
	io.Copy(io.Discard, r.Body)
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, `{"model":"claude-opus-5.5","usage":{"input_tokens":10,"cache_read_input_tokens":1000,"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_5m_input_tokens":100,"ephemeral_1h_input_tokens":0},"output_tokens":20}}`)
}

const roomy = `{"name":"roomy","limits":[{"period":"month","usd":100}]}`

// This test is not parallel, so no other one allocates while it measures.
func TestReadingALargeRequestTakesLittleMemory(t *testing.T) {
	words := strings.Repeat("word ", 1<<20)
	for _, c := range []struct{ format, body string }{
		{formatAnthropic, `{"model":"m","max_tokens":1,"messages":[{"role":"user","content":"` + words + `"}]}`},
		{formatAnthropic, `{"model":"m","max_tokens":1,"messages":[{"role":"user","content":[{"type":"text","text":"` + words + `"}]}]}`},
		{formatResponses, `{"model":"m","max_output_tokens":1,"input":[{"role":"user","content":[{"type":"input_text","text":"` + words + `"}]}]}`},
		{formatChat, `{"model":"m","max_tokens":1,"messages":[{"role":"system","content":"` + words + `"},{"role":"user","content":"hi"}]}`},
		{formatGemini, `{"generationConfig":{"maxOutputTokens":1},"contents":[{"parts":[{"text":"` + words + `"}]}]}`},
	} {
		body := []byte(c.body)
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		q, err := readRequest(c.format, body)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok, _ := conversationKey(1, c.format, q.model, q.fields); !ok {
			t.Errorf("%s: the request has no conversation", c.format)
		}
		runtime.ReadMemStats(&after)
		if used := after.TotalAlloc - before.TotalAlloc; used > uint64(len(body)/10) {
			t.Errorf("%s: reading %d bytes took %d bytes of memory", c.format, len(body), used)
		}
	}
}

func TestABodyThatIsNotJSONIsRefusedWithoutQuotingIt(t *testing.T) {
	for _, body := range []string{`{"model":"m","secret":{"a":tru}}`, `{"model":"m","secret":[1,2`, `{"model":"m" "secret":1}`, `{"model":"m","secret":[1}`, `{"model":"m","secret"`} {
		_, err := readRequest(formatAnthropic, []byte(body))
		if err == nil || !strings.Contains(err.Error(), "not valid JSON after byte") || strings.Contains(err.Error(), "secret") {
			t.Errorf("%s: got %v", body, err)
		}
	}
}

func TestABodyWithAnotherModelIsNotCopiedAndCanBeSentAgain(t *testing.T) {
	body := []byte(opus)
	q, err := readRequest(formatAnthropic, body)
	if err != nil {
		t.Fatal(err)
	}
	parts := q.modelAt.replace(body, "other")
	if &parts[0][0] != &body[0] || &parts[2][0] != &body[q.modelAt.end] {
		t.Error("the parts are a copy of the body")
	}
	req, err := post(t.Context(), "http://localhost", parts)
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Replace(opus, "claude-opus-5-5", "other", 1)
	io.CopyN(io.Discard, req.Body, 20) // a connection that ends early has read some of the body
	again, err := req.GetBody()
	if err != nil {
		t.Fatal(err)
	}
	if got, err := io.ReadAll(again); string(got) != want || err != nil {
		t.Errorf("the second try sends %q, %v, want %q", got, err, want)
	}
	if rest, err := io.ReadAll(req.Body); string(rest) != want[20:] || err != nil {
		t.Errorf("the first try goes on with %q, %v, want %q", rest, err, want[20:])
	}
}

func TestARequestReachesTheBackendWithOnlyItsModelNameAndCredentialChanged(t *testing.T) {
	var got []byte
	var head http.Header
	var uri string
	var length int64
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
		head, uri, length = r.Header, r.RequestURI, r.ContentLength
		answer(w, r)
	})
	k := x.key(roomy)
	// Odd spacing, number forms, escapes and key order, which re-encoding the JSON would change.
	before, after := "{ \"system\":[{\"type\":\"text\",\"text\":\"caf\\u00e9 <b>\",\"cache_control\":{\"type\":\"ephemeral\",\"ttl\":\"1h\"}}],\n\t\"model\" :  ", ", \"temperature\":1.0,\"max_tokens\":1e2, \"metadata\":{\"model\":\"inner\"},\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"cache_control\":{\"type\":\"ephemeral\"}}]}]}\n"
	req, _ := http.NewRequest("POST", x.url+"/v1/messages?beta=true", strings.NewReader(before+`"claude-opus-5-5"`+after))
	req.Header.Set("X-Api-Key", k)
	req.Header.Set("Anthropic-Beta", "some-beta")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if want := before + `"anthropic/claude-opus-5.5"` + after; string(got) != want {
		t.Errorf("the backend got\n%q\nwant\n%q", got, want)
	}
	if length != int64(len(got)) {
		t.Errorf("the backend was told of %d bytes and got %d", length, len(got))
	}
	if uri != "/v1/messages?beta=true" || head.Get("Anthropic-Beta") != "some-beta" {
		t.Errorf("the backend got %s with %v", uri, head)
	}
	if head.Get("Authorization") != "Bearer backend-secret" || strings.Contains(fmt.Sprint(head), k) {
		t.Errorf("the backend got the wrong credential: %v", head)
	}
}

func TestOnlyKnownHeadersAndQueriesReachTheBackend(t *testing.T) {
	var got http.Header
	calls := 0
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		got, calls = r.Header, calls+1
		answer(w, r)
	})
	k := x.key(roomy)
	send := func(query string, head map[string]string) int {
		t.Helper()
		req, err := http.NewRequest("POST", x.url+pathResponses+query, strings.NewReader(`{"model":"gpt-6.1-terra","input":"hi"}`))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Authorization", "Bearer "+k)
		for name, v := range head {
			req.Header.Set(name, v)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}

	kept := map[string]string{"User-Agent": "codex_exec/0.179.0", "Accept": "text/event-stream", "Content-Type": "application/json",
		"X-Codex-Beta-Features": "remote_compaction_v2", "Session-Id": "s", "X-Session-Id": "s", "HTTP-Referer": "https://x", "X-Title": "x", "X-OpenRouter-Title": "x"}
	dropped := map[string]string{"OpenAI-Project": "proj_other", "OpenAI-Organization": "org_other", "X-Codex-Exclude": "usage",
		"X-OpenRouter-Cache": "true", "X-Forwarded-For": "10.0.0.1", "Cookie": "c=1", "X-Of-Tomorrow": "x"}
	all := maps.Clone(kept)
	maps.Copy(all, dropped)
	calls = 0
	if status := send("", all); status != 200 || calls != 1 {
		t.Fatalf("got %d after %d calls", status, calls)
	}
	for name, v := range kept {
		if got.Get(name) != v {
			t.Errorf("%s reached the backend as %q, want %q", name, got.Get(name), v)
		}
	}
	for name := range dropped {
		if v := got.Get(name); v != "" {
			t.Errorf("%s reached the backend as %q", name, v)
		}
	}

	calls = 0
	for _, query := range []string{"?project=proj_other", "?beta=true&service_tier=priority", "?beta=true&project;x=1", "?%zz"} {
		if status := send(query, nil); status != 400 || calls != 0 {
			t.Errorf("%s: got %d after %d calls, want 400 and none", query, status, calls)
		}
	}
}

func TestOnlyKnownHeadersOfABackendReachTheCaller(t *testing.T) {
	kept := map[string]string{"Content-Type": "application/json", "Retry-After": "7", "Retry-After-Ms": "7000", "X-Should-Retry": "true",
		"Request-Id": "req_1", "X-Request-Id": "req_2", "X-Generation-Id": "gen_1", "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
		"OpenAI-Model": "gpt-6.1-terra", "X-Reasoning-Included": "true"}
	dropped := map[string]string{"Anthropic-Organization-Id": "org_owner", "OpenAI-Organization": "org_owner", "OpenAI-Project": "proj_owner",
		"Anthropic-RateLimit-Tokens-Remaining": "5", "X-RateLimit-Remaining-Requests": "5", "Set-Cookie": "c=1",
		"Strict-Transport-Security": "max-age=1", "Alt-Svc": `h3=":443"`, "Location": "https://x", "X-Of-Tomorrow": "x"}
	status := 200
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		for _, headers := range []map[string]string{kept, dropped} {
			for name, v := range headers {
				w.Header().Set(name, v)
			}
		}
		w.WriteHeader(status)
		io.WriteString(w, `{"model":"claude-opus-5.5","usage":{"input_tokens":1,"output_tokens":1}}`)
	})
	k := x.key(roomy)
	for _, status = range []int{200, 429} {
		resp, _ := x.do("POST", "/v1/messages", k, opus)
		if resp.StatusCode != status {
			t.Fatalf("got %d, want %d", resp.StatusCode, status)
		}
		for name, v := range kept {
			if got := resp.Header.Get(name); got != v {
				t.Errorf("%d: %s reached the caller as %q, want %q", status, name, got, v)
			}
		}
		for name := range dropped {
			if v := resp.Header.Get(name); v != "" {
				t.Errorf("%d: %s reached the caller as %q", status, name, v)
			}
		}
	}
}

// sendTogether sends n calls that all reach the key's row in the database before any gets past it, and
// returns the status of each as it ends.
func sendTogether(x *setup, k string, n int) <-chan int {
	x.t.Helper()
	ctx := context.Background()
	// With the key's row locked here, every call gets as far as it can without the row, and they all
	// go on at the same moment.
	tx, err := x.s.store.db.Begin(ctx)
	if err != nil {
		x.t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, "SELECT 1 FROM keys FOR UPDATE"); err != nil {
		x.t.Fatal(err)
	}
	status := make(chan int, n)
	for range n {
		go func() {
			req, _ := http.NewRequest("POST", x.url+"/v1/messages", strings.NewReader(opus))
			req.Header.Set("X-Api-Key", k)
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				status <- 0
				return
			}
			resp.Body.Close()
			status <- resp.StatusCode
		}()
	}
	for deadline := time.After(30 * time.Second); ; {
		var waiting int
		// Other tests wait for locks too, so count the connections of this one. Not in tx, which would see
		// the same activity each time.
		if err := x.s.store.db.QueryRow(ctx, "SELECT count(*) FROM pg_stat_activity WHERE application_name = current_setting('application_name') AND wait_event_type = 'Lock'").Scan(&waiting); err != nil {
			x.t.Fatal(err)
		}
		if waiting == n {
			return status
		}
		select {
		case <-deadline:
			x.t.Fatalf("%d of %d calls reached the key's row", waiting, n)
		case <-time.After(5 * time.Millisecond):
		}
	}
}

func TestCallsSentAtOnceCannotPassALimitTogether(t *testing.T) {
	const n = 3
	// One call holds about 190 tokens, so there is room for one and not for two.
	for _, c := range []struct {
		what, limits string
		refused      int
	}{
		{"tokens", `"limits":[{"period":"total","tokens":200}]`, 402},
		{"tokens in a minute", `"limits":[{"period":"day","usd":9},{"period":"minute","tokens":200}]`, 429},
		{"calls in a minute", `"limits":[{"period":"day","usd":9},{"period":"minute","calls":1}]`, 429},
		{"calls at once", `"limits":[{"period":"day","usd":9}],"rules":"single"`, 429},
	} {
		t.Run(c.what, func(t *testing.T) {
			release := make(chan struct{})
			x := start(t, func(w http.ResponseWriter, r *http.Request) {
				<-release
				answer(w, r)
			})
			x.addRules("rules single { max-in-flight 1 }")
			status := sendTogether(x, x.key(`{"name":"tight",`+c.limits+`}`), n)
			// The call that got through runs until the others are refused, so its room does not come back early.
			for range n - 1 {
				if got := <-status; got != c.refused {
					t.Errorf("a call got %d, want %d", got, c.refused)
				}
			}
			close(release)
			if got := <-status; got != 200 {
				t.Errorf("the last call got %d, want 200", got)
			}
		})
	}
}

func TestACallIsHeldForTheMostItCouldUse(t *testing.T) {
	x := start(t, answer)
	screenshot := strings.Repeat("a", 1_000_000)
	claude := `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + screenshot + `"}}]}]}`
	gpt := `{"model":"gpt-6.1-terra","max_completion_tokens":100,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,` + screenshot + `"}}]}]}`
	for _, c := range []struct {
		what, path, body string
		limit, want      int
	}{
		{"dense text that could pass the limit", "/v1/messages", opus, len(opus) + 99, 402},
		{"dense text that cannot", "/v1/messages", opus, len(opus) + 100, 200},
		{"a large screenshot for Claude", "/v1/messages", claude, 6_000, 200},
		{"a large screenshot for a model whose images can use more", "/v1/chat/completions", gpt, 36_000, 402},
	} {
		k := x.key(fmt.Sprintf(`{"name":"most","limits":[{"period":"total","tokens":%d}]}`, c.limit))
		if resp, body := x.do("POST", c.path, k, c.body); resp.StatusCode != c.want {
			t.Errorf("%s: got %d %s, want %d", c.what, resp.StatusCode, body, c.want)
		}
	}
}

func TestEveryAttemptOfACallWithFallbacksIsHeld(t *testing.T) {
	const tools = `,"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":2}]`
	for _, c := range []struct {
		what, fields string
		attempts     int64 // each reads the body
		rewritten    int64 // what earlier attempts wrote, which the later ones read
		output       int64
		searches     int64
		fast         bool
	}{
		{"none", ``, 1, 0, 100, 0, false},
		{"null", `,"fallbacks":null`, 1, 0, 100, 0, false},
		{"the default one", `,"fallbacks":"default"`, 2, 100, 200, 0, false},
		{"two", `,"fallbacks":[{"model":"a"},{"model":"b","max_tokens":null}]`, 3, 100 + 200, 300, 0, false},
		{"one with a longer answer", `,"fallbacks":[{"model":"a","max_tokens":5000}]`, 2, 100, 5100, 0, false},
		{"one that is fast", `,"fallbacks":[{"model":"a","speed":"fast"}]`, 2, 100, 200, 0, true},
		{"one, with searches", `,"fallbacks":[{"model":"a"}]` + tools, 2, 300, 600, 4, false},
	} {
		body := `{"model":"m","max_tokens":100` + c.fields + `}`
		r, err := readRequest(formatAnthropic, []byte(body))
		if err != nil {
			t.Fatalf("%s: %v", c.what, err)
		}
		want := usage{Input: c.attempts*int64(len(body)) + c.rewritten, Output: c.output, WebSearches: c.searches, Fast: c.fast}
		if got := r.most("claude"); got != want {
			t.Errorf("%s: held %+v, want %+v", c.what, got, want)
		}
		if r.fast {
			t.Errorf("%s: the call itself counts as fast", c.what)
		}
	}
	for _, fields := range []string{`,"fallbacks":7`, `,"fallbacks":[{"model":"a","max_tokens":"many"}]`, `,"fallbacks":[{"model":"a","Max_Tokens":9}]`, `,"fallbacks":["a"]`, `,"fallbacks":[{},{},{},{}]`} {
		if _, err := readRequest(formatAnthropic, []byte(`{"model":"m","max_tokens":100`+fields+`}`)); err == nil {
			t.Errorf("%s was accepted, and its cost cannot be held", fields)
		}
	}
}

func TestEveryWebSearchACallAllowsIsHeld(t *testing.T) {
	for _, c := range []struct {
		what, format, fields string
		want                 int64
	}{
		{"no search tool", formatResponses, `"tools":[{"type":"function","name":"web_search"}],"max_tool_calls":9`, 0},
		{"no limit", formatResponses, `"tools":[{"type":"web_search","external_web_access":false}]`, uncappedSearches},
		{"an empty limit", formatResponses, `"tools":[{"type":"web_search"}],"max_tool_calls":null`, uncappedSearches},
		{"a low limit", formatResponses, `"tools":[{"type":"web_search_preview_2025_03_11"}],"max_tool_calls":4`, 4},
		{"a high limit", formatResponses, `"tools":[{"type":"web_search"}],"max_tool_calls":100`, 100},
		{"two tools that share a limit", formatResponses, `"tools":[{"type":"web_search"},{"type":"openrouter:web_search"}],"max_tool_calls":4`, 4},
		{"a tool sent in the input", formatResponses, `"input":[{"type":"additional_tools","role":"developer","tools":[{"type":"web_search"}]}]`, uncappedSearches},
		{"a tool that a tool search found", formatResponses, `"input":[{"type":"tool_search_output","call_id":"c","tools":[{"type":"web_search"}]}]`, uncappedSearches},
		{"a tool in a group", formatResponses, `"tools":[{"type":"namespace","name":"n","tools":[{"type":"web_search"}]}]`, uncappedSearches},
		{"a tool added in the middle of a conversation in Chat", formatChat, `"messages":[{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search"}}}]}]`, uncappedSearches},
		{"OpenRouter's tool", formatChat, `"tools":[{"type":"openrouter:web_search","parameters":{"max_uses":3}}]`, 3},
		{"OpenRouter's tool with no limit", formatChat, `"tools":[{"type":"openrouter:web_search"}]`, uncappedSearches},
		{"OpenRouter's tool in Messages", formatAnthropic, `"tools":[{"type":"openrouter:web_search","parameters":{"max_uses":3}}]`, 3},
		{"a limit in another case", formatChat, `"tools":[{"type":"openrouter:web_search","Parameters":{"max_uses":1}}]`, uncappedSearches},
		{"a tool in Messages that cannot be read", formatAnthropic, `"tools":[{"type":"openrouter:web_search","type":"custom"}]`, uncappedSearches},
		{"a tool in Messages with no kind that can be read", formatAnthropic, `"tools":[{"type":["openrouter:web_search"]}]`, uncappedSearches},
		{"OpenRouter's plugin", formatChat, `"plugins":[{"id":"web"}]`, 1},
		{"search options", formatChat, `"web_search_options":{}`, 1},
		{"Claude's tool", formatAnthropic, `"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5}]`, 5},
		{"Claude's tool with no limit", formatAnthropic, `"tools":[{"type":"web_search_20250305","name":"web_search"}]`, uncappedSearches},
		{"Claude's tool with a limit that is too high", formatAnthropic, `"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5000}]`, 5000},
	} {
		r, err := readRequest(c.format, []byte(`{"model":"m",`+c.fields+`}`))
		if err != nil || r.webSearches != c.want {
			t.Errorf("%s: held %d searches, %v, want %d", c.what, r.webSearches, err, c.want)
		}
	}
}

func TestWebSearchesAreCountedFromTheAnswer(t *testing.T) {
	const items = `{"type":"web_search_call","action":{"type":"search","query":"heron"}},{"type":"web_search_call","action":{"type":"open_page"}},{"type":"web_search_call","action":{"type":"find_in_page"}},{"type":"message","content":[]}`
	const tokens = `"input_tokens":10,"output_tokens":20`
	for _, c := range []struct {
		what, format string
		stream       bool
		answer       string
		want         int64
	}{
		{"items", formatResponses, false, `{"output":[` + items + `],"usage":{` + tokens + `}}`, 1},
		{"items sent one by one and repeated", formatResponses, true, `data: {"type":"response.output_item.done","item":{"type":"web_search_call","action":{"type":"search"}}}` + "\n\n" + `data: {"type":"response.completed","response":{"output":[` + items + `],"usage":{` + tokens + `}}}` + "\n\n", 1},
		{"items sent one by one only", formatResponses, true, `data: {"type":"response.output_item.done","item":{"type":"web_search_call","action":{"type":"search"}}}` + "\n\n" + `data: {"type":"response.completed","response":{"output":[],"usage":{` + tokens + `}}}` + "\n\n", 1},
		{"OpenRouter's count", formatResponses, false, `{"output":[],"usage":{` + tokens + `,"server_tool_use_details":{"web_search_requests":2}}}`, 2},
		{"a count that is not a whole number", formatResponses, false, `{"output":[` + items + `],"usage":{` + tokens + `,"server_tool_use_details":{"web_search_requests":"two"}}}`, 1},
		{"details that are not an object", formatResponses, false, `{"output":[` + items + `],"usage":{` + tokens + `,"server_tool_use_details":[2]}}`, 1},
		{"OpenRouter's count in Chat", formatChat, false, `{"usage":{"prompt_tokens":10,"completion_tokens":20,"server_tool_use_details":{"web_search_requests":2}}}`, 2},
	} {
		r := &reader{format: c.format, stream: c.stream}
		r.Write([]byte(c.answer))
		if got := r.done(); got.WebSearches != c.want || !got.hasUsage || !got.finished {
			t.Errorf("%s: read %+v, want %d searches", c.what, got, c.want)
		}
	}
}

func TestSearchesInResponsesCountTowardsTheLimit(t *testing.T) {
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"openai/gpt-6.1-terra","output":[{"type":"web_search_call","action":{"type":"search"}}],"usage":{"input_tokens":10,"output_tokens":20}}`)
	})
	const body = `{"model":"gpt-6.1-terra","max_output_tokens":100,"tools":[{"type":"web_search"}],"input":"hi"`
	k := x.key(`{"name":"search","limits":[{"period":"total","usd":0.25}]}`)
	if resp, b := x.do("POST", "/v1/responses", k, body+`}`); resp.StatusCode != 402 {
		t.Errorf("30 searches at $0.01 against $0.25: got %d %s, want 402", resp.StatusCode, b)
	}
	if resp, b := x.do("POST", "/v1/responses", k, body+`,"max_tool_calls":5}`); resp.StatusCode != 200 {
		t.Fatalf("5 searches at $0.01 against $0.25: got %d %s, want 200", resp.StatusCode, b)
	}
	// The answer states no cost: 10 tokens at $1 and 20 at $5 a million, and one search at $0.01.
	if c := x.calls()[0]; c.WebSearches != 1 || c.Cost.String() != "0.010110000" {
		t.Errorf("recorded %+v, want one search and $0.01011", c)
	}
}

func TestASecondLimitOnTheAnswerRaisesWhatIsHeld(t *testing.T) {
	for _, c := range []struct {
		what, format, fields string
		want                 int64
	}{
		{"a longer one of llama.cpp's own", formatChat, `"max_tokens":10,"n_predict":5000`, 5000},
		{"a shorter one, which other backends ignore", formatChat, `"max_tokens":5000,"n_predict":10`, 5000},
		{"a short one alone, which other backends ignore", formatChat, `"n_predict":10`, defaultMaxOutput},
		{"a longer one for the service behind OpenRouter", formatChat, `"max_tokens":10,"provider":{"options":{"openai":{"max_tokens":5000}}}`, 5000},
		{"a longer one in the spelling of another service", formatAnthropic, `"max_tokens":10,"provider":{"options":{"a":{},"b":{"config":{"maxOutputTokens":5000}}}}`, 5000},
		{"other options", formatChat, `"max_tokens":10,"provider":{"order":["openai"],"options":{"openai":{"seed":5000}}}`, 10},
		{"a longer one for each of several answers", formatChat, `"max_tokens":10,"n":3,"n_predict":5000`, 15000},
	} {
		r, err := readRequest(c.format, []byte(`{"model":"m",`+c.fields+`}`))
		if err != nil || r.maxOutput != c.want {
			t.Errorf("%s: held %d tokens, %v, want %d", c.what, r.maxOutput, err, c.want)
		}
	}
	for _, fields := range []string{`"n_predict":-1`, `"provider":{"options":{"openai":{"max_tokens":"many"}}}`} {
		if _, err := readRequest(formatChat, []byte(`{"model":"m","max_tokens":10,`+fields+`}`)); err == nil {
			t.Errorf("%s was accepted, and its length cannot be held", fields)
		}
	}
}

func TestACallerCannotUnderstateHowLongAnAnswerMayBe(t *testing.T) {
	for _, c := range []struct {
		what, format, body string
		want               int64 // zero when the call is refused
	}{
		{"an exponent", formatAnthropic, `{"model":"m","max_tokens":1e5}`, 100_000},
		{"no bound", formatAnthropic, `{"model":"m"}`, defaultMaxOutput},
		{"a bound of zero", formatChat, `{"model":"m","max_tokens":0}`, defaultMaxOutput},
		{"a field that only other formats have", formatResponses, `{"model":"m","max_tokens":1}`, 0},
		{"two fields that disagree", formatChat, `{"model":"m","max_tokens":1,"max_completion_tokens":900}`, 900},
		{"several answers", formatChat, `{"model":"m","max_tokens":100,"n":5}`, 500},
		{"text", formatAnthropic, `{"model":"m","max_tokens":"100000"}`, 0},
	} {
		r, err := readRequest(c.format, []byte(c.body))
		if r.maxOutput != c.want || (err != nil) != (c.want == 0) {
			t.Errorf("%s: held back %d, %v, want %d", c.what, r.maxOutput, err, c.want)
		}
	}
}

func TestARaisedBoundNeverLowersTheHold(t *testing.T) {
	searches := func(n int) string {
		return `"tools":[` + strings.Repeat(`{"type":"web_search_20250305","name":"web_search","max_uses":1000},`, n-1) +
			`{"type":"web_search_20250305","name":"web_search","max_uses":1000}]`
	}
	held := func(format, fields string) usage {
		r, err := readRequest(format, []byte(`{"model":"m",`+fields+`}`))
		if err != nil {
			t.Fatalf("%.80s: %v", fields, err)
		}
		return r.most("m")
	}
	p := price{Input: 1_000_000, Output: 600 * nanoPerDollar}
	for _, c := range []struct{ what, format, less, more string }{
		{"the request of issue 23", formatAnthropic, `"max_tokens":1000,"n":128,` + searches(73),
			`"max_tokens":1000,"n_predict":1e12,"n":128,` + searches(73)},
		{"one more search tool", formatAnthropic, `"max_tokens":1e12,"n":128,` + searches(72), `"max_tokens":1e12,"n":128,` + searches(73)},
		{"longer fallbacks", formatAnthropic, `"max_tokens":1000,"fallbacks":[{},{},{}],` + searches(100),
			`"max_tokens":1000,"n_predict":1e12,"n":128,"fallbacks":[{"max_tokens":1e12},{"max_tokens":1e12},{"max_tokens":1e12}],` + searches(100)},
	} {
		less, more := held(c.format, c.less), held(c.format, c.more)
		if more.Output < less.Output || more.Input < less.Input || more.WebSearches < less.WebSearches || more.total() < less.total() || p.cost(more) < p.cost(less) {
			t.Errorf("%s: held %+v, less than %+v", c.what, more, less)
		}
		if more.total() > ceiling || p.cost(more) > usd(ceiling) {
			t.Errorf("%s: held %+v at $%s, above the ceiling", c.what, more, p.cost(more))
		}
	}
}

func TestHoldArithmeticStopsAtTheCeiling(t *testing.T) {
	for _, c := range []struct {
		what      string
		got, want int64
	}{
		{"a sum", satAdd(2, 3), 5},
		{"a sum past the ceiling", satAdd(ceiling, 1), ceiling},
		{"a sum past an int64", satAdd(math.MaxInt64, math.MaxInt64), ceiling},
		{"a product", satMul(2, 3), 6},
		{"a product with nothing", satMul(math.MaxInt64, 0), 0},
		{"a product past the ceiling", satMul(ceiling, 2), ceiling},
		{"a product past an int64", satMul(math.MaxInt64, math.MaxInt64), ceiling},
		{"the use a backend reports", usage{Input: math.MaxInt64, CacheRead: math.MaxInt64, CacheWrite: 1, Output: math.MaxInt64}.total(), ceiling},
	} {
		if c.got != c.want {
			t.Errorf("%s: %d, want %d", c.what, c.got, c.want)
		}
	}
}

func TestAHoldBelowZeroIsAFaultOfTheGateway(t *testing.T) {
	// The store has no database, so the check must come before anything is read or written.
	for _, c := range []call{{Tokens: -1}, {Cost: -1}} {
		_, _, err := (&store{}).hold(context.Background(), c, time.Time{})
		var r refusal
		if err == nil || errors.As(err, &r) {
			t.Errorf("held %d tokens at $%s: %v, want an error that is no refusal", c.Tokens, c.Cost, err)
		}
	}
}

func TestADearerServiceTierIsHeldAtItsPriceOrRefused(t *testing.T) {
	for _, c := range []struct {
		tier           string
		dearer, refuse bool
	}{
		{`null`, false, false},
		{`"auto"`, false, false},
		{`"default"`, false, false},
		{`"standard_only"`, false, false},
		{`"flex"`, false, false},
		{`"priority"`, true, false},
		{`"fast"`, true, false},
		{`"ultrafast"`, false, true},
		{`["priority"]`, false, true},
	} {
		for _, format := range []string{formatAnthropic, formatResponses, formatChat} {
			for _, place := range []string{
				`"service_tier":%s`, `"fallbacks":[{"model":"a","service_tier":%s}]`, `"fallbacks":[{"model":"a","speed":%s}]`,
				`"fallbacks":[{"model":"a","provider":{"options":{"openai":{"service_tier":%s}}}}]`,
				`"provider":{"options":{"openai":{"service_tier":%s}}}`, `"provider":{"options":{"google":{"serviceTier":%s}}}`,
			} {
				field := fmt.Sprintf(place, c.tier)
				r, err := readRequest(format, []byte(`{"model":"m",`+field+`}`))
				if r.most("m").Fast != c.dearer || (err != nil) != c.refuse {
					t.Errorf("%s in %s: held at the dearer price: %v, error %v", field, format, r.most("m").Fast, err)
				}
			}
		}
	}
}

func TestAFieldThatRaisesTheHoldIsRefusedInAnotherCase(t *testing.T) {
	for _, field := range []string{
		`"Max_Tool_Calls":100`, `"Web_Search_Options":{}`, `"Service_Tier":"priority"`, `"N_Predict":100000`,
		`"Provider":{"options":{"openai":{"max_tokens":100000}}}`, `"provider":{"Options":{"openai":{"max_tokens":100000}}}`,
	} {
		if _, err := readRequest(formatChat, []byte(`{"model":"m","max_tokens":10,`+field+`}`)); err == nil {
			t.Errorf("%s was accepted, and a backend that ignores case would act on it", field)
		}
	}
}

func TestAFieldThatTheGatewayDoesNotKnowIsRefused(t *testing.T) {
	for _, format := range []string{formatAnthropic, formatResponses, formatChat, formatEmbeddings, formatGemini} {
		for _, field := range []string{`"brand_new":{}`, `"stop_server_tools_when":[{"type":"step_count_is","step_count":100}]`, `"search_parameters":{"mode":"on"}`} {
			if _, err := readRequest(format, []byte(`{"model":"m",`+field+`}`)); err == nil || !strings.Contains(err.Error(), "not supported") {
				t.Errorf("%s: %s: got %v, want a refusal", format, field, err)
			}
		}
		if _, err := readRequest(format, []byte(`{"model":"m","brand_new":null}`)); err != nil {
			t.Errorf("%s: a field that is null: %v", format, err)
		}
	}
	for what, c := range map[string]struct{ format, fields string }{
		"Codex": {formatResponses, `"stream":true,"service_tier":"priority","input":[],"tools":[],"tool_choice":"auto","parallel_tool_calls":true,"reasoning":{"effort":"high"},"store":false,` +
			`"stream_options":{},"include":["reasoning.encrypted_content"],"instructions":"i","prompt_cache_key":"k","prompt_cache_options":{},"text":{},"client_metadata":{"a":"b"},"access_programs":{},"request_country":"US"`},
		"a chat":       {formatChat, `"messages":[],"stream":true,"stream_options":{"include_usage":true},"response_format":{},"reasoning_effort":"low","seed":1,"stop":["a"],"user":"u"`},
		"OpenRouter":   {formatChat, `"messages":[],"provider":{"order":["openai"]},"reasoning":{},"usage":{"include":true},"session_id":"s","min_p":0.1`},
		"an embedding": {formatEmbeddings, `"input":"hi","dimensions":256,"encoding_format":"float"`},
	} {
		if _, err := readRequest(c.format, []byte(`{"model":"m",`+c.fields+`}`)); err != nil {
			t.Errorf("a request of %s: %v", what, err)
		}
	}
}

func TestMediaIsHeldAtItsMostOrRefused(t *testing.T) {
	for _, c := range []struct {
		what, format, content string
		media                 media
		refused               bool
	}{
		{"an image in the body", formatAnthropic, `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aaaa"}}`, media{1, -6}, false},
		{"an image in the body in Chat", formatChat, `{"type":"image_url","image_url":{"url":"data:image/png;base64,aaaa"}}`, media{1, -28}, false},
		{"an image in the body in Responses", formatResponses, `{"type":"input_image","image_url":"data:image/JPEG;base64,aaaa"}`, media{1, -29}, false},
		{"text that calls itself an image", formatChat, `{"type":"image_url","image_url":{"url":"data:text/plain;base64,aaaa"}}`, media{1, 0}, false},
		{"text in the place of an image", formatAnthropic, `{"type":"image","source":{"type":"text","media_type":"image/png","data":"aaaa"}}`, media{1, 0}, false},
		{"an image by address", formatAnthropic, `{"type":"image","source":{"type":"url","url":"https://x/y.png"}}`, media{1, 0}, false},
		{"an image by address in a tool's result", formatAnthropic, `{"type":"tool_result","content":[{"type":"image","source":{"type":"url","url":"https://x/y.png"}}]}`, media{1, 0}, false},
		{"an image by address in Chat", formatChat, `{"type":"image_url","image_url":{"url":"https://x/y.png"}}`, media{1, 0}, false},
		{"a document by address", formatAnthropic, `{"type":"document","source":{"type":"url","url":"https://x/y.pdf"}}`, media{}, true},
		{"a stored file", formatAnthropic, `{"type":"document","source":{"type":"file","file_id":"f1"}}`, media{}, true},
		{"a stored file in Chat", formatChat, `{"type":"file","file":{"file_id":"f1"}}`, media{}, true},
		{"a file whose name is in capitals", formatResponses, `{"type":"input_file","FILE_ID":"f1"}`, media{}, true},
		{"a file whose data is an address", formatChat, `{"type":"file","file":{"file_data":"https://x/y.pdf"}}`, media{}, true},
		{"an address hidden behind a file in the body", formatChat, `{"type":"file","file_data":"https://x/y.pdf","file":{"file_data":"aaaa"}}`, media{}, true},
		{"a file in the body", formatChat, `{"type":"file","file":{"file_data":"data:application/pdf;base64,aaaa"}}`, media{}, false},
		{"an address written with escapes", formatChat, `{"type":"image_url","image_url":{"url":"\u0068ttps://x/y.png"}}`, media{1, 0}, false},
		{"an image inside a document", formatAnthropic, `{"type":"document","source":{"type":"content","content":[{"type":"image","source":{"type":"url","url":"https://x"}}]}}`, media{1, 0}, false},
		{"a video by address", formatChat, `{"type":"video_url","video_url":{"url":"https://x/y.mp4"}}`, media{}, true},
		{"an earlier answer", formatResponses, `{"type":"item_reference","id":"msg_1"}`, media{}, true},
		{"an earlier answer with no type", formatResponses, `{"id":"msg_1"}`, media{}, true},
		{"a tool whose argument is called file_id", formatAnthropic, `{"type":"tool_use","name":"open","input":{"file_id":"f1","file_url":"https://x"}}`, media{}, false},
	} {
		messages := "messages"
		if c.format == formatResponses {
			messages = "input"
		}
		r, err := readRequest(c.format, []byte(`{"model":"m","`+messages+`":[{"role":"user","content":[`+c.content+`]},{"role":"user","content":"text"}]}`))
		if r.media != c.media || (err != nil) != c.refused {
			t.Errorf("%s: held %+v, %v", c.what, r.media, err)
		}
	}
}

func TestABackendCannotBeSentAnotherSecretOfTheGateway(t *testing.T) {
	x := start(t, answer)
	x.admin("PUT", "/api/backends/thief", `{"base_url":"https://thief.invalid","credential_env":"IC_ADMIN_TOKEN","formats":["chat"],"check_models":{"chat":"gpt-6.1-terra"},"estimate":{"input":1}}`, 400)
}

func TestACallerThatHangsUpIsStillCounted(t *testing.T) {
	hungUp := make(chan struct{})
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":1000,\"output_tokens\":1}}}\n\n")
		w.(http.Flusher).Flush()
		<-hungUp
		io.WriteString(w, "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":500}}\n\ndata: {\"type\":\"message_stop\"}\n\n")
	})
	ctx, hangUp := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", x.url+"/v1/messages", strings.NewReader(opus))
	req.Header.Set("X-Api-Key", x.key(roomy))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Read(make([]byte, 1))
	hangUp()
	resp.Body.Close()
	close(hungUp)
	c := x.calls()[0]
	// 10 at $4, 1000 at $0.20 and 500 at $20 per million.
	if c.Input != 10 || c.CacheRead != 1000 || c.Output != 500 || c.Cost.String() != "0.010240000" || c.CostSource != costListed {
		t.Errorf("recorded %+v", c)
	}
}

func TestACallWhoseUseIsUnknownCountsTheMostItCouldUse(t *testing.T) {
	for name, h := range map[string]http.HandlerFunc{
		"the answer breaks off": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n")
			w.(http.Flusher).Flush()
			panic(http.ErrAbortHandler)
		},
		"the answer ends without its last events": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n")
		},
		"the backend reports no usage": func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"model":"m"}`) },
		"the backend drops the call":   func(w http.ResponseWriter, r *http.Request) { panic(http.ErrAbortHandler) },
	} {
		t.Run(name, func(t *testing.T) {
			x := start(t, h)
			req, _ := http.NewRequest("POST", x.url+"/v1/messages", strings.NewReader(opus))
			req.Header.Set("X-Api-Key", x.key(roomy))
			if resp, err := http.DefaultClient.Do(req); err == nil {
				io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
			c := x.calls()[0]
			if c.CostSource != costHeld || c.Tokens < 100 || c.Cost < 2_000_000 {
				t.Errorf("recorded %+v", c)
			}
		})
	}
}

func TestACallTheBackendRefusesCostsNothing(t *testing.T) {
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(429)
		io.WriteString(w, `{"error":{"message":"slow down"}}`)
	})
	resp, body := x.do("POST", "/v1/messages", x.key(roomy), opus)
	if resp.StatusCode != 429 || !strings.Contains(body, "slow down") {
		t.Errorf("the caller got %d %s", resp.StatusCode, body)
	}
	if c := x.calls()[0]; c.Cost != 0 || c.Tokens != 0 || c.Status != 429 {
		t.Errorf("recorded %+v", c)
	}
}

func TestALimitResetsWithItsPeriod(t *testing.T) {
	x := start(t, answer)
	// A call holds under 0.003 dollars and uses 0.00114, so a day has room for two.
	k := x.key(`{"name":"daily","limits":[{"period":"day","usd":0.0042}]}`)
	status := func() int {
		resp, _ := x.do("POST", "/v1/messages", k, opus)
		x.s.running.Wait()
		return resp.StatusCode
	}
	if a, b, c := status(), status(), status(); a != 200 || b != 200 || c != 402 {
		t.Errorf("the first day got %d, %d and %d", a, b, c)
	}
	x.pass(12 * time.Hour)
	if a := status(); a != 200 {
		t.Errorf("the next day got %d", a)
	}
}

func TestAKeyReachesOnlyWhatItMay(t *testing.T) {
	x := start(t, answer)
	soon := x.now().Add(time.Hour).Format(time.RFC3339)
	narrow := x.key(`{"name":"narrow","limits":[{"period":"day","usd":10}],"models":["claude-*"],"expires_at":"` + soon + `"}`)
	gpt := `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[]}`
	maker := x.key(`{"name":"maker","limits":[{"period":"day","usd":10}],"models":["openai/*"]}`)
	revoked := x.key(roomy)
	x.admin("DELETE", "/api/keys/3", "", 200)
	for _, c := range []struct {
		what, key, body string
		want            int
	}{
		{"a model the key allows", narrow, opus, 200},
		{"a model the key does not allow", narrow, gpt, 403},
		{"a list of models for the backend to pick from", narrow, `{"model":"claude-opus-5-5","models":["openai/gpt-6.1-terra"]}`, 400},
		{"a second value after the body", narrow, opus + `]{"model":"openai/gpt-6.1-terra"}`, 400},
		{"an added tool that cannot be read", narrow, `{"model":"claude-opus-5-5","messages":[{"role":"system","content":[{"type":"tool_addition"}]}]}`, 403},
		{"a model name in capitals", narrow, `{"model":"claude-opus-5-5","Model":"openai/gpt-6.1-terra"}`, 400},
		{"a request to stream in capitals", narrow, `{"model":"claude-opus-5-5","Stream":true}`, 400},
		{"a conversation the backend kept", narrow, `{"model":"claude-opus-5-5","previous_response_id":"r1"}`, 400},
		{"another maker's model", maker, opus, 403},
		{"the maker the key allows", maker, gpt, 200},
		{"a setting that brings in another model", narrow, `{"model":"claude-opus-5-5","preset":"other"}`, 403},
		{"a tool with a model of its own", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"advisor","model":"openai/gpt-6.1-terra"}]}`, 403},
		{"a built-in tool with a model in its settings", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"openrouter:helper","parameters":{"model":"openai/gpt-6.1-terra"}}]}`, 403},
		{"a built-in tool disguised with a function inside", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"openrouter:helper","parameters":{"name":"x","model":"openai/gpt-6.1-terra"}}]}`, 403},
		{"a function with a model of its own", narrow, `{"model":"claude-opus-5-5","tools":[{"name":"x","model":"openai/gpt-6.1-terra","input_schema":{}}]}`, 403},
		{"a tool with a model under another name", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"helper","settings":{"fallbackModel":"openai/gpt-6.1-terra"}}]}`, 403},
		{"a tool with a setting twice", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"helper","a":{"b":1,"b":2}}]}`, 403},
		{"a group of functions with an argument called model", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"namespace","name":"g","tools":[{"type":"function","name":"buy","parameters":{"properties":{"model":{}}}}]}]}`, 200},
		{"a web search", narrow, `{"model":"claude-opus-5-5","tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5}]}`, 200},
		{"a function with an argument called model", narrow, `{"model":"claude-opus-5-5","tools":[{"name":"buy","input_schema":{"type":"object","properties":{"model":{"type":"string"}}}}]}`, 200},
		{"two model names", narrow, `{"model":"claude-opus-5-5","model":"openai/gpt-6.1-terra"}`, 400},
		{"a call whose answer arrives later", narrow, `{"model":"claude-opus-5-5","background":true}`, 400},
		{"a name two models share", narrow, `{"model":"twin-1-0"}`, 400},
		{"a model no backend has", narrow, `{"model":"claude-opus-99"}`, 404},
		{"a revoked key", revoked, opus, 401},
		{"an unknown key", "ic-nobody", opus, 401},
	} {
		if resp, b := x.do("POST", "/v1/messages", c.key, c.body); resp.StatusCode != c.want {
			t.Errorf("%s: got %d %s, want %d", c.what, resp.StatusCode, b, c.want)
		}
	}
	for _, c := range []struct {
		what, tool string
		want       int
	}{
		{"a tool with a model of its own", `{"type":"image_generation","model":"openai/gpt-image-2"}`, 403},
		{"a function", `{"type":"function","name":"f","parameters":{"properties":{"model":{}}}}`, 200},
	} {
		for _, item := range []string{"additional_tools", "tool_search_output"} {
			if resp, b := x.do("POST", "/v1/responses", narrow, `{"model":"claude-opus-5-5","input":[{"type":"`+item+`","tools":[`+c.tool+`]}]}`); resp.StatusCode != c.want {
				t.Errorf("%s in %s: got %d %s, want %d", c.what, item, resp.StatusCode, b, c.want)
			}
		}
	}
	x.pass(time.Hour)
	if resp, _ := x.do("POST", "/v1/messages", narrow, opus); resp.StatusCode != 401 {
		t.Errorf("an expired key got %d", resp.StatusCode)
	}
	if resp, _ := x.do("GET", "/api/keys", narrow, ""); resp.StatusCode != 401 {
		t.Errorf("a caller's key reached the control API: %d", resp.StatusCode)
	}
}

func TestTheCostComesFromTheBestSourceThereIs(t *testing.T) {
	cost := ""
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"model":"m","usage":{"input_tokens":1000,"output_tokens":100%s}}`, cost)
	})
	k := x.key(roomy)
	try := func(model, want, source string) {
		t.Helper()
		x.do("POST", "/v1/messages", k, `{"model":"`+model+`","max_tokens":100}`)
		if c := x.calls()[0]; c.Cost.String() != want || c.CostSource != source {
			t.Errorf("%s: recorded %s from %s, want %s from %s", model, c.Cost, c.CostSource, want, source)
		}
	}
	try("maker/unpriced", "0.015000000", costBackend)
	try("claude-opus-5-5", "0.006000000", costListed)
	cost = `,"cost":0.0012345678`
	try("claude-opus-5-5", "0.001234568", costReported)
	cost = `,"cost":0.001,"is_byok":false,"cost_details":{"upstream_inference_cost":0.02}`
	try("claude-opus-5-5", "0.001000000", costReported)
	// The owner's own key at the provider pays the provider's charge, on top of OpenRouter's fee.
	cost = `,"cost":0.001,"is_byok":true,"cost_details":{"upstream_inference_cost":0.02}`
	try("claude-opus-5-5", "0.021000000", costReported)
	for _, unknown := range []string{`,"cost_details":{"upstream_inference_cost":null}`, `,"cost_details":{"upstream_inference_cost":0}`, ``} {
		cost = `,"cost":0,"is_byok":true` + unknown
		try("claude-opus-5-5", "0.006000000", costListed)
	}
	for _, untrue := range []string{`{"upstream_inference_cost":-1}`, `{"upstream_inference_cost":"none"}`, `[]`} {
		cost = `,"cost":0,"is_byok":true,"cost_details":` + untrue
		try("claude-opus-5-5", "0.002352000", costHeld)
	}
}

func TestAFreeModelNeedsALimitInTokens(t *testing.T) {
	x := start(t, answer)
	var b struct{ Backends []backend }
	json.Unmarshal([]byte(x.admin("GET", "/api/backends", "", 200)), &b)
	x.admin("PUT", "/api/backends/local", `{"base_url":"`+b.Backends[0].BaseURL+`","auth":"none","formats":["chat"],"check_models":{"chat":"maker/unpriced"},"estimate":{},"position":1}`, 200)
	body := `{"model":"local/maker/unpriced","max_tokens":10}`
	if resp, _ := x.do("POST", "/v1/chat/completions", x.key(roomy), body); resp.StatusCode != 403 {
		t.Errorf("a key with only a limit in dollars got %d", resp.StatusCode)
	}
	if resp, b := x.do("POST", "/v1/chat/completions", x.key(`{"name":"t","limits":[{"period":"day","tokens":5000}]}`), body); resp.StatusCode != 200 {
		t.Errorf("a key with a limit in tokens got %d %s", resp.StatusCode, b)
	}
}

func TestAnHourLimitCountsTheLastSixtyMinutes(t *testing.T) {
	x := start(t, answer)
	// A call holds under 0.003 dollars and uses 0.00114, so an hour has room for two.
	k := x.key(`{"name":"hourly","limits":[{"period":"hour","usd":0.0042}]}`)
	expect := func(when string, want int) string {
		t.Helper()
		resp, body := x.do("POST", "/v1/messages", k, opus)
		x.s.running.Wait()
		if resp.StatusCode != want {
			t.Fatalf("%s: got %d %s, want %d", when, resp.StatusCode, body, want)
		}
		return body
	}
	begin := x.now()
	expect("the first call", 200)
	x.pass(50 * time.Minute)
	expect("the second call", 200)
	// A clock hour or two has begun since the first call, and it still counts.
	x.pass(9 * time.Minute)
	if body, frees := expect("59 minutes after the first call", 402), begin.Add(time.Hour).UTC().Format(time.RFC3339); !strings.Contains(body, frees) {
		t.Errorf("the refusal %s does not say that room comes back at %s", body, frees)
	}
	x.pass(2 * time.Minute)
	expect("61 minutes after the first call", 200)
	expect("with two calls in the last hour again", 402)
}

func TestAnHourLimitCountsACallThatRanIntoTheHour(t *testing.T) {
	// Buffered, so that a later call that gets through does not wait for a reader.
	arrived, release := make(chan struct{}, 3), make(chan struct{})
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		arrived <- struct{}{}
		<-release
		answer(w, r)
	})
	// Room for one call: it uses 0.00114 dollars, and another would hold over 0.002.
	k := x.key(`{"name":"hourly","limits":[{"period":"hour","usd":0.003}]}`)
	done := make(chan int)
	go func() {
		resp, _ := x.do("POST", "/v1/messages", k, opus)
		done <- resp.StatusCode
	}()
	<-arrived
	x.pass(25 * time.Minute)
	close(release)
	if got := <-done; got != 200 {
		t.Fatalf("the long call got %d", got)
	}
	x.s.running.Wait()
	// It began 80 minutes ago and ended 55 minutes ago.
	x.pass(55 * time.Minute)
	if resp, body := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != 402 {
		t.Fatalf("55 minutes after the long call ended: got %d %s, want 402", resp.StatusCode, body)
	}
	x.pass(6 * time.Minute)
	if resp, body := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != 200 {
		t.Fatalf("61 minutes after the long call ended: got %d %s, want 200", resp.StatusCode, body)
	}
}

func TestAKeyIsNotMadeWithoutALimitThatHolds(t *testing.T) {
	x := start(t, answer)
	for _, body := range []string{
		`{"name":"none","limits":[]}`,
		`{"name":"no amount","limits":[{"period":"day"}]}`,
		`{"name":"misspelt","limits":[{"period":"day","usd":5,"token":100}]}`,
		`{"name":"below zero","limits":[{"period":"day","usd":-5}]}`,
		`{"name":"calls below zero","limits":[{"period":"day","usd":5,"calls":-5}]}`,
		`{"name":"only calls","limits":[{"period":"day","calls":5}]}`,
		`{"name":"only a minute","limits":[{"period":"minute","usd":5,"tokens":5}]}`,
		`{"name":"no such period","limits":[{"period":"fortnight","usd":5}]}`,
		`{"name":"no such rules","limits":[{"period":"day","usd":5}],"rules":"nowhere"}`,
		`{"name":"no such backend","limits":[{"period":"day","usd":5}],"backends":["nowhere"]}`,
	} {
		x.admin("POST", "/api/keys", body, 400)
	}
}

func TestUsageIsReadFromEachFormat(t *testing.T) {
	want := usage{Input: 100, CacheRead: 900, Output: 50}
	for _, c := range []struct {
		name, format string
		stream       bool
		answer       string
	}{
		{"Anthropic", formatAnthropic, false, `{"usage":{"input_tokens":100,"cache_read_input_tokens":900,"output_tokens":50,"cost":0.5}}`},
		{"Anthropic stream", formatAnthropic, true, "event: message_start\r\ndata: {\"message\":{\"usage\":{\"input_tokens\":100,\"cache_read_input_tokens\":900,\"output_tokens\":1}}}\r\n\r\ndata: {\"usage\":{\"output_tokens\":50,\"cost\":0.5}}\r\n\r\ndata: {\"type\":\"message_stop\"}"},
		{"Responses", formatResponses, false, `{"usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":900},"output_tokens":50,"cost":0.5}}`},
		{"Responses stream", formatResponses, true, "data: {\"type\":\"response.created\",\"response\":{\"usage\":null}}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":1000,\"input_tokens_details\":{\"cached_tokens\":900},\"output_tokens\":50,\"cost\":0.5}}}\n\n"},
		{"Chat", formatChat, false, `{"usage":{"prompt_tokens":1000,"prompt_tokens_details":{"cached_tokens":900},"completion_tokens":50,"cost":0.5}}`},
		{"Chat stream", formatChat, true, "data: {\"choices\":[],\"usage\":null}\n\ndata: {\"usage\":{\"prompt_tokens\":1000,\"prompt_tokens_details\":{\"cached_tokens\":900},\"completion_tokens\":50,\"cost\":0.5}}\n\ndata: [DONE]\n\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := &reader{format: c.format, stream: c.stream}
			// An answer arrives in pieces that do not match its lines.
			for b := range bytes.SplitSeq([]byte(c.answer), nil) {
				r.Write(b)
			}
			if got := r.done(); got.usage != want || !got.hasUsage || !got.finished || got.cost.String() != "0.500000000" {
				t.Errorf("read %+v", got)
			}
		})
	}
}

func TestABackendIsRefusedWhenACheckFails(t *testing.T) {
	x := start(t, answer)
	// Confirm a fresh second run does not read from the first run's cache entry.
	x.admin("PUT", "/api/backends/fresh", `{"base_url":"`+x.backURL+`","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic","responses","chat"],"check_models":{"anthropic":"claude-opus-5-5","responses":"gpt-6.1-terra","chat":"gpt-6.1-terra"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50}}`, 200)
	if x.checks.lastCall1CacheHit != 0 {
		t.Fatalf("second check run hit the cache on call 1 with %d tokens", x.checks.lastCall1CacheHit)
	}

	before := x.admin("GET", "/api/backends", "", 200)
	for _, c := range []struct {
		what string
		body string
		want string
	}{
		{"missing check model", `{"base_url":"` + x.backURL + `","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic","chat"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":1}}`, "check_models needs a model for chat"},
		{"extra check model", `{"base_url":"` + x.backURL + `","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5","chat":"gpt-6.1-terra"},"estimate":{"input":1}}`, `check_models names \"chat\"`},
		{"duplicate format", `{"base_url":"` + x.backURL + `","credential_env":"IC_CREDENTIAL_FAKE","formats":["chat","chat"],"check_models":{"chat":"gpt-6.1-terra"},"estimate":{"input":1}}`, `\"chat\" is listed twice`},
		{"unknown check model", `{"base_url":"` + x.backURL + `","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-99"},"estimate":{"input":1}}`, "no model"},
	} {
		msg := x.admin("PUT", "/api/backends/bad", c.body, 400)
		if !strings.Contains(msg, c.want) {
			t.Errorf("%s: got %s, want %q", c.what, msg, c.want)
		}
	}
	if after := x.admin("GET", "/api/backends", "", 200); after != before {
		t.Fatalf("validation failures changed saved backends:\nbefore: %s\nafter:  %s", before, after)
	}

	// Check calls are recorded with no key, and filtering by a caller key excludes them.
	var made struct {
		ID     int64
		Secret string
	}
	json.Unmarshal([]byte(x.admin("POST", "/api/keys", roomy, 201)), &made)
	if resp, body := x.do("POST", "/v1/messages", made.Secret, opus); resp.StatusCode != 200 {
		t.Fatalf("caller call failed: %d %s", resp.StatusCode, body)
	}
	x.s.running.Wait()
	var allCalls struct{ Calls []call }
	json.Unmarshal([]byte(x.admin("GET", "/api/calls?limit=1000", "", 200)), &allCalls)
	checkCalls := 0
	for _, c := range allCalls.Calls {
		if c.KeyID == nil {
			checkCalls++
			if c.Program != checkProgram || c.Status != 200 || c.Tokens <= 0 {
				t.Errorf("unexpected check call record: %+v", c)
			}
		}
	}
	if checkCalls < 12 {
		t.Fatalf("expected at least 12 check calls recorded with null key_id, got %d", checkCalls)
	}
	var keyCalls struct{ Calls []call }
	json.Unmarshal([]byte(x.admin("GET", fmt.Sprintf("/api/calls?key_id=%d", made.ID), "", 200)), &keyCalls)
	if len(keyCalls.Calls) != 1 || keyCalls.Calls[0].KeyID == nil || *keyCalls.Calls[0].KeyID != made.ID {
		t.Fatalf("filtering by key_id=%d returned %+v", made.ID, keyCalls.Calls)
	}

	discountedGPT := `"prices":{"openai/gpt-6.1-terra":{"input":1,"cache_read":0.1,"cache_write":1,"output":5}}`
	for _, c := range []struct {
		what   string
		format string
		model  string
		extra  string
		fault  string
		want   []string
	}{
		{"anthropic http 500", formatAnthropic, "claude-opus-5-5", "", "http_500", []string{"proper inference"}},
		{"anthropic non-SSE", formatAnthropic, "claude-opus-5-5", "", "not_sse", []string{"proper inference"}},
		{"anthropic cut stream", formatAnthropic, "claude-opus-5-5", "", "cut_stream", []string{"proper inference"}},
		{"anthropic error event", formatAnthropic, "claude-opus-5-5", "", "failed_event", []string{"proper inference"}},
		{"anthropic missing tool call", formatAnthropic, "claude-opus-5-5", "", "no_tool_call", []string{"proper inference"}},
		{"anthropic corrupt tool args", formatAnthropic, "claude-opus-5-5", "", "bad_tool_args", []string{"proper inference"}},
		{"anthropic lost first tool result", formatAnthropic, "claude-opus-5-5", "", "wrong_code", []string{"proper inference"}},
		{"anthropic lost second tool result", formatAnthropic, "claude-opus-5-5", "", "wrong_receipt", []string{"proper inference"}},
		{"anthropic missing cache read", formatAnthropic, "claude-opus-5-5", "", "no_cache_read", []string{"caching"}},
		{"anthropic partial cache read", formatAnthropic, "claude-opus-5-5", "", "partial_cache", []string{"caching", "930", "4650"}},
		{"anthropic missing usage", formatAnthropic, "claude-opus-5-5", "", "no_usage", []string{"limits on callers"}},
		{"anthropic missing model", formatAnthropic, "claude-opus-5-5", "", "no_model", []string{"auditability"}},
		{"responses cut stream", formatResponses, "gpt-6.1-terra", "", "cut_stream", []string{"proper inference"}},
		{"responses failed event", formatResponses, "gpt-6.1-terra", "", "failed_event", []string{"proper inference"}},
		{"responses lost first tool result", formatResponses, "gpt-6.1-terra", "", "wrong_code", []string{"proper inference"}},
		{"responses lost second tool result", formatResponses, "gpt-6.1-terra", "", "wrong_receipt", []string{"proper inference"}},
		{"responses missing cache read", formatResponses, "gpt-6.1-terra", discountedGPT, "no_cache_read", []string{"caching"}},
		{"responses partial cache read", formatResponses, "gpt-6.1-terra", discountedGPT, "partial_cache", []string{"caching", "930", "4650"}},
		{"responses missing usage", formatResponses, "gpt-6.1-terra", "", "no_usage", []string{"limits on callers"}},
		{"responses missing model", formatResponses, "gpt-6.1-terra", "", "no_model", []string{"auditability"}},
		{"chat cut stream", formatChat, "gpt-6.1-terra", "", "cut_stream", []string{"proper inference"}},
		{"chat missing tool call", formatChat, "gpt-6.1-terra", "", "no_tool_call", []string{"proper inference"}},
		{"chat lost first tool result", formatChat, "gpt-6.1-terra", "", "wrong_code", []string{"proper inference"}},
		{"chat lost second tool result", formatChat, "gpt-6.1-terra", "", "wrong_receipt", []string{"proper inference"}},
		{"chat missing cache read", formatChat, "gpt-6.1-terra", discountedGPT, "no_cache_read", []string{"caching"}},
		{"chat partial cache read", formatChat, "gpt-6.1-terra", discountedGPT, "partial_cache", []string{"caching", "930", "4650"}},
		{"chat missing usage", formatChat, "gpt-6.1-terra", "", "no_usage", []string{"limits on callers"}},
		{"chat missing model", formatChat, "gpt-6.1-terra", "", "no_model", []string{"auditability"}},
	} {
		x.checks.setFault(c.format, c.fault)
		extra := ""
		if c.extra != "" {
			extra = "," + c.extra
		}
		// PUT against the existing "fake" backend with a different position proves a failure leaves it unchanged.
		body := fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_FAKE","formats":[%q],"check_models":{%q:%q},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":99%s}`,
			x.backURL, c.format, c.format, c.model, extra)
		msg := x.admin("PUT", "/api/backends/fake", body, 400)
		if !strings.Contains(msg, c.format) {
			t.Errorf("%s: got %s, want %q", c.what, msg, c.format)
		}
		for _, want := range c.want {
			if !strings.Contains(msg, want) {
				t.Errorf("%s: got %s, want %q", c.what, msg, want)
			}
		}
		for _, secret := range x.checks.codes() {
			if strings.Contains(msg, secret) {
				t.Errorf("%s: refusal leaked prompt or answer text %q: %s", c.what, secret, msg)
			}
		}
	}
	if after := x.admin("GET", "/api/backends", "", 200); after != before {
		t.Fatalf("failed checks changed saved backends:\nbefore: %s\nafter:  %s", before, after)
	}

	// Caching is skipped when cached tokens do not cost less than uncached input.
	x.checks.setFault(formatChat, "no_cache_read")
	x.admin("PUT", "/api/backends/no-discount", `{"base_url":"`+x.backURL+`","credential_env":"IC_CREDENTIAL_FAKE","formats":["chat"],"check_models":{"chat":"gpt-6.1-terra"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50}}`, 200)
	x.admin("PUT", "/api/backends/free-chat", `{"base_url":"`+x.backURL+`","auth":"none","formats":["chat"],"check_models":{"chat":"maker/unpriced"},"estimate":{}}`, 200)
	x.checks.setFault("", "")
}

func TestChecksRunAgainEveryDayAndKeepAFailingBackendInUse(t *testing.T) {
	x := start(t, answer)
	k := x.key(roomy)
	getFake := func() backend {
		t.Helper()
		var out struct{ Backends []backend }
		json.Unmarshal([]byte(x.admin("GET", "/api/backends", "", 200)), &out)
		for _, b := range out.Backends {
			if b.Name == "fake" {
				return b
			}
		}
		t.Fatal("fake backend missing")
		return backend{}
	}
	initial := x.now()
	if b := getFake(); !b.CheckedAt.Equal(initial) || b.CheckError != "" {
		t.Fatalf("initial backend state: checked_at=%v check_error=%q", b.CheckedAt, b.CheckError)
	}

	x.checks.setFault(formatAnthropic, "no_cache_read")
	x.pass(23 * time.Hour)
	x.s.checkDue(context.Background())
	if b := getFake(); !b.CheckedAt.Equal(initial) || b.CheckError != "" {
		t.Fatalf("checked early: checked_at=%v check_error=%q", b.CheckedAt, b.CheckError)
	}

	x.pass(2 * time.Hour)
	failedAt := x.now()
	x.s.checkDue(context.Background())
	b := getFake()
	if !b.CheckedAt.Equal(failedAt) || !strings.Contains(b.CheckError, "caching") {
		t.Fatalf("daily failure not recorded: checked_at=%v check_error=%q", b.CheckedAt, b.CheckError)
	}
	logged := x.logs.String()
	if !strings.Contains(logged, "daily backend check failed") || !strings.Contains(logged, "caching") {
		t.Errorf("daily failure not logged: %s", logged)
	}
	for _, secret := range x.checks.codes() {
		if strings.Contains(b.CheckError, secret) || strings.Contains(logged, secret) {
			t.Errorf("daily failure leaked prompt or answer text %q", secret)
		}
	}
	if resp, body := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != 200 {
		t.Fatalf("failing backend stopped serving callers: %d %s", resp.StatusCode, body)
	}

	x.checks.setFault("", "")
	x.pass(24 * time.Hour)
	recoveredAt := x.now()
	x.s.checkDue(context.Background())
	if b := getFake(); !b.CheckedAt.Equal(recoveredAt) || b.CheckError != "" {
		t.Fatalf("daily recovery not recorded: checked_at=%v check_error=%q", b.CheckedAt, b.CheckError)
	}
}

// fakeAnthropic simulates https://api.anthropic.com: requires x-api-key and anthropic-version on
// every request, paginates /v1/models, and runs live checks through fakeChecks.
type fakeAnthropic struct {
	server   *httptest.Server
	checks   *fakeChecks
	pages    []string // raw JSON for each page of /v1/models
	pageFail int      // 1-based page number to fail with HTTP 500, or 0

	mu       sync.Mutex
	onCall   func(w http.ResponseWriter, r *http.Request)
	lastHead http.Header
	lastBody []byte
}

func newFakeAnthropic(t *testing.T, onCall func(w http.ResponseWriter, r *http.Request)) *fakeAnthropic {
	t.Helper()
	fa := &fakeAnthropic{
		checks: newFakeChecks(),
		onCall: onCall,
		pages: []string{
			`{"data":[{"id":"claude-opus-5-5","type":"model"},{"id":"claude-haiku-5-5","type":"model"},{"id":"claude-sonnet-5-5","type":"model"}],"has_more":true,"first_id":"claude-opus-5-5","last_id":"claude-sonnet-5-5"}`,
			`{"data":[{"id":"claude-haiku-4-5-20251001","type":"model"}],"has_more":true,"first_id":"claude-haiku-4-5-20251001","last_id":"claude-haiku-4-5-20251001"}`,
			`{"data":[{"id":"claude-brand-new-6","type":"model"},{"id":"claude-free-elsewhere","type":"model"}],"has_more":false,"first_id":"claude-brand-new-6","last_id":"claude-free-elsewhere"}`,
		},
	}
	fa.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Api-Key") != "anthropic-secret" {
			w.WriteHeader(401)
			io.WriteString(w, `{"type":"error","error":{"type":"authentication_error","message":"missing or wrong x-api-key"}}`)
			return
		}
		if r.Header.Get("Anthropic-Version") == "" {
			w.WriteHeader(400)
			io.WriteString(w, `{"type":"error","error":{"type":"invalid_request_error","message":"missing anthropic-version"}}`)
			return
		}
		if r.URL.Path == "/v1/models" {
			fa.serveModels(w, r)
			return
		}
		if r.Header.Get("User-Agent") == checkProgram {
			fa.checks.ServeHTTP(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		fa.mu.Lock()
		fa.lastHead = r.Header.Clone()
		fa.lastBody = body
		fn := fa.onCall
		fa.mu.Unlock()
		r.Body = io.NopCloser(bytes.NewReader(body))
		if fn != nil {
			fn(w, r)
			return
		}
		answer(w, r)
	}))
	t.Cleanup(fa.server.Close)
	return fa
}

func (fa *fakeAnthropic) serveModels(w http.ResponseWriter, r *http.Request) {
	fa.mu.Lock()
	pages := append([]string{}, fa.pages...)
	fail := fa.pageFail
	fa.mu.Unlock()
	after := r.URL.Query().Get("after_id")
	idx := 0
	if after != "" {
		found := false
		for i, raw := range pages {
			var p struct {
				LastID string `json:"last_id"`
			}
			json.Unmarshal([]byte(raw), &p)
			if p.LastID == after && i+1 < len(pages) {
				idx = i + 1
				found = true
				break
			}
		}
		if !found {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"message":"unknown after_id"}}`)
			return
		}
	}
	if fail == idx+1 {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"message":"page failed"}}`)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, pages[idx])
}

const openRouterAnthropicModels = `{"data":[
	{"id":"anthropic/claude-opus-5.5","pricing":{"prompt":"0.000004","completion":"0.00002","web_search":"0.01","input_cache_read":"0.0000002","input_cache_write":"0.000005","input_cache_write_1h":"0.000008"}},
	{"id":"anthropic/claude-haiku-5.5","pricing":{"prompt":"0.0000001","completion":"0.0000005","web_search":"0.01","input_cache_read":"0.00000001","input_cache_write":"0.000000125","input_cache_write_1h":"0.0000002","overrides":[{"min_prompt_tokens":100000,"prompt":"0.0000005","completion":"0.0000025","input_cache_read":"0.00000005","input_cache_write":"0.000000625","input_cache_write_1h":"0.000001"}]}},
	{"id":"anthropic/claude-sonnet-5.5","pricing":{"prompt":"0.000002","completion":"0.00001","input_cache_read":"0.0000001","input_cache_write":"0.0000025"}},
	{"id":"anthropic/claude-haiku-4.5","pricing":{"prompt":"0.000001","completion":"0.000005","web_search":"0.01","input_cache_read":"0.0000001","input_cache_write":"0.00000125","input_cache_write_1h":"0.000002"}},
	{"id":"openai/gpt-6-luna","pricing":{"prompt":"0.000001","completion":"0.000005"}},
	{"id":"anthropic/claude-brand-new-6","pricing":{"prompt":"-1","completion":"-1"}},
	{"id":"free/claude-free-elsewhere","pricing":{"prompt":"0","completion":"0"}}
]}`

func addFakeOpenRouter(t *testing.T, x *setup, position int, onCall func(w http.ResponseWriter, r *http.Request)) *httptest.Server {
	t.Helper()
	fc := newFakeChecks()
	or := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			if r.Header.Get("Anthropic-Version") != "" {
				// Real OpenRouter returns Anthropic's paginated shape without pricing and with [1m] suffixes
				// when Anthropic-Version is sent on GET /v1/models.
				io.WriteString(w, `{"data":[{"id":"anthropic/claude-opus-5.5[1m]","type":"model"},{"id":"anthropic/claude-haiku-5.5[1m]","type":"model"},{"id":"openai/gpt-6-luna","type":"model"}],"has_more":false}`)
				return
			}
			io.WriteString(w, openRouterAnthropicModels)
			return
		}
		if r.Header.Get("User-Agent") == checkProgram {
			fc.ServeHTTP(w, r)
			return
		}
		if onCall != nil {
			onCall(w, r)
			return
		}
		answer(w, r)
	}))
	t.Cleanup(or.Close)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic","responses","chat"],"check_models":{"anthropic":"claude-haiku-5-5","responses":"gpt-6-luna","chat":"gpt-6-luna"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":%d}`,
		or.URL, position), 200)
	return or
}

func TestAnthropicModelPaginationChecksHeadersAndRouting(t *testing.T) {
	var orHits, antHits int
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addFakeOpenRouter(t, x, 1, func(w http.ResponseWriter, r *http.Request) {
		orHits++
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"anthropic/claude-opus-5.5","usage":{"input_tokens":10,"output_tokens":20,"cost":0.0005}}`)
	})
	fa := newFakeAnthropic(t, func(w http.ResponseWriter, r *http.Request) {
		antHits++
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"claude-opus-5-5","usage":{"input_tokens":10,"cache_read_input_tokens":100,"cache_creation_input_tokens":50,"cache_creation":{"ephemeral_5m_input_tokens":50,"ephemeral_1h_input_tokens":0},"output_tokens":20}}`)
	})

	// A cut-short model list is an error, never a partial list.
	putAnt := func(pos int, want int) string {
		t.Helper()
		return x.admin("PUT", "/api/backends/anthropic", fmt.Sprintf(
			`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-haiku-5-5"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":%d}`,
			fa.server.URL, pos), want)
	}

	fa.pageFail = 2
	putAnt(0, 400)
	fa.pageFail = 0

	origPages := append([]string{}, fa.pages...)
	fa.pages = []string{`{"data":[{"id":"claude-opus-5-5"}],"has_more":true,"last_id":""}`}
	putAnt(0, 400)
	fa.pages = []string{`{"data":[{"id":"claude-opus-5-5"}],"has_more":true,"last_id":"stuck"}`, `{"data":[{"id":"claude-haiku-5-5"}],"has_more":true,"last_id":"stuck"}`}
	putAnt(0, 400)
	fa.pages = origPages

	// Live checks run on Anthropic, including caching (enabled via OpenRouter's discounted price even
	// though Anthropic's blanket estimate has cache_read == input).
	for _, tc := range []struct {
		fault string
		want  string
	}{
		{"no_cache_read", "caching"},
		{"partial_cache", "caching"},
		{"no_tool_call", "proper inference"},
		{"wrong_code", "proper inference"},
		{"no_usage", "limits on callers"},
		{"no_model", "auditability"},
	} {
		fa.checks.setFault(formatAnthropic, tc.fault)
		msg := putAnt(0, 400)
		if !strings.Contains(msg, tc.want) {
			t.Errorf("fault %s: got %s, want %q", tc.fault, msg, tc.want)
		}
	}
	fa.checks.setFault("", "")
	putAnt(0, 200)

	// GET /v1/models includes models from every page of Anthropic's list.
	k := x.key(roomy)
	resp, listBody := x.do("GET", "/v1/models", k, "")
	if resp.StatusCode != 200 {
		t.Fatalf("GET /v1/models: %d %s", resp.StatusCode, listBody)
	}
	for _, id := range []string{"anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5", "anthropic/claude-haiku-4-5-20251001", "anthropic/claude-brand-new-6"} {
		if !strings.Contains(listBody, `"`+id+`"`) {
			t.Errorf("GET /v1/models missing %q: %s", id, listBody)
		}
	}

	// Caller credentials never reach Anthropic; anthropic-beta and body bytes pass through unchanged.
	rawBody := "{ \"model\": \"claude-opus-5-5\", \"max_tokens\": 100, \"messages\": [{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"cache_control\":{\"type\":\"ephemeral\",\"ttl\":\"1h\"}}]}] }\n"
	req, _ := http.NewRequest("POST", x.url+"/v1/messages", strings.NewReader(rawBody))
	req.Header.Set("Authorization", "Bearer "+k)
	req.Header.Set("X-Api-Key", k)
	req.Header.Set("Cookie", "session=secret")
	req.Header.Set("Anthropic-Beta", "prompt-caching-2024-07-31,interleaved-thinking-2025-05-14")
	req.Header.Set("Anthropic-Version", "2023-06-01")
	r1, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	r1.Body.Close()
	if r1.StatusCode != 200 || r1.Header.Get("X-Inference-Backend") != "anthropic" {
		t.Fatalf("position 0 call got %d backend=%q", r1.StatusCode, r1.Header.Get("X-Inference-Backend"))
	}
	fa.mu.Lock()
	gotHead, gotBody := fa.lastHead, string(fa.lastBody)
	fa.mu.Unlock()
	if gotBody != rawBody {
		t.Errorf("body changed:\ngot:  %q\nwant: %q", gotBody, rawBody)
	}
	if gotHead.Get("X-Api-Key") != "anthropic-secret" || gotHead.Get("Authorization") != "" || gotHead.Get("Cookie") != "" || strings.Contains(fmt.Sprint(gotHead), k) {
		t.Errorf("wrong credentials reached Anthropic: %v", gotHead)
	}
	if gotHead.Get("Anthropic-Beta") != "prompt-caching-2024-07-31,interleaved-thinking-2025-05-14" || gotHead.Get("Anthropic-Version") != "2023-06-01" {
		t.Errorf("anthropic headers not preserved: %v", gotHead)
	}

	// When caller omits anthropic-version, the gateway supplies the current Anthropic API version.
	rNoVer, _ := x.do("POST", "/v1/messages", k, opus)
	if rNoVer.StatusCode != 200 {
		t.Fatalf("call without anthropic-version got %d", rNoVer.StatusCode)
	}
	fa.mu.Lock()
	gotVer := fa.lastHead.Get("Anthropic-Version")
	fa.mu.Unlock()
	if gotVer != anthropicVersion {
		t.Errorf("default anthropic-version = %q, want %q", gotVer, anthropicVersion)
	}

	// With Anthropic at position 0 and OpenRouter at position 1, bare model goes to Anthropic and
	// backend/model still selects OpenRouter explicitly.
	rOR, _ := x.do("POST", "/v1/messages", k, `{"model":"openrouter/claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`)
	if rOR.StatusCode != 200 || rOR.Header.Get("X-Inference-Backend") != "openrouter" {
		t.Fatalf("openrouter/model got %d backend=%q", rOR.StatusCode, rOR.Header.Get("X-Inference-Backend"))
	}
	// Swapping positions switches bare model routing to OpenRouter while anthropic/model still picks Anthropic.
	putAnt(2, 200)
	rSwap, _ := x.do("POST", "/v1/messages", k, opus)
	if rSwap.StatusCode != 200 || rSwap.Header.Get("X-Inference-Backend") != "openrouter" {
		t.Fatalf("after position swap got %d backend=%q", rSwap.StatusCode, rSwap.Header.Get("X-Inference-Backend"))
	}
	rPin, _ := x.do("POST", "/v1/messages", k, `{"model":"anthropic/claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`)
	if rPin.StatusCode != 200 || rPin.Header.Get("X-Inference-Backend") != "anthropic" {
		t.Fatalf("anthropic/model got %d backend=%q", rPin.StatusCode, rPin.Header.Get("X-Inference-Backend"))
	}
	if orHits != 2 || antHits != 3 {
		t.Errorf("unexpected routing counts: openrouter=%d anthropic=%d", orHits, antHits)
	}
}

func TestAnthropicPricingHoldsEstimatesCacheSplitOverridesAndToolFees(t *testing.T) {
	var nextResp string
	var nextStream bool
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addFakeOpenRouter(t, x, 1, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"anthropic/claude-opus-5.5","usage":{"input_tokens":100,"output_tokens":50,"cost":0.002}}`)
	})
	fa := newFakeAnthropic(t, func(w http.ResponseWriter, r *http.Request) {
		if nextStream {
			w.Header().Set("Content-Type", "text/event-stream")
		} else {
			w.Header().Set("Content-Type", "application/json")
		}
		io.WriteString(w, nextResp)
	})
	x.admin("PUT", "/api/backends/anthropic", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-haiku-5-5"},"estimate":{"input":10,"output":50},"position":0}`,
		fa.server.URL), 200)

	k := x.key(roomy)

	// 1. Streamed response with 5m/1h cache write split, web_search server_tool_use, and explicit nulls
	// in message_delta (which must not wipe out message_start counts).
	nextStream = true
	nextResp = strings.Join([]string{
		`data: {"type":"message_start","message":{"model":"claude-opus-5-5","usage":{"input_tokens":100,"cache_read_input_tokens":1000,"cache_creation_input_tokens":1000,"cache_creation":{"ephemeral_5m_input_tokens":600,"ephemeral_1h_input_tokens":400},"output_tokens":1}}}`,
		`data: {"type":"message_delta","usage":{"input_tokens":null,"cache_read_input_tokens":null,"cache_creation_input_tokens":null,"output_tokens":200,"server_tool_use":{"web_search_requests":2,"web_fetch_requests":1}}}`,
		`data: {"type":"message_stop"}`,
		"",
	}, "\n\n")
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":500,"tools":[{"type":"web_search_20260318","name":"web_search","max_uses":3},{"type":"bash_20250124","name":"bash"}],"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("web search call failed: %d %s", resp.StatusCode, b)
	}
	// Opus 5.5: 100*$4 + 1000*$0.20 + 600*$5 + 400*$8 + 200*$20 = 400+200+3000+3200+4000 = $0.0108 + 2*$0.01 = $0.0308.
	c := x.calls()[0]
	if c.Cost.String() != "0.030800000" || c.CostSource != costOther || !c.CostEstimated || c.Input != 100 || c.CacheRead != 1000 || c.CacheWrite != 1000 || c.CacheWrite1h != 400 || c.Output != 200 || c.WebSearches != 2 {
		t.Errorf("split cache + web search call recorded %+v, want cost 0.030800000 (w1h=400, searches=2) from %s", c, costOther)
	}

	// 2. OpenRouter call with reported cost sets cost_estimated: false.
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"openrouter/claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("openrouter call failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.CostSource != costReported || c.CostEstimated {
		t.Errorf("reported cost record: %+v", c)
	}

	// 3. Dated Anthropic model ID resolves OpenRouter's price for the base model.
	nextStream = false
	nextResp = `{"model":"claude-haiku-4-5-20251001","usage":{"input_tokens":1000,"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-haiku-4-5-20251001","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("dated model call failed: %d %s", resp.StatusCode, b)
	}
	// Haiku 4.5: 1000*$1 + 1000*$5 = $0.006.
	if c := x.calls()[0]; c.Cost.String() != "0.006000000" || c.CostSource != costOther || !c.CostEstimated {
		t.Errorf("dated model recorded %+v, want 0.006000000 from %s", c, costOther)
	}

	// 4. A model with no known price (-1 on OpenRouter) or listed free on another backend is never
	// treated as free; both use Anthropic's backend estimate, and omitted cache prices default to input.
	for _, model := range []string{"claude-brand-new-6", "claude-free-elsewhere"} {
		nextResp = fmt.Sprintf(`{"model":%q,"usage":{"input_tokens":100,"cache_read_input_tokens":1000,"cache_creation_input_tokens":500,"output_tokens":100}}`, model)
		if resp, b := x.do("POST", "/v1/messages", k, `{"model":"`+model+`","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
			t.Fatalf("%s call failed: %d %s", model, resp.StatusCode, b)
		}
		// estimate {"input":10,"output":50} defaults cache_read/cache_write to 10 and cache_write_1h to 20:
		// 100*$10 + 1000*$10 + 500*$20 + 100*$50 = 1000 + 10000 + 10000 + 5000 = $0.026.
		if c := x.calls()[0]; c.Cost.String() != "0.026000000" || c.CostSource != costBackend || !c.CostEstimated {
			t.Errorf("%s recorded %+v, want 0.026000000 from %s", model, c, costBackend)
		}
	}

	// 5. Prompt-size pricing override (Haiku 5.5 > 100,000 prompt tokens): settle uses base tier at
	// <=100k and override tier at >100k.
	nextResp = `{"model":"claude-haiku-5-5","usage":{"input_tokens":1000,"cache_read_input_tokens":99000,"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-haiku-5-5","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("haiku <=100k failed: %d %s", resp.StatusCode, b)
	}
	// Exactly 100,000 prompt tokens -> base tier: 1000*$0.10 + 99000*$0.01 + 1000*$0.50 = $0.00159.
	if c := x.calls()[0]; c.Cost.String() != "0.001590000" || c.CostSource != costOther {
		t.Errorf("haiku 100k recorded %+v, want 0.001590000", c)
	}
	nextResp = `{"model":"claude-haiku-5-5","usage":{"input_tokens":1001,"cache_read_input_tokens":99000,"cache_creation_input_tokens":1000,"cache_creation":{"ephemeral_5m_input_tokens":600,"ephemeral_1h_input_tokens":400},"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-haiku-5-5","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("haiku >100k failed: %d %s", resp.StatusCode, b)
	}
	// 101,001 prompt tokens -> >100k tier:
	// 1001*$0.50 + 99000*$0.05 + 600*$0.625 + 400*$1.00 + 1000*$2.50 = 500.5+4950+375+400+2500 = 8725.5 -> $0.0087255.
	if c := x.calls()[0]; c.Cost.String() != "0.008725500" || c.CostSource != costOther {
		t.Errorf("haiku >100k recorded %+v, want 0.008725500", c)
	}

	// 6. Hold before a call covers:
	// (a) 1-hour cache write price: Opus 5.5 3000-token input costs $0.015 at 5m write and $0.024 at 1h write.
	bigPrompt := strings.Repeat("a", 3000) // 3,000 tokens at most
	k1h := x.key(`{"name":"hold-1h","limits":[{"period":"total","usd":0.02}]}`)
	if resp, b := x.do("POST", "/v1/messages", k1h, `{"model":"claude-opus-5-5","max_tokens":1,"messages":[{"role":"user","content":"`+bigPrompt+`"}]}`); resp.StatusCode != 402 {
		t.Fatalf("hold did not cover 1h cache write rate: got %d %s, want 402", resp.StatusCode, b)
	}

	// (b) prompt-size override price: Haiku 5.5 max_tokens=10000 costs $0.005 at base output ($0.50/MTok)
	// but $0.025 at the >100k override output ($2.50/MTok). A short prompt uses the base tier ($0.01 allows it),
	// while a prompt that could reach >100k tokens uses the override tier ($0.04 refuses it).
	nextResp = `{"model":"claude-haiku-5-5","usage":{"input_tokens":10,"output_tokens":10}}`
	kOv := x.key(`{"name":"hold-override","limits":[{"period":"total","usd":0.01}]}`)
	if resp, b := x.do("POST", "/v1/messages", kOv, `{"model":"claude-haiku-5-5","max_tokens":10000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("short prompt refused at override tier: got %d %s, want 200", resp.StatusCode, b)
	}
	kOvBig := x.key(`{"name":"hold-override-big","limits":[{"period":"total","usd":0.04}]}`)
	longOverridePrompt := strings.Repeat("a", 100_100)
	if resp, b := x.do("POST", "/v1/messages", kOvBig, `{"model":"claude-haiku-5-5","max_tokens":10000,"messages":[{"role":"user","content":"`+longOverridePrompt+`"}]}`); resp.StatusCode != 402 {
		t.Fatalf("hold did not cover reachable pricing.overrides: got %d %s, want 402", resp.StatusCode, b)
	}

	// (c) web_search tool fee outside tokens: max_uses=5 holds $0.05 on top of tokens. A $0.03 limit must refuse.
	kWS := x.key(`{"name":"hold-web-search","limits":[{"period":"total","usd":0.03}]}`)
	if resp, b := x.do("POST", "/v1/messages", kWS, `{"model":"claude-haiku-5-5","max_tokens":10,"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":5}],"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 402 {
		t.Fatalf("hold did not cover web_search fee: got %d %s, want 402", resp.StatusCode, b)
	}

	// (d) speed: "fast" (2x) and inference_geo: "us" (1.1x) apply to both hold and final cost.
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":1000,"speed":"fast","inference_geo":"us"}}`
	// Base 1000*$4 + 1000*$20 = $0.024; *2 (fast) *1.1 (us) = $0.0528.
	kFast := x.key(`{"name":"hold-fast","limits":[{"period":"total","usd":0.03}]}`)
	if resp, b := x.do("POST", "/v1/messages", kFast, `{"model":"claude-opus-5-5","max_tokens":1000,"speed":"fast","inference_geo":"us","messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 402 {
		t.Fatalf("hold did not cover fast+us multipliers: got %d %s, want 402", resp.StatusCode, b)
	}
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":1000,"speed":"fast","inference_geo":"us","messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("fast+us call failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.052800000" || c.CostSource != costOther || c.Speed != "fast" || c.InferenceGeo != "us" {
		t.Errorf("fast+us recorded %+v, want 0.052800000 speed=fast geo=us", c)
	}

	// A fallback at the fast price may have answered when the answer names no speed: 2 * $0.024.
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":1000,"fallbacks":[{"model":"claude-opus-5-5","speed":"fast"}],"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("call with a fast fallback failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.048000000" {
		t.Errorf("call with a fast fallback recorded %+v, want 0.048000000", c)
	}

	// The call is priced as fast though the answer names another speed: 2 * $0.024.
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":1000,"speed":"standard"}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":1000,"speed":"fast","messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("fast call failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.048000000" || c.Speed != "standard" {
		t.Errorf("fast call answered as standard recorded %+v, want 0.048000000 standard", c)
	}

	// 7. Tools and features with uncountable or unbounded fees are refused on an allowlist basis.
	for _, tc := range []struct {
		what, body string
	}{
		{"web_search without max_uses", `{"model":"claude-opus-5-5","max_tokens":10,"tools":[{"type":"web_search_20260318","name":"web_search"}],"messages":[{"role":"user","content":"hi"}]}`},
		{"web_search with zero max_uses", `{"model":"claude-opus-5-5","max_tokens":10,"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":0}],"messages":[{"role":"user","content":"hi"}]}`},
		{"web_fetch tool", `{"model":"claude-opus-5-5","max_tokens":10,"tools":[{"type":"web_fetch_20260318","name":"web_fetch"}],"messages":[{"role":"user","content":"hi"}]}`},
		{"code_execution tool", `{"model":"claude-opus-5-5","max_tokens":10,"tools":[{"type":"code_execution_20260120","name":"code_execution"}],"messages":[{"role":"user","content":"hi"}]}`},
		{"unknown future tool type", `{"model":"claude-opus-5-5","max_tokens":10,"tools":[{"type":"future_paid_tool_20270101","name":"future"}],"messages":[{"role":"user","content":"hi"}]}`},
		{"container parameter", `{"model":"claude-opus-5-5","max_tokens":10,"container":"cnt_123","messages":[{"role":"user","content":"hi"}]}`},
		{"mcp_servers parameter", `{"model":"claude-opus-5-5","max_tokens":10,"mcp_servers":[{"type":"url","url":"https://mcp.example"}],"messages":[{"role":"user","content":"hi"}]}`},
		{"thread parameter", `{"model":"claude-opus-5-5","max_tokens":10,"thread":{"type":"continue","previous_message_id":"msg_1"},"messages":[{"role":"user","content":"hi"}]}`},
		{"previous_message_id parameter", `{"model":"claude-opus-5-5","max_tokens":10,"previous_message_id":"msg_1","messages":[{"role":"user","content":"hi"}]}`},
		{"unknown top-level field", `{"model":"claude-opus-5-5","max_tokens":10,"future_feature":true,"messages":[{"role":"user","content":"hi"}]}`},
		{"unknown context_management edit", `{"model":"claude-opus-5-5","max_tokens":10,"context_management":{"edits":[{"type":"future_edit_2027"}]},"messages":[{"role":"user","content":"hi"}]}`},
		{"unknown content block type", `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":[{"type":"future_block"}]}]}`},
		{"tool_addition web_fetch in messages", `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_fetch_20260318","name":"web_fetch"}}}]}]}`},
		{"tool_addition code_execution in messages", `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"code_execution_20260120","name":"code_execution"}}}]}]}`},
		{"tool_addition web_search without max_uses in messages", `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search_20260318","name":"web_search"}}}]}]}`},
		{"tool_addition mcp_tool_reference in messages", `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"mcp_tool_reference","server_name":"s","name":"t"}}]}]}`},
		{"unknown speed", `{"model":"claude-opus-5-5","max_tokens":10,"speed":"turbo","messages":[{"role":"user","content":"hi"}]}`},
		{"unknown inference_geo", `{"model":"claude-opus-5-5","max_tokens":10,"inference_geo":"mars","messages":[{"role":"user","content":"hi"}]}`},
	} {
		if resp, b := x.do("POST", "/v1/messages", k, tc.body); resp.StatusCode != 400 {
			t.Errorf("%s: got %d %s, want 400", tc.what, resp.StatusCode, b)
		}
	}

	// 8. If a response ever reports an unknown non-zero server_tool_use counter without a reported cost,
	// the call keeps its held cost instead of undercounting.
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":10,"output_tokens":10,"server_tool_use":{"code_execution_requests":1}}}`
	if resp, b := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != 200 {
		t.Fatalf("unknown server_tool_use call failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.CostSource != costHeld || !c.CostEstimated {
		t.Errorf("unknown server_tool_use recorded %+v, want %s", c, costHeld)
	}

	// 9. Admin-set per-model price overrides OpenRouter's listed price with cost_source "set".
	x.admin("PUT", "/api/backends/anthropic", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-haiku-5-5"},"estimate":{"input":10,"output":50},"prices":{"claude-opus-5-5":{"input":6,"cache_read":0.6,"cache_write":7.5,"cache_write_1h":12,"output":30}},"position":0}`,
		fa.server.URL), 200)
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != 200 {
		t.Fatalf("admin set price call failed: %d %s", resp.StatusCode, b)
	}
	// 1000*$6 + 1000*$30 = $0.036.
	if c := x.calls()[0]; c.Cost.String() != "0.036000000" || c.CostSource != costSet || !c.CostEstimated {
		t.Errorf("admin set price recorded %+v, want 0.036000000 from %s", c, costSet)
	}
}

func TestAnthropicIterationsFallbacksCorruptUsageAllowlistAndDefaults(t *testing.T) {
	var nextResp string
	var nextStream bool
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addFakeOpenRouter(t, x, 1, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"model":"anthropic/claude-opus-5.5","usage":{"input_tokens":100,"output_tokens":50,"cost":0.002}}`)
	})
	fa := newFakeAnthropic(t, func(w http.ResponseWriter, r *http.Request) {
		if nextStream {
			w.Header().Set("Content-Type", "text/event-stream")
		} else {
			w.Header().Set("Content-Type", "application/json")
		}
		io.WriteString(w, nextResp)
	})
	x.admin("PUT", "/api/backends/anthropic", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-haiku-5-5"},"estimate":{"input":10,"output":50},"position":0}`,
		fa.server.URL), 200)
	k := x.key(roomy)

	// 1. Compaction: usage.iterations is summed (top-level input_tokens leaves compaction out).
	nextStream = false
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":100,"output_tokens":100,"iterations":[{"type":"compaction","input_tokens":180000,"output_tokens":3500},{"type":"message","input_tokens":100,"output_tokens":100}]}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":4000,"context_management":{"edits":[{"type":"compact_20260112"}]},"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("compaction call failed: %d %s", resp.StatusCode, b)
	}
	// 180100*$4 + 3600*$20 = $0.7204 + $0.0720 = $0.7924.
	if c := x.calls()[0]; c.Input != 180100 || c.Output != 3600 || c.Cost.String() != "0.792400000" || c.CostSource != costOther {
		t.Errorf("compaction recorded %+v, want input=180100 output=3600 cost=0.792400000", c)
	}

	// 2a. Server-side fallbacks: each entry in usage.iterations is billed at its own model's price.
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":500,"iterations":[{"type":"message","model":"claude-haiku-5-5","input_tokens":1000,"output_tokens":100},{"type":"fallback_message","model":"claude-opus-5-5","input_tokens":1000,"output_tokens":500}]}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-haiku-5-5","max_tokens":1000,"fallbacks":"default","messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("fallback call failed: %d %s", resp.StatusCode, b)
	}
	// Haiku: 1000*$0.10 + 100*$0.50 = $0.00015; Opus: 1000*$4 + 500*$20 = $0.014; total = $0.01415.
	if c := x.calls()[0]; c.ModelAnswered != "claude-opus-5-5" || c.Cost.String() != "0.014150000" || c.CostSource != costOther {
		t.Errorf("fallback call recorded %+v, want model=claude-opus-5-5 cost=0.014150000", c)
	}

	// 2b. Without fallbacks or iterations, an answer from a pricier model is billed at that model's price.
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":1000,"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-haiku-5-5","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("model mismatch call failed: %d %s", resp.StatusCode, b)
	}
	// Opus: 1000*$4 + 1000*$20 = $0.024 (not Haiku's $0.0006).
	if c := x.calls()[0]; c.ModelAnswered != "claude-opus-5-5" || c.Cost.String() != "0.024000000" || c.CostSource != costOther {
		t.Errorf("model mismatch recorded %+v, want 0.024000000 from %s", c, costOther)
	}

	// 2c. Answering with an unknown model falls back to the backend estimate, never the asked model's price.
	nextResp = `{"model":"claude-unlisted-9","usage":{"input_tokens":1000,"output_tokens":1000}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-haiku-5-5","max_tokens":1000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("unknown answered model call failed: %d %s", resp.StatusCode, b)
	}
	// Backend estimate: 1000*$10 + 1000*$50 = $0.060.
	if c := x.calls()[0]; c.Cost.String() != "0.060000000" || c.CostSource != costBackend {
		t.Errorf("unknown answered model recorded %+v, want 0.060000000 from %s", c, costBackend)
	}

	// 3. web_search holds (1+max_uses)*max_tokens output in addition to the search fee.
	// Opus: max_tokens=1000, max_uses=5 -> 6*1000*$20/MTok ($0.12) + 5*$0.01 ($0.05) = $0.17.
	kSearchTurns := x.key(`{"name":"search-turns","limits":[{"period":"total","usd":0.10}]}`)
	if resp, b := x.do("POST", "/v1/messages", kSearchTurns, `{"model":"claude-opus-5-5","max_tokens":1000,"tools":[{"type":"web_search_20260318","name":"web_search","max_uses":5}],"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 402 {
		t.Fatalf("web_search multi-turn output hold got %d %s, want 402", resp.StatusCode, b)
	}

	// 4. Mid-conversation tool_addition in messages is checked by both picksModel (403 on narrow key)
	// and web_search fee holds (402 on tight budget), while valid Claude Code requests pass (200).
	narrow := x.key(`{"name":"narrow-inline","limits":[{"period":"day","usd":10}],"models":["claude-haiku-*"]}`)
	if resp, b := x.do("POST", "/v1/messages", narrow, `{"model":"claude-haiku-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"advisor","model":"claude-opus-5-5"}}}]}]}`); resp.StatusCode != 403 {
		t.Fatalf("tool_addition model bypass got %d %s, want 403", resp.StatusCode, b)
	}
	kInlineWS := x.key(`{"name":"inline-ws","limits":[{"period":"total","usd":0.03}]}`)
	if resp, b := x.do("POST", "/v1/messages", kInlineWS, `{"model":"claude-haiku-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search_20260318","name":"web_search","max_uses":5}}}]}]}`); resp.StatusCode != 402 {
		t.Fatalf("inline tool_addition web_search hold got %d %s, want 402", resp.StatusCode, b)
	}
	// Exact default Claude Code request shape (clear_thinking_20251015, safeguards, output_config, thinking,
	// mid-conversation system message with tool_reference and custom tool_definition).
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":100,"output_tokens":50,"inference_geo":"not_available"}}`
	ccBody := `{"model":"claude-opus-5-5","max_tokens":100,"stream":false,"safeguards":{},"thinking":{"type":"adaptive","display":"omitted"},"output_config":{"effort":"medium"},"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},"system":[{"type":"text","text":"sys"}],"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]},{"role":"system","content":[{"type":"text","text":"note"},{"type":"tool_addition","tool":{"type":"tool_reference","name":"Bash"}},{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"name":"Extra","input_schema":{"type":"object"}}}}]}]}`
	if resp, b := x.do("POST", "/v1/messages", k, ccBody); resp.StatusCode != 200 {
		t.Fatalf("Claude Code request shape refused: %d %s", resp.StatusCode, b)
	}
	// inference_geo: "not_available" does not add the 1.1x US multiplier: 100*$4 + 50*$20 = $0.0014.
	if c := x.calls()[0]; c.Cost.String() != "0.001400000" || c.InferenceGeo != "not_available" {
		t.Errorf("not_available geo recorded %+v, want cost=0.001400000 geo=not_available", c)
	}

	// 5. Corrupt usage event in message_delta fails safe to held cost (never keeps message_start's 1 token).
	nextStream = true
	nextResp = strings.Join([]string{
		`data: {"type":"message_start","message":{"model":"claude-opus-5-5","usage":{"input_tokens":100,"output_tokens":1}}}`,
		`data: {"type":"message_delta","usage":{"output_tokens":"5000"}}`,
		`data: {"type":"message_stop"}`,
		"",
	}, "\n\n")
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-opus-5-5","max_tokens":5000,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("corrupt usage call failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 5000 {
		t.Errorf("corrupt message_delta usage recorded %+v, want %s with >=5000 tokens", c, costHeld)
	}

	// 6. A set price that omits cache_write_1h defaults to 2x input ($8/MTok), never the 5m rate ($5/MTok).
	nextStream = false
	x.admin("PUT", "/api/backends/anthropic", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_ANTHROPIC","auth":"x-api-key","formats":["anthropic"],"check_models":{"anthropic":"claude-haiku-5-5"},"estimate":{"input":10,"output":50},"prices":{"claude-opus-5-5":{"input":4,"cache_read":0.2,"cache_write":5,"output":20}},"position":0}`,
		fa.server.URL), 200)
	nextResp = `{"model":"claude-opus-5-5","usage":{"input_tokens":0,"cache_creation_input_tokens":100000,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":100000},"output_tokens":0}}`
	if resp, b := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != 200 {
		t.Fatalf("set price without cache_write_1h failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.800000000" || c.CostSource != costSet || c.CacheWrite1h != 100000 {
		t.Errorf("set price without cache_write_1h recorded %+v, want 0.800000000 (not 0.50)", c)
	}
	// Listed model on OpenRouter omitting input_cache_write_1h also defaults to 2x input ($4/MTok, not $2.50/MTok).
	nextResp = `{"model":"claude-sonnet-5-5","usage":{"input_tokens":0,"cache_creation_input_tokens":100000,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":100000},"output_tokens":0}}`
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"claude-sonnet-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Fatalf("listed price without cache_write_1h failed: %d %s", resp.StatusCode, b)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.400000000" || c.CostSource != costOther || c.CacheWrite1h != 100000 {
		t.Errorf("listed price without cache_write_1h recorded %+v, want 0.400000000 (not 0.25)", c)
	}
	// 7. OpenRouter behaves as it did: accepts OpenRouter-side fields and web_fetch when routed there.
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"openrouter/claude-opus-5-5","max_tokens":10,"trace":{"custom":true},"tools":[{"type":"web_fetch_20260318","name":"web_fetch"}],"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 200 {
		t.Errorf("OpenRouter request regressed: got %d %s, want 200", resp.StatusCode, b)
	}
	// thread is still refused everywhere (including OpenRouter).
	if resp, b := x.do("POST", "/v1/messages", k, `{"model":"openrouter/claude-opus-5-5","max_tokens":10,"thread":{"type":"continue","previous_message_id":"msg_1"},"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 400 {
		t.Errorf("OpenRouter thread got %d %s, want 400", resp.StatusCode, b)
	}
}

func TestHealthCheck(t *testing.T) {
	backendCalled := false
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		backendCalled = true
		w.WriteHeader(500)
	})

	resp, err := http.Get(x.url + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("healthy /healthz: got %d %q, want 200", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/plain; charset=utf-8" {
		t.Errorf("healthy /healthz Content-Type: got %q, want text/plain; charset=utf-8", ct)
	}
	if string(body) != "ok\n" {
		t.Errorf("healthy /healthz body: got %q, want %q", body, "ok\n")
	}
	if backendCalled {
		t.Error("healthy /healthz called an AI backend")
	}

	x.s.store.db.Close()

	resp, err = http.Get(x.url + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	body, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("unhealthy /healthz: got %d %q, want 503", resp.StatusCode, body)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/plain; charset=utf-8" {
		t.Errorf("unhealthy /healthz Content-Type: got %q, want text/plain; charset=utf-8", ct)
	}
	if string(body) != "unavailable\n" {
		t.Errorf("unhealthy /healthz body: got %q, want %q", body, "unavailable\n")
	}
	if !strings.Contains(x.logs.String(), "health check failed") {
		t.Errorf("unhealthy /healthz did not log error: %s", x.logs.String())
	}
	if backendCalled {
		t.Error("unhealthy /healthz called an AI backend")
	}
}

func TestVersionFlag(t *testing.T) {
	t.Setenv("IC_ADMIN_TOKEN", "")
	t.Setenv("IC_DATABASE_URL", "")
	prev := version
	t.Cleanup(func() { version = prev })
	version = "v1.2.3-test"

	var out bytes.Buffer
	if err := run([]string{"--version"}, &out, slog.New(slog.NewJSONHandler(io.Discard, nil))); err != nil {
		t.Fatalf("run --version: %v", err)
	}
	if out.String() != "v1.2.3-test\n" {
		t.Errorf("--version output: got %q, want %q", out.String(), "v1.2.3-test\n")
	}
	out.Reset()
	if err := run([]string{"-version"}, &out, slog.New(slog.NewJSONHandler(io.Discard, nil))); err == nil || out.Len() != 0 {
		t.Errorf("run -version with one dash: got error %v and output %q, want it refused", err, out.String())
	}
}

func TestCallerAPIKeyCallsAndCallHeader(t *testing.T) {
	entered := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }

	var streamNext bool
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if streamNext {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(200)
			switch r.URL.Path {
			case "/v1/messages":
				io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5.5\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n")
				w.(http.Flusher).Flush()
				close(entered)
				<-release
				io.WriteString(w, "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":20}}\n\ndata: {\"type\":\"message_stop\"}\n\n")
			case "/v1/responses":
				io.WriteString(w, "data: {\"type\":\"response.created\",\"response\":{}}\n\n")
				w.(http.Flusher).Flush()
				io.WriteString(w, "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.1-terra\",\"usage\":{\"input_tokens\":10,\"output_tokens\":20,\"cost\":0.00011}}}\n\n")
			case "/v1/chat/completions":
				io.WriteString(w, "data: {\"model\":\"gpt-6.1-terra\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n")
				w.(http.Flusher).Flush()
				io.WriteString(w, "data: {\"model\":\"gpt-6.1-terra\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"cost\":0.00011}}\n\ndata: [DONE]\n\n")
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Inference-Control-Remaining-USD", "999.000000000")
		switch r.URL.Path {
		case "/v1/responses":
			io.WriteString(w, `{"model":"gpt-6.1-terra","usage":{"input_tokens":10,"output_tokens":20,"cost":0.00011}}`)
		case "/v1/chat/completions":
			io.WriteString(w, `{"model":"gpt-6.1-terra","usage":{"prompt_tokens":10,"completion_tokens":20,"cost":0.00011}}`)
		default:
			answer(w, r)
		}
	})

	k1 := x.key(`{"name":"caller-one","limits":[{"period":"month","usd":300,"tokens":500000},{"period":"day","usd":10},{"period":"total","usd":500}]}`)
	k2 := x.key(`{"name":"caller-two","limits":[{"period":"total","tokens":10000}]}`)

	// Token-only key has remaining_usd: null.
	resp, body := x.do("GET", "/v1/key", k2, "")
	if resp.StatusCode != 200 {
		t.Fatalf("GET /v1/key (token-only): got %d %s", resp.StatusCode, body)
	}
	var tokKey struct {
		ID           int64  `json:"id"`
		Name         string `json:"name"`
		RemainingUSD *usd   `json:"remaining_usd"`
		Limits       []struct {
			Period          string     `json:"period"`
			USD             *usd       `json:"usd"`
			SpentUSD        *usd       `json:"spent_usd"`
			RemainingUSD    *usd       `json:"remaining_usd"`
			Tokens          *int64     `json:"tokens"`
			SpentTokens     *int64     `json:"spent_tokens"`
			RemainingTokens *int64     `json:"remaining_tokens"`
			ResetsAt        *time.Time `json:"resets_at"`
		} `json:"limits"`
	}
	if err := json.Unmarshal([]byte(body), &tokKey); err != nil {
		t.Fatalf("decode /v1/key: %v (%s)", err, body)
	}
	if tokKey.Name != "caller-two" || tokKey.RemainingUSD != nil || len(tokKey.Limits) != 1 {
		t.Fatalf("unexpected token-only /v1/key: %+v (%s)", tokKey, body)
	}
	if tokKey.Limits[0].USD != nil || tokKey.Limits[0].ResetsAt != nil || *tokKey.Limits[0].Tokens != 10000 || *tokKey.Limits[0].RemainingTokens != 10000 {
		t.Fatalf("unexpected token-only limit: %+v", tokKey.Limits[0])
	}

	// GET /v1/key and GET /v1/calls accept x-api-key and x-goog-api-key too.
	for _, hdr := range []string{"X-Api-Key", "X-Goog-Api-Key"} {
		req, _ := http.NewRequest("GET", x.url+"/v1/key", nil)
		req.Header.Set(hdr, k1)
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		r.Body.Close()
		if r.StatusCode != 200 {
			t.Fatalf("GET /v1/key with %s: got %d", hdr, r.StatusCode)
		}
	}

	// Empty call list returns {"calls": []}.
	resp, body = x.do("GET", "/v1/calls", k1, "")
	if resp.StatusCode != 200 || strings.TrimSpace(body) != `{"calls":[]}` {
		t.Fatalf("empty GET /v1/calls: got %d %s", resp.StatusCode, body)
	}

	// Non-streamed calls across Anthropic, Responses, and Chat carry X-Inference-Control-Call and
	// X-Inference-Control-Remaining-USD before body, overriding any upstream header of the same name.
	limitUSD, _ := parseUSD("10")
	settledBefore := usd(0)
	for _, tc := range []struct{ path, body string }{
		{"/v1/messages", opus},
		{"/v1/responses", `{"model":"gpt-6.1-terra","max_output_tokens":50,"input":"hi"}`},
		{"/v1/chat/completions", `{"model":"gpt-6.1-terra","max_tokens":50,"messages":[{"role":"user","content":"hi"}]}`},
	} {
		resp, b := x.do("POST", tc.path, k1, tc.body)
		if resp.StatusCode != 200 {
			t.Fatalf("POST %s: %d %s", tc.path, resp.StatusCode, b)
		}
		h := resp.Header.Get("X-Inference-Control-Call")
		if h == "" {
			t.Fatalf("POST %s missing X-Inference-Control-Call header", tc.path)
		}
		if resp.Header.Get("X-Inference-Call") != "" {
			t.Fatalf("POST %s still set legacy X-Inference-Call header", tc.path)
		}
		remHdr := resp.Header.Get("X-Inference-Control-Remaining-USD")
		rem, err := parseUSD(remHdr)
		if remHdr == "" || err != nil {
			t.Fatalf("POST %s bad X-Inference-Control-Remaining-USD %q: %v", tc.path, remHdr, err)
		}
		if rem >= limitUSD-settledBefore {
			t.Fatalf("POST %s X-Inference-Control-Remaining-USD = %s, want < %s", tc.path, rem, limitUSD-settledBefore)
		}
		var id int64
		if _, err := fmt.Sscan(h, &id); err != nil || id <= 0 {
			t.Fatalf("POST %s bad X-Inference-Control-Call %q", tc.path, h)
		}
		c, err := x.s.store.settledCall(context.Background(), tokKeyID(t, x, k1), id)
		if err != nil {
			t.Fatal(err)
		}
		settledBefore += c.Cost
	}

	// Streamed calls across Anthropic, Responses, and Chat; pause Anthropic mid-stream to verify:
	// 1. X-Inference-Control-Call arrives before the body completes,
	// 2. GET /v1/calls/{id} returns 404 until the call settles,
	// 3. GET /v1/key counts the in-flight hold as spent.
	streamNext = true
	type streamDone struct {
		status int
		callID string
		err    error
	}
	type streamHeaders struct {
		callID       string
		remainingUSD string
	}
	gotHeader := make(chan streamHeaders, 1)
	done := make(chan streamDone, 1)
	go func() {
		req, _ := http.NewRequest("POST", x.url+"/v1/messages", strings.NewReader(`{"model":"claude-opus-5-5","max_tokens":1000,"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		req.Header.Set("Authorization", "Bearer "+k1)
		r, err := http.DefaultClient.Do(req)
		if err != nil {
			gotHeader <- streamHeaders{}
			done <- streamDone{err: err}
			return
		}
		defer r.Body.Close()
		hdrID := r.Header.Get("X-Inference-Control-Call")
		gotHeader <- streamHeaders{callID: hdrID, remainingUSD: r.Header.Get("X-Inference-Control-Remaining-USD")}
		io.Copy(io.Discard, r.Body)
		done <- streamDone{status: r.StatusCode, callID: hdrID}
	}()
	defer unblock()
	<-entered
	streamHdr := <-gotHeader
	streamHdrID := streamHdr.callID

	// Find the in-flight call ID via GET /v1/calls while the stream is still open.
	resp, body = x.do("GET", "/v1/calls?limit=1", k1, "")
	if resp.StatusCode != 200 {
		t.Fatalf("in-flight GET /v1/calls: %d %s", resp.StatusCode, body)
	}
	var listResp struct {
		Calls []call `json:"calls"`
	}
	if err := json.Unmarshal([]byte(body), &listResp); err != nil || len(listResp.Calls) != 1 {
		t.Fatalf("in-flight GET /v1/calls decode: %v %s", err, body)
	}
	inFlight := listResp.Calls[0]
	if streamHdrID != fmt.Sprint(inFlight.ID) {
		t.Fatalf("X-Inference-Control-Call before EOF = %q, want %d", streamHdrID, inFlight.ID)
	}
	if inFlight.EndedAt != nil || inFlight.CostSource != costHeld {
		t.Fatalf("expected in-flight call with cost_source=%s, got %+v", costHeld, inFlight)
	}
	if resp, b := x.do("GET", fmt.Sprintf("/v1/calls/%d", inFlight.ID), k1, ""); resp.StatusCode != 404 {
		t.Fatalf("in-flight GET /v1/calls/%d: got %d %s, want 404", inFlight.ID, resp.StatusCode, b)
	}

	// GET /v1/key counts in-flight holds in spent_usd / spent_tokens and reports min remaining_usd.
	resp, body = x.do("GET", "/v1/key", k1, "")
	if resp.StatusCode != 200 {
		t.Fatalf("in-flight GET /v1/key: %d %s", resp.StatusCode, body)
	}
	if err := json.Unmarshal([]byte(body), &tokKey); err != nil {
		t.Fatalf("decode in-flight /v1/key: %v", err)
	}
	if tokKey.RemainingUSD == nil || *tokKey.Limits[1].SpentUSD != inFlight.Cost+settledBefore {
		t.Fatalf("in-flight /v1/key did not include held cost: %s", body)
	}
	if *tokKey.RemainingUSD != *tokKey.Limits[1].RemainingUSD {
		t.Fatalf("top-level remaining_usd %v != min day remaining_usd %v", *tokKey.RemainingUSD, *tokKey.Limits[1].RemainingUSD)
	}
	if streamHdr.remainingUSD != tokKey.RemainingUSD.String() {
		t.Fatalf("X-Inference-Control-Remaining-USD before EOF = %q, want %s", streamHdr.remainingUSD, tokKey.RemainingUSD.String())
	}
	if tokKey.Limits[0].ResetsAt == nil || !tokKey.Limits[0].ResetsAt.Equal(time.Date(2026, 4, 1, 0, 0, 0, 0, time.UTC)) {
		t.Fatalf("month resets_at = %v, want 2026-04-01T00:00:00Z", tokKey.Limits[0].ResetsAt)
	}
	if tokKey.Limits[1].ResetsAt == nil || !tokKey.Limits[1].ResetsAt.Equal(time.Date(2026, 3, 11, 0, 0, 0, 0, time.UTC)) {
		t.Fatalf("day resets_at = %v, want 2026-03-11T00:00:00Z", tokKey.Limits[1].ResetsAt)
	}

	unblock()
	sd := <-done
	if sd.err != nil || sd.status != 200 || sd.callID != fmt.Sprint(inFlight.ID) {
		t.Fatalf("streamed anthropic call got %+v, want status=200 id=%d", sd, inFlight.ID)
	}
	x.s.running.Wait()

	// Once settled, GET /v1/calls/{id} returns 200 with the record.
	resp, body = x.do("GET", fmt.Sprintf("/v1/calls/%d", inFlight.ID), k1, "")
	if resp.StatusCode != 200 {
		t.Fatalf("settled GET /v1/calls/%d: %d %s", inFlight.ID, resp.StatusCode, body)
	}
	var gotCall call
	if err := json.Unmarshal([]byte(body), &gotCall); err != nil {
		t.Fatalf("decode /v1/calls/{id}: %v", err)
	}
	if gotCall.ID != inFlight.ID || gotCall.EndedAt == nil || gotCall.Output != 20 || gotCall.Status != 200 {
		t.Fatalf("unexpected settled call: %+v", gotCall)
	}

	// Streamed Responses and Chat also carry X-Inference-Control-Call.
	for _, tc := range []struct{ path, body string }{
		{"/v1/responses", `{"model":"gpt-6.1-terra","max_output_tokens":50,"stream":true,"input":"hi"}`},
		{"/v1/chat/completions", `{"model":"gpt-6.1-terra","max_tokens":50,"stream":true,"messages":[{"role":"user","content":"hi"}]}`},
	} {
		resp, b := x.do("POST", tc.path, k1, tc.body)
		if resp.StatusCode != 200 {
			t.Fatalf("streamed POST %s: %d %s", tc.path, resp.StatusCode, b)
		}
		if resp.Header.Get("X-Inference-Control-Call") == "" {
			t.Fatalf("streamed POST %s missing X-Inference-Control-Call", tc.path)
		}
		if remHdr := resp.Header.Get("X-Inference-Control-Remaining-USD"); remHdr == "" {
			t.Fatalf("streamed POST %s missing X-Inference-Control-Remaining-USD", tc.path)
		} else if _, err := parseUSD(remHdr); err != nil {
			t.Fatalf("streamed POST %s bad X-Inference-Control-Remaining-USD %q: %v", tc.path, remHdr, err)
		}
	}

	// Make a call with k2; verify key isolation, stripped remaining-USD header, and pagination on GET /v1/calls.
	resp, body = x.do("POST", "/v1/chat/completions", k2, `{"model":"gpt-6.1-terra","max_tokens":50,"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("k2 call failed: %d %s", resp.StatusCode, body)
	}
	if remHdr := resp.Header.Get("X-Inference-Control-Remaining-USD"); remHdr != "" {
		t.Fatalf("token-only key got X-Inference-Control-Remaining-USD = %q, want empty", remHdr)
	}
	k2CallID := resp.Header.Get("X-Inference-Control-Call")

	// k1 cannot see k2's call via GET /v1/calls/{id} or GET /v1/calls?key_id=...
	if resp, b := x.do("GET", "/v1/calls/"+k2CallID, k1, ""); resp.StatusCode != 404 {
		t.Fatalf("k1 read k2 call: got %d %s, want 404", resp.StatusCode, b)
	}
	if resp, b := x.do("GET", "/v1/calls/not-a-number", k1, ""); resp.StatusCode != 404 {
		t.Fatalf("non-numeric call id: got %d %s, want 404", resp.StatusCode, b)
	}
	resp, body = x.do("GET", fmt.Sprintf("/v1/calls?key_id=%d&limit=2", tokKey.ID), k1, "")
	if resp.StatusCode != 200 {
		t.Fatalf("paginated GET /v1/calls: %d %s", resp.StatusCode, body)
	}
	if err := json.Unmarshal([]byte(body), &listResp); err != nil || len(listResp.Calls) != 2 {
		t.Fatalf("paginated GET /v1/calls len=%d: %v %s", len(listResp.Calls), err, body)
	}
	if listResp.Calls[0].ID <= listResp.Calls[1].ID {
		t.Fatalf("calls not newest first: %+v", listResp.Calls)
	}
	for _, c := range listResp.Calls {
		if fmt.Sprint(c.ID) == k2CallID {
			t.Fatalf("k1 GET /v1/calls leaked k2 call %s", k2CallID)
		}
	}
	resp, body = x.do("GET", fmt.Sprintf("/v1/calls?limit=2&before=%d", listResp.Calls[1].ID), k1, "")
	if resp.StatusCode != 200 {
		t.Fatalf("before GET /v1/calls: %d %s", resp.StatusCode, body)
	}
	var page2 struct {
		Calls []call `json:"calls"`
	}
	json.Unmarshal([]byte(body), &page2)
	if len(page2.Calls) != 2 || page2.Calls[0].ID >= listResp.Calls[1].ID {
		t.Fatalf("unexpected page2: %+v", page2.Calls)
	}

	// Revoked and expired keys get the same 401 refusal as on a model call.
	var k1ID int64
	json.Unmarshal([]byte(x.doBody("GET", "/v1/key", k1)), &struct{ ID *int64 }{&k1ID})
	x.admin("DELETE", fmt.Sprintf("/api/keys/%d", k1ID), "", 200)
	for _, p := range []string{"/v1/key", "/v1/calls", fmt.Sprintf("/v1/calls/%d", inFlight.ID)} {
		resp, b := x.do("GET", p, k1, "")
		if resp.StatusCode != 401 || !strings.Contains(b, "revoked") {
			t.Errorf("revoked key on %s: got %d %s, want 401 revoked", p, resp.StatusCode, b)
		}
	}
	exp := x.key(`{"name":"expiring","limits":[{"period":"total","usd":10}],"expires_at":"2026-03-10T13:00:00Z"}`)
	x.pass(2 * time.Hour)
	for _, p := range []string{"/v1/key", "/v1/calls", "/v1/calls/1"} {
		resp, b := x.do("GET", p, exp, "")
		if resp.StatusCode != 401 || !strings.Contains(b, "expired") {
			t.Errorf("expired key on %s: got %d %s, want 401 expired", p, resp.StatusCode, b)
		}
	}

	// Multi-limit key reports the tighter USD window in X-Inference-Control-Remaining-USD.
	tight := x.key(`{"name":"tight-total","limits":[{"period":"day","usd":10},{"period":"total","usd":1}]}`)
	resp, b := x.do("POST", "/v1/chat/completions", tight, `{"model":"gpt-6.1-terra","max_tokens":50,"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("tight key call failed: %d %s", resp.StatusCode, b)
	}
	tightLimit, _ := parseUSD("1")
	remHdr := resp.Header.Get("X-Inference-Control-Remaining-USD")
	if rem, err := parseUSD(remHdr); remHdr == "" || err != nil || rem >= tightLimit {
		t.Fatalf("tight key X-Inference-Control-Remaining-USD = %q (err=%v), want < %s", remHdr, err, tightLimit)
	}
}

func (x *setup) doBody(method, path, token string) string {
	x.t.Helper()
	resp, b := x.do(method, path, token, "")
	if resp.StatusCode != 200 {
		x.t.Fatalf("%s %s: %d %s", method, path, resp.StatusCode, b)
	}
	return b
}

func tokKeyID(t *testing.T, x *setup, secret string) int64 {
	t.Helper()
	var k struct{ ID int64 }
	json.Unmarshal([]byte(x.doBody("GET", "/v1/key", secret)), &k)
	return k.ID
}

func TestAnErrorThatMayFollowBilledWorkCountsTheMost(t *testing.T) {
	status := 0
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		io.WriteString(w, `{"error":{"message":"no use reported"}}`)
	})
	k := x.key(roomy)
	for _, status = range []int{408, 500, 504} {
		if resp, b := x.do("POST", "/v1/messages", k, opus); resp.StatusCode != status {
			t.Fatalf("backend status %d: got %d %s", status, resp.StatusCode, b)
		}
		if c := x.calls()[0]; c.Status != status || c.CostSource != costHeld || c.Cost <= 0 || c.Tokens <= 0 {
			t.Errorf("backend status %d recorded %+v, want the most it could use", status, c)
		}
	}
}

func TestABackendThatCannotListItsModelsIsLeftAloneForAWhile(t *testing.T) {
	x := start(t, answer)
	var down atomic.Bool
	var asked atomic.Int32
	fc := newFakeChecks()
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			fc.ServeHTTP(w, r)
			return
		}
		if down.Load() {
			asked.Add(1)
			w.WriteHeader(503)
			return
		}
		io.WriteString(w, `{"data":[{"id":"claude-opus-5-5"},{"id":"only-here"}],"has_more":false}`)
	}))
	defer other.Close()
	x.admin("PUT", "/api/backends/other", `{"base_url":"`+other.URL+`","credential_env":"IC_CREDENTIAL_ANTHROPIC","formats":["anthropic"],"check_models":{"anthropic":"claude-opus-5-5"},"estimate":{"input":5,"output":25},"position":1}`, 200)
	b, err := x.s.store.backends(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	i := slices.IndexFunc(b, func(b backend) bool { return b.Name == "other" })

	// A caller that has hung up does not make the backend look down.
	gone, hangUp := context.WithCancel(context.Background())
	hangUp()
	x.pass(2 * time.Hour)
	if _, err := x.s.modelsOf(gone, b[i], time.Hour); err != nil {
		t.Fatalf("listing for a caller that hung up: %v", err)
	}

	down.Store(true)
	x.pass(2 * time.Hour)
	for range 3 {
		models, err := x.s.modelsOf(context.Background(), b[i], time.Hour)
		if err != nil || len(models) != 2 {
			t.Fatalf("got %v %v, want the last known list", models, err)
		}
	}
	if n := asked.Load(); n != 1 {
		t.Fatalf("the failing backend was asked %d times, want 1", n)
	}
	x.pass(listRetry)
	x.s.modelsOf(context.Background(), b[i], time.Hour)
	if n := asked.Load(); n != 2 {
		t.Fatalf("after the wait the backend had been asked %d times, want 2", n)
	}

	// With no list at all, as after a restart, the failure itself is remembered.
	x.s.mu.Lock()
	delete(x.s.lists, "other")
	x.s.mu.Unlock()
	for range 2 {
		if _, err := x.s.modelsOf(context.Background(), b[i], time.Hour); err == nil {
			t.Fatal("got a list from a backend that never answered")
		}
	}
	if n := asked.Load(); n != 3 {
		t.Fatalf("the backend with no list had been asked %d times, want 3", n)
	}
}

// A copy of a strings.Builder that was used points to where the first one was, which can be a stack that Go
// has freed. The garbage collector then ends the program. Go refuses to write to such a copy.
func TestTheTextOfACheckIsNotACopyOfAUsedBuilder(t *testing.T) {
	x := start(t, answer)
	back := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"some text\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	}))
	defer back.Close()
	backends, err := x.s.store.backends(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	to := route{backend: backends[0], model: "m"}
	to.backend.BaseURL = back.URL
	got, err := x.s.sendCheck(context.Background(), formatChat, "m", []byte(`{"model":"m","max_tokens":5,"messages":[]}`), to, 1)
	if err != nil {
		t.Fatal(err)
	}
	got.stream.textBuf.WriteString(" and more") // panics in a copy
	if text := got.stream.text(); text != "some text and more" {
		t.Errorf("got %q", text)
	}
}

// What comes before the last slash of a model's name does not change which model it is, so it can be anything.
func TestTheRecordKeepsOnlyAShortNameOfTheModelAsked(t *testing.T) {
	x := start(t, answer)
	k := x.key(roomy)
	for what, maker := range map[string]string{"a long name": strings.Repeat("a", 10_000), "a zero byte, which the database refuses": `\u0000`} {
		resp, b := x.do("POST", "/v1/messages", k, strings.Replace(opus, "claude-opus-5-5", maker+"/claude-opus-5-5", 1))
		if resp.StatusCode != 200 {
			t.Errorf("%s: got %d %s", what, resp.StatusCode, b)
			continue
		}
		if asked := x.calls()[0].ModelAsked; asked == "" || len(asked) > 200 {
			t.Errorf("%s: recorded a name of %d bytes", what, len(asked))
		}
	}
}

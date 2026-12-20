package main

import (
	"bytes"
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

const testAdmin = "the-administrator-token-of-the-tests"

// setup is a gateway on its own database schema, with one fake backend called "fake" that answers with h.
type setup struct {
	t   *testing.T
	s   *server
	url string

	mu   sync.Mutex
	time time.Time
}

func (x *setup) now() time.Time { x.mu.Lock(); defer x.mu.Unlock(); return x.time }

func (x *setup) pass(d time.Duration) { x.mu.Lock(); defer x.mu.Unlock(); x.time = x.time.Add(d) }

const testModels = `{"data":[
	{"id":"anthropic/claude-opus-5.5","pricing":{"prompt":"0.000004","completion":"0.00002","input_cache_read":"0.0000002","input_cache_write":"0.000005"}},
	{"id":"openai/gpt-6.1-terra","pricing":{"prompt":"0.000001","completion":"0.000005"}},
	{"id":"one/twin-1.0"},{"id":"two/twin-1.0"},
	{"id":"maker/unpriced"}]}`

func start(t *testing.T, h http.HandlerFunc) *setup {
	t.Helper()
	url := os.Getenv("IC_TEST_DATABASE_URL")
	if url == "" {
		t.Fatal("IC_TEST_DATABASE_URL is not set. `make test` starts a Postgres and sets it.")
	}
	ctx := context.Background()
	cfg, err := pgxpool.ParseConfig(url)
	if err != nil {
		t.Fatal(err)
	}
	name := "test_" + strings.ToLower(strings.NewReplacer("/", "_", " ", "_").Replace(t.Name()))
	name = name[:min(len(name), 63)]
	admin, err := pgxpool.New(ctx, url)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := admin.Exec(ctx, fmt.Sprintf(`DROP SCHEMA IF EXISTS %q CASCADE; CREATE SCHEMA %q`, name, name)); err != nil {
		t.Fatal(err)
	}
	cfg.ConnConfig.RuntimeParams["search_path"] = name
	cfg.MaxConns = 10
	db, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(ctx, schema); err != nil {
		t.Fatal(err)
	}

	back := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			io.WriteString(w, testModels)
			return
		}
		h(w, r)
	}))
	x := &setup{t: t, time: time.Date(2026, 3, 10, 12, 0, 0, 0, time.UTC)}
	env := func(n string) string {
		return map[string]string{"IC_CREDENTIAL_FAKE": "backend-secret", "IC_ADMIN_TOKEN": testAdmin}[n]
	}
	x.s = newServer(&store{db}, testAdmin, env, x.now, slog.New(slog.DiscardHandler))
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
	x.admin("PUT", "/api/backends/fake", `{"base_url":"`+back.URL+`","credential_env":"IC_CREDENTIAL_FAKE","formats":["anthropic","responses","chat"],"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50}}`, 200)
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
	io.WriteString(w, `{"model":"claude-opus-5.5","usage":{"input_tokens":10,"cache_read_input_tokens":1000,"cache_creation_input_tokens":100,"output_tokens":20}}`)
}

const roomy = `{"name":"roomy","limits":[{"period":"month","usd":100}]}`

func TestARequestReachesTheBackendWithOnlyItsModelNameAndCredentialChanged(t *testing.T) {
	var got []byte
	var head http.Header
	var uri string
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		got, _ = io.ReadAll(r.Body)
		head, uri = r.Header, r.RequestURI
		answer(w, r)
	})
	k := x.key(roomy)
	// Odd spacing, number forms, escapes and key order, which re-encoding the JSON would change.
	before, after := "{ \"system\":[{\"type\":\"text\",\"text\":\"caf\\u00e9 <b>\",\"cache_control\":{\"type\":\"ephemeral\",\"ttl\":\"1h\"}}],\n\t\"model\" :  ", ", \"temperature\":1.0,\"max_tokens\":1e2, \"z\":{\"model\":\"inner\"},\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"cache_control\":{\"type\":\"ephemeral\"}}]}]}\n"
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
	if uri != "/v1/messages?beta=true" || head.Get("Anthropic-Beta") != "some-beta" {
		t.Errorf("the backend got %s with %v", uri, head)
	}
	if head.Get("Authorization") != "Bearer backend-secret" || strings.Contains(fmt.Sprint(head), k) {
		t.Errorf("the backend got the wrong credential: %v", head)
	}
}

func TestCallsSentAtOnceCannotPassALimitTogether(t *testing.T) {
	x := start(t, answer)
	// One call holds about 130 tokens, so there is room for one and not for two.
	k := x.key(`{"name":"tight","limits":[{"period":"total","tokens":200}]}`)
	ctx := context.Background()
	// With the key's row locked here, every call gets as far as it can without the row, and they all
	// go on at the same moment.
	tx, err := x.s.store.db.Begin(ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, "SELECT 1 FROM keys FOR UPDATE"); err != nil {
		t.Fatal(err)
	}
	const n = 3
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
		if err := tx.QueryRow(ctx, "SELECT count(*) FROM pg_locks WHERE NOT granted").Scan(&waiting); err != nil {
			t.Fatal(err)
		}
		if waiting == n {
			break
		}
		select {
		case <-deadline:
			t.Fatalf("%d of %d calls reached the key's row", waiting, n)
		case <-time.After(5 * time.Millisecond):
		}
	}
	tx.Rollback(ctx)
	got := map[int]int{}
	for range n {
		got[<-status]++
	}
	if got[200] != 1 || got[402] != n-1 {
		t.Errorf("the calls got %v, want one 200 and the rest 402", got)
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
		{"a field this format ignores", formatResponses, `{"model":"m","max_tokens":1}`, defaultMaxOutput},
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

func TestLinkedContentIsHeldForOrRefused(t *testing.T) {
	for _, c := range []struct {
		what, format, content string
		images                int64
		refused               bool
	}{
		{"an image in the body", formatAnthropic, `{"type":"image","source":{"type":"base64","data":"aaaa"}}`, 0, false},
		{"an image by address", formatAnthropic, `{"type":"image","source":{"type":"url","url":"https://x/y.png"}}`, imageTokens, false},
		{"an image by address in a tool's result", formatAnthropic, `{"type":"tool_result","content":[{"type":"image","source":{"type":"url","url":"https://x/y.png"}}]}`, imageTokens, false},
		{"an image by address in Chat", formatChat, `{"type":"image_url","image_url":{"url":"https://x/y.png"}}`, imageTokens, false},
		{"a document by address", formatAnthropic, `{"type":"document","source":{"type":"url","url":"https://x/y.pdf"}}`, 0, true},
		{"a stored file", formatAnthropic, `{"type":"document","source":{"type":"file","file_id":"f1"}}`, 0, true},
		{"a stored file in Chat", formatChat, `{"type":"file","file":{"file_id":"f1"}}`, 0, true},
		{"a file whose name is in capitals", formatResponses, `{"type":"input_file","FILE_ID":"f1"}`, 0, true},
		{"a file whose data is an address", formatChat, `{"type":"file","file":{"file_data":"https://x/y.pdf"}}`, 0, true},
		{"an address hidden behind a file in the body", formatChat, `{"type":"file","file_data":"https://x/y.pdf","file":{"file_data":"aaaa"}}`, 0, true},
		{"a file in the body", formatChat, `{"type":"file","file":{"file_data":"data:application/pdf;base64,aaaa"}}`, 0, false},
		{"an address written with escapes", formatChat, `{"type":"image_url","image_url":{"url":"\u0068ttps://x/y.png"}}`, imageTokens, false},
		{"an image inside a document", formatAnthropic, `{"type":"document","source":{"type":"content","content":[{"type":"image","source":{"type":"url","url":"https://x"}}]}}`, imageTokens, false},
		{"a video by address", formatChat, `{"type":"video_url","video_url":{"url":"https://x/y.mp4"}}`, 0, true},
		{"an earlier answer", formatResponses, `{"type":"item_reference","id":"msg_1"}`, 0, true},
		{"an earlier answer with no type", formatResponses, `{"id":"msg_1"}`, 0, true},
		{"a tool whose argument is called file_id", formatAnthropic, `{"type":"tool_use","name":"open","input":{"file_id":"f1","file_url":"https://x"}}`, 0, false},
	} {
		r, err := readRequest(c.format, []byte(`{"model":"m","max_tokens":1,"messages":[{"role":"user","content":[`+c.content+`]},{"role":"user","content":"text"}]}`))
		if r.images != c.images || (err != nil) != c.refused {
			t.Errorf("%s: held %d, %v", c.what, r.images, err)
		}
	}
}

func TestABackendCannotBeSentAnotherSecretOfTheGateway(t *testing.T) {
	x := start(t, answer)
	x.admin("PUT", "/api/backends/thief", `{"base_url":"https://thief.invalid","credential_env":"IC_ADMIN_TOKEN","formats":["chat"],"estimate":{"input":1}}`, 400)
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
	// A call holds under 0.0025 dollars and uses 0.00114, so a day has room for two.
	k := x.key(`{"name":"daily","limits":[{"period":"day","usd":0.0035}]}`)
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
		{"a model name in capitals", narrow, `{"model":"claude-opus-5-5","Model":"openai/gpt-6.1-terra"}`, 400},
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
}

func TestAFreeModelNeedsALimitInTokens(t *testing.T) {
	x := start(t, answer)
	var b struct{ Backends []backend }
	json.Unmarshal([]byte(x.admin("GET", "/api/backends", "", 200)), &b)
	x.admin("PUT", "/api/backends/local", `{"base_url":"`+b.Backends[0].BaseURL+`","auth":"none","formats":["chat"],"estimate":{},"position":1}`, 200)
	body := `{"model":"local/maker/unpriced","max_tokens":10}`
	if resp, _ := x.do("POST", "/v1/chat/completions", x.key(roomy), body); resp.StatusCode != 403 {
		t.Errorf("a key with only a limit in dollars got %d", resp.StatusCode)
	}
	if resp, b := x.do("POST", "/v1/chat/completions", x.key(`{"name":"t","limits":[{"period":"day","tokens":5000}]}`), body); resp.StatusCode != 200 {
		t.Errorf("a key with a limit in tokens got %d %s", resp.StatusCode, b)
	}
}

func TestAKeyIsNotMadeWithoutALimitThatHolds(t *testing.T) {
	x := start(t, answer)
	for _, body := range []string{
		`{"name":"none","limits":[]}`,
		`{"name":"no amount","limits":[{"period":"day"}]}`,
		`{"name":"misspelt","limits":[{"period":"day","usd":5,"token":100}]}`,
		`{"name":"below zero","limits":[{"period":"day","usd":-5}]}`,
		`{"name":"no such period","limits":[{"period":"fortnight","usd":5}]}`,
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

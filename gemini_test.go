package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

type fakeGoogle struct {
	server *httptest.Server
	checks *fakeChecks

	mu           sync.Mutex
	pages        []string
	pageFail     int
	checkMisses  int // number of Gemini follow-up check calls that return 0 cached tokens before hitting
	checkAttempt int
	onCall       func(w http.ResponseWriter, r *http.Request)
	calls        int
	lastMethod   string
	lastPath     string
	lastRawQuery string
	lastHead     http.Header
	lastBody     []byte
}

func newFakeGoogle(t *testing.T, onCall func(w http.ResponseWriter, r *http.Request)) *fakeGoogle {
	t.Helper()
	fg := &fakeGoogle{
		checks: newFakeChecks(),
		onCall: onCall,
		pages: []string{
			`{"models":[` +
				`{"name":"models/gemini-3.1-pro-preview","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent","countTokens"]},` +
				`{"name":"models/gemini-3.1-flash-lite","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent","countTokens"]},` +
				`{"name":"models/gemini-helium","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent","countTokens"]},` +
				`{"name":"models/embedding-001","outputTokenLimit":0,"supportedGenerationMethods":["embedContent"]}` +
				`],"nextPageToken":"page2"}`,
			`{"models":[` +
				`{"name":"models/gemini-2.5-flash","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent","countTokens"]},` +
				`{"name":"models/gemini-3-pro-image","outputTokenLimit":32768,"supportedGenerationMethods":["generateContent","countTokens"]},` +
				`{"name":"models/gemini-brand-new-7","outputTokenLimit":32768,"supportedGenerationMethods":["generateContent"]},` +
				`{"name":"models/gemini-free-elsewhere","outputTokenLimit":32768,"supportedGenerationMethods":["generateContent"]},` +
				`{"name":"models/gemini-no-limit","supportedGenerationMethods":["generateContent"]},` +
				`{"name":"models/imagen-4","outputTokenLimit":0,"supportedGenerationMethods":["predict"]}` +
				`]}`,
		},
	}
	fg.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("key") != "" {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"code":400,"message":"backend credential must not be in URL","status":"INVALID_ARGUMENT"}}`)
			return
		}
		if r.Header.Get("X-Goog-Api-Key") != "google-secret" {
			w.WriteHeader(401)
			io.WriteString(w, `{"error":{"code":401,"message":"missing or wrong x-goog-api-key","status":"UNAUTHENTICATED"}}`)
			return
		}
		if r.Method == "GET" && r.URL.Path == "/v1beta/models" {
			fg.serveModels(w, r)
			return
		}
		if r.Header.Get("User-Agent") == checkProgram {
			fg.serveCheck(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		fg.mu.Lock()
		fg.calls++
		fg.lastMethod = r.Method
		fg.lastPath = r.URL.Path
		fg.lastRawQuery = r.URL.RawQuery
		fg.lastHead = r.Header.Clone()
		fg.lastBody = body
		fn := fg.onCall
		fg.mu.Unlock()
		r.Body = io.NopCloser(bytes.NewReader(body))
		if fn != nil {
			fn(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15,"serviceTier":"standard"},"modelVersion":"gemini-3.1-pro-preview"}`)
	}))
	t.Cleanup(fg.server.Close)
	return fg
}

func (fg *fakeGoogle) serveModels(w http.ResponseWriter, r *http.Request) {
	fg.mu.Lock()
	pages := append([]string{}, fg.pages...)
	fail := fg.pageFail
	fg.mu.Unlock()
	tok := r.URL.Query().Get("pageToken")
	idx := 0
	if tok != "" {
		found := false
		for i, raw := range pages {
			var p struct {
				NextPageToken string `json:"nextPageToken"`
			}
			json.Unmarshal([]byte(raw), &p)
			if p.NextPageToken == tok && i+1 < len(pages) {
				idx = i + 1
				found = true
				break
			}
		}
		if !found {
			w.WriteHeader(400)
			io.WriteString(w, `{"error":{"code":400,"message":"unknown pageToken","status":"INVALID_ARGUMENT"}}`)
			return
		}
	}
	if fail == idx+1 {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"code":500,"message":"page failed","status":"INTERNAL"}}`)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	io.WriteString(w, pages[idx])
}

func (fg *fakeGoogle) serveCheck(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	rest, ok := strings.CutPrefix(r.URL.Path, "/v1beta/models/")
	if !ok {
		http.NotFound(w, r)
		return
	}
	model, action, hasColon := strings.Cut(rest, ":")
	if !hasColon || action != "streamGenerateContent" || r.URL.Query().Get("alt") != "sse" {
		http.NotFound(w, r)
		return
	}
	fault := fg.checks.activeFault(formatGemini)
	if fault == "http_500" {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"code":500,"message":"boom","status":"INTERNAL"}}`)
		return
	}
	if fault == "not_sse" {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"`+model+`"}`)
		return
	}

	var req struct {
		Tools    json.RawMessage   `json:"tools"`
		Contents []json.RawMessage `json:"contents"`
	}
	if json.Unmarshal(body, &req) != nil || len(req.Contents) < 3 {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"code":400,"message":"bad check request","status":"INVALID_ARGUMENT"}}`)
		return
	}
	// Require dummy thoughtSignature on synthetic turn 1 functionCall (matches Gemini 3/4 API validation).
	var turn1 struct {
		Parts []struct {
			ThoughtSignature string `json:"thoughtSignature"`
			FunctionCall     *struct {
				Name string `json:"name"`
			} `json:"functionCall"`
		} `json:"parts"`
	}
	json.Unmarshal(req.Contents[1], &turn1)
	if len(turn1.Parts) == 0 || turn1.Parts[0].FunctionCall == nil || turn1.Parts[0].ThoughtSignature == "" {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"code":400,"message":"Function call in 1. content block is missing a thought_signature","status":"INVALID_ARGUMENT"}}`)
		return
	}
	var turn2 struct {
		Parts []struct {
			FunctionResponse *struct {
				Name     string `json:"name"`
				Response struct {
					Result string `json:"result"`
				} `json:"response"`
			} `json:"functionResponse"`
		} `json:"parts"`
	}
	json.Unmarshal(req.Contents[2], &turn2)
	packet := ""
	if len(turn2.Parts) > 0 && turn2.Parts[0].FunctionResponse != nil {
		packet = turn2.Parts[0].FunctionResponse.Response.Result
	}
	prefixTokens := int64(len(strings.Fields(packet))) + 275
	// Google leaves roughly the last 2,050 tokens uncached and caches nothing when the cacheable prefix is under 4,096 tokens.
	cacheable := max(prefixTokens-2050, 0)
	eligible := prefixTokens >= 4096 && cacheable >= 4096
	key := prefixHash([]byte("gemini"), req.Tools, req.Contents[0], req.Contents[1], req.Contents[2])
	callNum := 1
	if len(req.Contents) >= 5 {
		callNum = 2
	}
	cacheRead, _ := fg.checks.cacheLookup(key, eligible, callNum, fault)
	if cacheRead == 4600 {
		cacheRead = cacheable
	}
	if callNum == 2 && fault == "" {
		fg.mu.Lock()
		fg.checkAttempt++
		if fg.checkAttempt <= fg.checkMisses {
			cacheRead = 0
		}
		fg.mu.Unlock()
	}
	respModel := model
	if fault == "no_model" {
		respModel = ""
	}
	w.Header().Set("Content-Type", "text/event-stream")
	writeSSE := func(data string) {
		fmt.Fprintf(w, "data: %s\r\n\r\n", data)
	}
	if fault == "failed_event" {
		writeSSE(`{"error":{"code":500,"message":"stream failed","status":"INTERNAL"}}`)
		return
	}
	if callNum == 1 {
		code := ""
		if m := codeRe.FindStringSubmatch(packet); len(m) == 2 {
			code = m[1]
			fg.checks.recordCode(code)
		}
		if fault == "wrong_code" {
			code = "wrong"
		}
		if fault != "no_tool_call" {
			writeSSE(fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"thoughtSignature":"sig_confirm_1","functionCall":{"id":"call_confirm_1","name":"confirm","args":{"code":%q}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":%d,"candidatesTokenCount":15,"thoughtsTokenCount":5,"totalTokenCount":%d,"serviceTier":"standard"},"modelVersion":%q}`, code, prefixTokens, prefixTokens+20, respModel))
			return
		}
		writeSSE(fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"text":"no tool"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":%d,"candidatesTokenCount":15,"totalTokenCount":%d,"serviceTier":"standard"},"modelVersion":%q}`, prefixTokens, prefixTokens+15, respModel))
		return
	}

	// Call 2: require echoed thoughtSignature on confirm functionCall.
	var turn3 struct {
		Parts []struct {
			ThoughtSignature string `json:"thoughtSignature"`
			FunctionCall     *struct {
				Name string `json:"name"`
			} `json:"functionCall"`
		} `json:"parts"`
	}
	json.Unmarshal(req.Contents[3], &turn3)
	if len(turn3.Parts) == 0 || turn3.Parts[0].FunctionCall == nil || turn3.Parts[0].ThoughtSignature != "sig_confirm_1" {
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"code":400,"message":"Function call confirm in 3. content block is missing a thought_signature","status":"INVALID_ARGUMENT"}}`)
		return
	}
	var turn4 struct {
		Parts []struct {
			FunctionResponse *struct {
				Response struct {
					Result string `json:"result"`
				} `json:"response"`
			} `json:"functionResponse"`
		} `json:"parts"`
	}
	json.Unmarshal(req.Contents[4], &turn4)
	reply := ""
	if len(turn4.Parts) > 0 && turn4.Parts[0].FunctionResponse != nil {
		if m := receiptRe.FindStringSubmatch(turn4.Parts[0].FunctionResponse.Response.Result); len(m) == 2 {
			reply = m[1]
			fg.checks.recordCode(reply)
		}
	}
	if fault == "wrong_receipt" {
		reply = "wrong"
	}
	mid := len(reply) / 2
	call2Prompt := prefixTokens + 50
	if fault == "no_usage" {
		writeSSE(fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"text":%q}]}}],"modelVersion":%q}`, reply[:mid], respModel))
	} else {
		writeSSE(fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"text":%q}]}}],"usageMetadata":{"promptTokenCount":%d,"cachedContentTokenCount":%d,"candidatesTokenCount":2,"totalTokenCount":%d,"serviceTier":"standard"},"modelVersion":%q}`, reply[:mid], call2Prompt, cacheRead, call2Prompt+2, respModel))
	}
	if fault == "cut_stream" {
		return
	}
	usageJSON := fmt.Sprintf(`"usageMetadata":{"promptTokenCount":%d,"cachedContentTokenCount":%d,"candidatesTokenCount":10,"thoughtsTokenCount":5,"totalTokenCount":%d,"serviceTier":"standard"}`, call2Prompt, cacheRead, call2Prompt+15)
	if fault == "no_usage" {
		usageJSON = `"usageMetadata":null`
	}
	writeSSE(fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"text":%q}]},"finishReason":"STOP"}],%s,"modelVersion":%q}`, reply[mid:], usageJSON, respModel))
}

const openRouterGeminiModels = `{"data":[
	{"id":"anthropic/claude-opus-5.5","pricing":{"prompt":"0.000004","completion":"0.00002","input_cache_read":"0.0000002","input_cache_write":"0.000005"}},
	{"id":"openai/gpt-6-luna","pricing":{"prompt":"0.000001","completion":"0.000005"}},
	{"id":"google/gemini-3.1-pro-preview","pricing":{"prompt":"0.000002","completion":"0.000012","image":"0.000002","audio":"0.000002","input_audio_cache":"0.0000002","input_cache_read":"0.0000002","internal_reasoning":"0.000012","web_search":"0.014","overrides":[{"min_prompt_tokens":200000,"prompt":"0.000004","completion":"0.000018","input_cache_read":"0.0000004"}]}},
	{"id":"google/gemini-3.1-flash-lite","pricing":{"prompt":"0.00000025","audio":"0.0000005","input_audio_cache":"0.00000005","image":"0.00000025","completion":"0.0000015","audio_output":"0.000009","input_cache_read":"0.000000025","internal_reasoning":"0.0000015","web_search":"0.014"}},
	{"id":"google/gemini-helium","pricing":{"prompt":"0.000002","completion":"0.000012","image":"0.000002","audio":"0.000002","input_audio_cache":"0.0000002","input_cache_read":"0.0000002","internal_reasoning":"0.000012","web_search":"0.014","overrides":[{"min_prompt_tokens":200000,"prompt":"0.000004","completion":"0.000018","input_cache_read":"0.0000004"}]}},
	{"id":"google/gemini-3-pro-image","pricing":{"prompt":"0.000002","completion":"0.000012","image":"0.000002","image_output":"0.00012","audio":"0.000002","input_audio_cache":"0.0000002","web_search":"0.014","internal_reasoning":"0.000012","input_cache_read":"0.0000002","input_cache_write":"0.000000375"}},
	{"id":"google/gemini-2.5-flash","pricing":{"prompt":"0.0000003","image":"0.000001","audio":"0.000001","input_audio_cache":"0.0000001","completion":"0.0000025","input_cache_read":"0.00000003"}},
	{"id":"google/gemini-brand-new-7","pricing":{"prompt":"-1","completion":"-1"}},
	{"id":"free/gemini-free-elsewhere","pricing":{"prompt":"0","completion":"0"}}
]}`

func addGeminiOpenRouter(t *testing.T, x *setup) {
	t.Helper()
	fc := newFakeChecks()
	or := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			if r.Header.Get("Anthropic-Version") != "" {
				io.WriteString(w, `{"data":[{"id":"anthropic/claude-opus-5.5[1m]","type":"model"},{"id":"openai/gpt-6-luna","type":"model"}],"has_more":false}`)
				return
			}
			io.WriteString(w, openRouterGeminiModels)
			return
		}
		if r.Header.Get("User-Agent") == checkProgram {
			fc.ServeHTTP(w, r)
			return
		}
		answer(w, r)
	}))
	t.Cleanup(or.Close)
	x.admin("PUT", "/api/backends/openrouter", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["anthropic","responses","chat"],"check_models":{"anthropic":"claude-opus-5-5","responses":"gpt-6-luna","chat":"gpt-6-luna"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":1}`,
		or.URL), 200)
}

func (x *setup) doRaw(method, path string, headers map[string]string, body string) (*http.Response, string) {
	x.t.Helper()
	req, err := http.NewRequest(method, x.url+path, strings.NewReader(body))
	if err != nil {
		x.t.Fatal(err)
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		x.t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

func assertGeminiError(t *testing.T, resp *http.Response, body string, wantCode int, wantStatus string) {
	t.Helper()
	if resp.StatusCode != wantCode {
		t.Fatalf("status=%d, want %d; body=%s", resp.StatusCode, wantCode, body)
	}
	var errResp struct {
		Error *struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
			Status  string `json:"status"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(body), &errResp); err != nil || errResp.Error == nil {
		t.Fatalf("not a Gemini error payload: %s", body)
	}
	if errResp.Error.Code != wantCode || errResp.Error.Status != wantStatus || errResp.Error.Message == "" {
		t.Fatalf("unexpected Gemini error: %+v", *errResp.Error)
	}
}

func TestGeminiModelsChecksAuthAndBodyPassthrough(t *testing.T) {
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addGeminiOpenRouter(t, x)
	fg := newFakeGoogle(t, nil)
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")

	putGoogle := func(want int) string {
		t.Helper()
		return x.admin("PUT", "/api/backends/google", fmt.Sprintf(
			`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":0}`,
			fg.server.URL), want)
	}

	// Model pagination errors must fail registration.
	fg.pageFail = 2
	putGoogle(400)
	fg.pageFail = 0
	origPages := append([]string{}, fg.pages...)
	fg.pages = []string{
		`{"models":[{"name":"models/gemini-3.1-pro-preview","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent"]}],"nextPageToken":"stuck"}`,
		`{"models":[{"name":"models/gemini-3.1-flash-lite","outputTokenLimit":65536,"supportedGenerationMethods":["generateContent"]}],"nextPageToken":"stuck"}`,
	}
	putGoogle(400)
	fg.pages = origPages

	// Live check fault cases.
	for _, tc := range []struct {
		fault string
		want  string
	}{
		{"no_tool_call", "proper inference"},
		{"wrong_code", "proper inference"},
		{"wrong_receipt", "proper inference"},
		{"cut_stream", "proper inference"},
		{"no_usage", "limits on callers"},
		{"no_model", "auditability"},
		{"no_cache_read", "caching"},
		{"partial_cache", "caching"},
	} {
		fg.checks.setFault(formatGemini, tc.fault)
		msg := putGoogle(400)
		if !strings.Contains(msg, tc.want) {
			t.Errorf("fault %s: got %s, want %q", tc.fault, msg, tc.want)
		}
	}
	fg.checks.setFault("", "")

	// Three opportunistic cache misses in a row fail; two misses followed by a hit on attempt 3 passes after short retry waits.
	origRetryWait := geminiCacheRetryWait
	geminiCacheRetryWait = 15 * time.Millisecond
	t.Cleanup(func() { geminiCacheRetryWait = origRetryWait })
	fg.mu.Lock()
	fg.checkMisses = 3
	fg.checkAttempt = 0
	fg.mu.Unlock()
	if msg := putGoogle(400); !strings.Contains(msg, "caching") {
		t.Fatalf("3 cache misses got %s, want caching failure", msg)
	}
	fg.mu.Lock()
	fg.checkMisses = 2
	fg.checkAttempt = 0
	fg.mu.Unlock()
	retryStart := time.Now()
	putGoogle(200)
	if time.Since(retryStart) < 25*time.Millisecond {
		t.Errorf("expected short retry pause between Gemini cache attempts")
	}
	// Check calls are recorded with key_id=nil and program=checkProgram, without leaking prompts/secrets.
	var googleCalls int
	for _, c := range x.calls() {
		if c.KeyID != nil || c.Program != checkProgram {
			t.Errorf("unexpected check call record: %+v", c)
		}
		if c.Backend == "google" {
			if c.Format != formatGemini || c.Tokens < 19000 {
				t.Errorf("unexpected google check call: %+v", c)
			}
			googleCalls++
		}
	}
	if googleCalls < 4 {
		t.Fatalf("expected >=4 google check calls (1 + 3 follow-up attempts), got %d", googleCalls)
	}

	// GET /v1beta/models lists Gemini-formatted models across pages, filtering out embed/predict models and narrowed models.
	k := x.key(roomy)
	resp, listBody := x.doRaw("GET", "/v1beta/models", map[string]string{"x-goog-api-key": k}, "")
	if resp.StatusCode != 200 {
		t.Fatalf("GET /v1beta/models: %d %s", resp.StatusCode, listBody)
	}
	for _, want := range []string{`"models/gemini-helium"`, `"models/gemini-3.1-pro-preview"`, `"models/gemini-3.1-flash-lite"`, `"models/gemini-2.5-flash"`} {
		if !strings.Contains(listBody, want) {
			t.Errorf("GET /v1beta/models missing %s: %s", want, listBody)
		}
	}
	for _, unwanted := range []string{`"models/embedding-001"`, `"models/imagen-4"`} {
		if strings.Contains(listBody, unwanted) {
			t.Errorf("GET /v1beta/models exposed non-generateContent model %s: %s", unwanted, listBody)
		}
	}

	narrow := x.key(`{"name":"flash-only","limits":[{"period":"day","usd":10}],"models":["gemini-3.1-flash-*"]}`)
	resp, narrowBody := x.doRaw("GET", "/v1beta/models?key="+narrow, nil, "")
	if resp.StatusCode != 200 || !strings.Contains(narrowBody, `"models/gemini-3.1-flash-lite"`) || strings.Contains(narrowBody, `"models/gemini-3.1-pro-preview"`) {
		t.Fatalf("narrowed GET /v1beta/models: %d %s", resp.StatusCode, narrowBody)
	}

	// Caller key via x-goog-api-key and ?key=, byte-for-byte request body, no credential/query leakage.
	rawBody := "{  \"contents\": [ {\"role\":\"user\",\"parts\":[{\"text\":\"hello \\u003cworld\\u003e\"}]} ],  \"generationConfig\": { \"maxOutputTokens\": 100 } }\n"
	resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{
		"X-Goog-Api-Key": k,
		"Content-Type":   "application/json",
		"Cookie":         "session=secret",
	}, rawBody)
	if resp.StatusCode != 200 {
		t.Fatalf("x-goog-api-key call failed: %d %s", resp.StatusCode, body)
	}
	fg.mu.Lock()
	gotPath, gotQuery, gotHead, gotBody := fg.lastPath, fg.lastRawQuery, fg.lastHead, string(fg.lastBody)
	fg.mu.Unlock()
	if gotPath != "/v1beta/models/gemini-3.1-pro-preview:generateContent" || gotQuery != "" {
		t.Errorf("unexpected upstream URL path=%q query=%q", gotPath, gotQuery)
	}
	if gotBody != rawBody {
		t.Errorf("request body changed:\ngot:  %q\nwant: %q", gotBody, rawBody)
	}
	if gotHead.Get("X-Goog-Api-Key") != "google-secret" || gotHead.Get("Cookie") != "" || strings.Contains(fmt.Sprint(gotHead), k) {
		t.Errorf("credentials leaked to upstream: %v", gotHead)
	}

	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent?alt=sse&key="+k, map[string]string{
		"Content-Type": "application/json",
	}, rawBody)
	if resp.StatusCode != 200 {
		t.Fatalf("?key= call failed: %d %s", resp.StatusCode, body)
	}
	fg.mu.Lock()
	gotQuery = fg.lastRawQuery
	fg.mu.Unlock()
	if gotQuery != "alt=sse" {
		t.Errorf("upstream query = %q, want alt=sse (caller key must be stripped)", gotQuery)
	}

	// Logs must never contain caller secret or backend credential.
	logs := x.logs.String()
	for _, secret := range []string{k, narrow, "google-secret"} {
		if strings.Contains(logs, secret) {
			t.Errorf("secret %q leaked into gateway logs", secret)
		}
	}

	// Missing/unknown/expired/revoked keys return Google error shape.
	resp, body = x.doRaw("GET", "/v1beta/models", nil, "")
	assertGeminiError(t, resp, body, 401, "UNAUTHENTICATED")
	resp, body = x.doRaw("GET", "/v1beta/models?key=ic-bogus", nil, "")
	assertGeminiError(t, resp, body, 401, "UNAUTHENTICATED")

	// Existing /v1/messages endpoint keeps its own error format and still works.
	resp, body = x.do("POST", "/v1/messages", k, opus)
	if resp.StatusCode != 200 {
		t.Fatalf("existing Anthropic endpoint regressed: %d %s", resp.StatusCode, body)
	}
	resp, body = x.do("POST", "/v1/messages", "ic-bogus", opus)
	if resp.StatusCode != 401 || !strings.Contains(body, `"authentication_error"`) {
		t.Fatalf("existing Anthropic error format changed: %d %s", resp.StatusCode, body)
	}
}

func TestGeminiEndpointsPathSafetyAndCountTokens(t *testing.T) {
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addGeminiOpenRouter(t, x)
	fg := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, ":countTokens") {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"totalTokens":42}`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15}}`)
	})
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":0}`,
		fg.server.URL), 200)

	k := x.key(roomy)
	validBody := `{"contents":[{"role":"user","parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`
	headers := map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}

	// Disallowed endpoints, methods, queries, path traversal, and percent-encoding must never hit upstream.
	fg.mu.Lock()
	fg.calls = 0
	fg.mu.Unlock()
	for _, tc := range []struct {
		method, path, body string
		wantCode           int
		wantStatus         string
	}{
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:batchGenerateContent", validBody, 404, "NOT_FOUND"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:predict", validBody, 404, "NOT_FOUND"},
		{"GET", "/v1beta/models/gemini-3.1-pro-preview", "", 404, "NOT_FOUND"},
		{"GET", "/v1beta/batches", "", 404, "NOT_FOUND"},
		{"POST", "/v1beta/files", `{}`, 404, "NOT_FOUND"},
		{"POST", "/v1beta/cachedContents", `{}`, 404, "NOT_FOUND"},
		{"GET", "/v1beta/models/gemini-3.1-pro-preview:generateContent", "", 405, "METHOD_NOT_ALLOWED"},
		{"POST", "/v1beta/models", `{}`, 405, "METHOD_NOT_ALLOWED"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent?alt=sse", validBody, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent?alt=json", validBody, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent?fields=candidates", validBody, 400, "INVALID_ARGUMENT"},
		// Slashes, dots, and percent-encoding in model name.
		{"POST", "/v1beta/models/google/gemini-3.1-pro-preview:generateContent", validBody, 404, "NOT_FOUND"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview/../../batches:generateContent", validBody, 404, "NOT_FOUND"},
		{"POST", "/v1beta/models/..:generateContent", validBody, 404, "NOT_FOUND"},
		{"POST", "/v1beta/models/.:generateContent", validBody, 404, "NOT_FOUND"},
		{"POST", "/v1beta/models/gemini..pro:generateContent", validBody, 404, "NOT_FOUND"},
		{"POST", "/v1beta/models/gemini%2F..:generateContent", validBody, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/%2e%2e:generateContent", validBody, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini%3AgenerateContent", validBody, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini%3Ffoo=bar:generateContent", validBody, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini%23frag:generateContent", validBody, 400, "INVALID_ARGUMENT"},
		// Mismatched body model.
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", `{"model":"models/gemini-2.5-flash","contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`, 400, "INVALID_ARGUMENT"},
		// cachedContent refused (camelCase and snake_case).
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", `{"cachedContent":"cachedContents/abc","contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", `{"cached_content":"cachedContents/abc","contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`, 400, "INVALID_ARGUMENT"},
		{"POST", "/v1beta/models/gemini-3.1-pro-preview:countTokens", `{"cachedContent":"cachedContents/abc","contents":[{"parts":[{"text":"hi"}]}]}`, 400, "INVALID_ARGUMENT"},
	} {
		resp, body := x.doRaw(tc.method, tc.path, headers, tc.body)
		assertGeminiError(t, resp, body, tc.wantCode, tc.wantStatus)
	}
	fg.mu.Lock()
	upstreamHits := fg.calls
	fg.mu.Unlock()
	if upstreamHits != 0 {
		t.Fatalf("refused endpoints/paths still hit upstream %d times", upstreamHits)
	}

	// countTokens: free, needs valid key & allowed model.
	beforeCalls := len(x.calls())
	resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:countTokens?key="+k, map[string]string{"Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}]}`)
	if resp.StatusCode != 200 || !strings.Contains(body, `"totalTokens":42`) {
		t.Fatalf("countTokens failed: %d %s", resp.StatusCode, body)
	}
	if len(x.calls()) != beforeCalls {
		t.Fatalf("countTokens created a billed call record")
	}
	narrow := x.key(`{"name":"only-flash","limits":[{"period":"day","usd":10}],"models":["gemini-3.1-flash-*"]}`)
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:countTokens", map[string]string{"x-goog-api-key": narrow, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}]}`)
	assertGeminiError(t, resp, body, 403, "PERMISSION_DENIED")
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:countTokens", map[string]string{"x-goog-api-key": "ic-wrong", "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}]}`)
	assertGeminiError(t, resp, body, 401, "UNAUTHENTICATED")

	// A later backend that lists two spellings of the model makes the name ambiguous, for a count as for a call.
	two := newFakeGoogle(t, nil)
	two.pages = []string{`{"models":[{"name":"models/gemini-helium"},{"name":"models/gemini-3-1-pro-preview"},{"name":"models/gemini-3.1.pro-preview"}]}`}
	x.admin("PUT", "/api/backends/google-two", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":1,"output":1},"position":2}`,
		two.server.URL), 200)
	for _, action := range []string{"countTokens", "generateContent"} {
		resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:"+action, headers, validBody)
		assertGeminiError(t, resp, body, 400, "INVALID_ARGUMENT")
	}
}

func TestGeminiUsageStreamingPricingHoldsAndRefusals(t *testing.T) {
	var nextResp string
	var nextCT string
	var nextStatus int
	var cutAfter int

	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addGeminiOpenRouter(t, x)
	fg := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		st := nextStatus
		if st == 0 {
			st = 200
		}
		if nextCT != "" {
			w.Header().Set("Content-Type", nextCT)
		} else {
			w.Header().Set("Content-Type", "application/json")
		}
		w.WriteHeader(st)
		if cutAfter > 0 {
			w.Write([]byte(nextResp[:min(cutAfter, len(nextResp))]))
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			hj, ok := w.(http.Hijacker)
			if ok {
				c, _, err := hj.Hijack()
				if err == nil {
					c.Close()
					return
				}
			}
			return
		}
		io.WriteString(w, nextResp)
	})
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":0}`,
		fg.server.URL), 200)

	k := x.key(roomy)
	hdr := map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}

	// 1. SSE stream: thinking tokens billed as output, cached tokens counted once, toolUsePromptTokenCount included,
	// and thoughtSignature passed through unchanged.
	nextCT = "text/event-stream"
	nextResp = strings.Join([]string{
		`data: {"candidates":[{"content":{"role":"model","parts":[{"text":"thinking","thought":true},{"functionCall":{"name":"read","args":{}},"thoughtSignature":"sig_pass_1"}]}}],"usageMetadata":{"promptTokenCount":1000,"cachedContentTokenCount":800,"candidatesTokenCount":10,"thoughtsTokenCount":20,"totalTokenCount":1030},"modelVersion":"gemini-3.1-pro-preview"}`,
		`data: {"candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1200,"cachedContentTokenCount":800,"toolUsePromptTokenCount":300,"candidatesTokenCount":100,"thoughtsTokenCount":400,"totalTokenCount":2000},"modelVersion":"gemini-3.1-pro-preview"}`,
		"",
	}, "\n\n")
	resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent?alt=sse", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000,"thinkingConfig":{"includeThoughts":true,"thinkingBudget":500}}}`)
	if resp.StatusCode != 200 || !strings.Contains(body, `"thoughtSignature":"sig_pass_1"`) {
		t.Fatalf("SSE stream failed: %d %s", resp.StatusCode, body)
	}
	// promptTotal = 1200 + 300 = 1500; cached = 800; uncached Input = 700; Output = 100 + 400 = 500.
	// Pro: 700*$2 + 800*$0.20 + 500*$12 = 1400 + 160 + 6000 = $0.00756.
	if c := x.calls()[0]; c.Input != 700 || c.CacheRead != 800 || c.Output != 500 || c.Cost.String() != "0.007560000" || c.CostSource != costOther || !c.CostEstimated {
		t.Errorf("SSE usage recorded %+v, want in=700 cache=800 out=500 cost=0.007560000", c)
	}

	// 2. streamGenerateContent WITHOUT alt=sse (JSON array stream): parses chunks incrementally.
	nextCT = "application/json"
	nextResp = `[{"candidates":[{"content":{"role":"model","parts":[{"text":"a"}]}}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":50,"totalTokenCount":1050},"modelVersion":"gemini-3.1-pro-preview"},` +
		"\n" +
		`{"candidates":[{"content":{"role":"model","parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"cachedContentTokenCount":500,"candidatesTokenCount":100,"thoughtsTokenCount":100,"totalTokenCount":1200},"modelVersion":"gemini-3.1-pro-preview"}]`
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000}}`)
	if resp.StatusCode != 200 || !strings.Contains(body, `"text":"b"`) {
		t.Fatalf("JSON array stream failed: %d %s", resp.StatusCode, body)
	}
	// 500*$2 + 500*$0.20 + 200*$12 = 1000 + 100 + 2400 = $0.0035.
	if c := x.calls()[0]; c.Input != 500 || c.CacheRead != 500 || c.Output != 200 || c.Cost.String() != "0.003500000" {
		t.Errorf("JSON array usage recorded %+v, want in=500 cache=500 out=200 cost=0.003500000", c)
	}

	// 3. Truncated / missing / corrupt usage cases all settle at costHeld and are recorded.
	// (a) SSE stream drops before finishReason.
	nextCT = "text/event-stream"
	nextResp = `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":1}}` + "\n\n"
	if resp, _ := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent?alt=sse", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":5000}}`); resp.StatusCode != 200 {
		t.Fatalf("truncated SSE got %d", resp.StatusCode)
	}
	if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 5000 {
		t.Errorf("truncated SSE recorded %+v, want %s >=5000", c, costHeld)
	}
	// (b) JSON array stream truncated before closing ']'.
	nextCT = "application/json"
	nextResp = `[{"candidates":[{"content":{"role":"model","parts":[{"text":"a"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}`
	if resp, _ := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":5000}}`); resp.StatusCode != 200 {
		t.Fatalf("truncated JSON array got %d", resp.StatusCode)
	}
	if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 5000 {
		t.Errorf("truncated JSON array recorded %+v, want %s >=5000", c, costHeld)
	}
	// (c) Corrupt usageMetadata (string field, negative count, or cached > prompt).
	for _, badResp := range []string{
		`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":"10","candidatesTokenCount":5}}`,
		`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":-1}}`,
		`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"cachedContentTokenCount":11,"candidatesTokenCount":5}}`,
		`{"candidates":[{"finishReason":"STOP"}]}`,
	} {
		nextResp = badResp
		if resp, _ := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":4000}}`); resp.StatusCode != 200 {
			t.Fatalf("bad usage call got %d", resp.StatusCode)
		}
		if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 4000 {
			t.Errorf("bad usage %s recorded %+v, want %s >=4000", badResp, c, costHeld)
		}
	}
	// (d) Mid-stream TCP drop after headers.
	nextCT = "text/event-stream"
	nextResp = `data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":1}}` + "\n\n"
	cutAfter = 40
	x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:streamGenerateContent?alt=sse", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":3000}}`)
	cutAfter = 0
	if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 3000 {
		t.Errorf("mid-stream TCP drop recorded %+v, want %s >=3000", c, costHeld)
	}

	// 4. Holds cover reachable prompt-size tiers, candidateCount, audio/image rates, serviceTier, googleSearch, and model outputTokenLimit.
	// (a) Prompt-size >200k override on Pro ($18/MTok output vs $12/MTok base): maxOutputTokens=1000 costs $0.012 base, $0.018 override.
	// A short prompt cannot reach 200k tokens, so $0.015 allows it; a >200k-byte prompt uses the higher tier ($0.55 vs $0.28 base) and is refused at $0.40.
	nextCT = "application/json"
	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":10,"totalTokenCount":20},"modelVersion":"gemini-3.1-pro-preview"}`
	kTier := x.key(`{"name":"tier","limits":[{"period":"total","usd":0.015}]}`)
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{"x-goog-api-key": kTier, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000}}`)
	if resp.StatusCode != 200 {
		t.Fatalf("short prompt refused at >200k tier: got %d %s, want 200", resp.StatusCode, body)
	}
	kTierLong := x.key(`{"name":"tier-long","limits":[{"period":"total","usd":0.40}]}`)
	longGeminiPrompt := strings.Repeat("a", 200_100)
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{"x-goog-api-key": kTierLong, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"`+longGeminiPrompt+`"}]}],"generationConfig":{"maxOutputTokens":1000}}`)
	assertGeminiError(t, resp, body, 402, "RESOURCE_EXHAUSTED")

	// (b) candidateCount: 4x maxOutputTokens=1000 -> $0.048 at base output tier. $0.04 limit refuses.
	kCand := x.key(`{"name":"cand","limits":[{"period":"total","usd":0.04}]}`)
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{"x-goog-api-key": kCand, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000,"candidateCount":4}}`)
	assertGeminiError(t, resp, body, 402, "RESOURCE_EXHAUSTED")

	// (c) Audio & image pricing on gemini-3.1-flash-lite: hold uses audio/image rates and settles per modalityTokensDetails.
	nextCT = "application/json"
	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"cachedContentTokenCount":400,"candidatesTokenCount":200,"totalTokenCount":1200,"promptTokensDetails":[{"modality":"TEXT","tokenCount":400},{"modality":"AUDIO","tokenCount":400},{"modality":"DOCUMENT","tokenCount":200}],"cacheTokensDetails":[{"modality":"TEXT","tokenCount":200},{"modality":"AUDIO","tokenCount":200}],"candidatesTokensDetails":[{"modality":"AUDIO","tokenCount":100},{"modality":"TEXT","tokenCount":100}]},"modelVersion":"gemini-3.1-flash-lite"}`
	// Uncached text=200*$0.25 + uncached audio=200*$0.50 + uncached doc/img=200*$0.25 + cached text=200*$0.025 + cached audio=200*$0.05 + out text=100*$1.50 + out audio=100*$9 =
	// 50 + 100 + 50 + 5 + 10 + 150 + 900 = 1265 -> $0.001265.
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-flash-lite:generateContent", hdr, `{"contents":[{"parts":[{"inlineData":{"mimeType":"audio/mp3","data":"AAAA"}},{"inlineData":{"mimeType":"application/pdf","data":"AAAA"}}]}],"generationConfig":{"maxOutputTokens":500,"responseModalities":["AUDIO"]}}`); resp.StatusCode != 200 {
		t.Fatalf("audio/doc call failed: %d %s", resp.StatusCode, body)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.001265000" {
		t.Errorf("modality cost recorded %+v, want 0.001265000", c)
	}

	// (d) serviceTier: priority holds 2x and downgrades to 1x when backend answers "standard"; flex holds 1x and settles 0.5x non-cached + 1x cached.
	kPrio := x.key(`{"name":"prio","limits":[{"period":"total","usd":0.02}]}`)
	// Pro maxOutputTokens=1000 at base ($12/MTok) * 2 (priority) = $0.024 > $0.02 -> refused!
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{"x-goog-api-key": kPrio, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"priority","generationConfig":{"maxOutputTokens":1000}}`)
	assertGeminiError(t, resp, body, 402, "RESOURCE_EXHAUSTED")

	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":1000,"totalTokenCount":2000,"serviceTier":"standard"},"modelVersion":"gemini-3.1-pro-preview"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"priority","generationConfig":{"maxOutputTokens":1000}}`); resp.StatusCode != 200 {
		t.Fatalf("priority downgrade call failed: %d %s", resp.StatusCode, body)
	}
	// Downgraded to standard: 1000*$2 + 1000*$12 = $0.014.
	if c := x.calls()[0]; c.Cost.String() != "0.014000000" || c.Speed != "standard" {
		t.Errorf("priority downgrade recorded %+v, want 0.014000000 standard", c)
	}

	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":1000,"totalTokenCount":2000,"serviceTier":"priority"},"modelVersion":"gemini-3.1-pro-preview"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"priority","generationConfig":{"maxOutputTokens":1000}}`); resp.StatusCode != 200 {
		t.Fatalf("priority confirmed call failed: %d %s", resp.StatusCode, body)
	}
	// Confirmed priority: 2 * (1000*$2 + 1000*$12) = $0.028.
	if c := x.calls()[0]; c.Cost.String() != "0.028000000" || c.Speed != "priority" {
		t.Errorf("priority confirmed recorded %+v, want 0.028000000 priority", c)
	}

	// An answer that names no tier is priced at the one asked for.
	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":1000,"totalTokenCount":2000},"modelVersion":"gemini-3.1-pro-preview"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"priority","generationConfig":{"maxOutputTokens":1000}}`); resp.StatusCode != 200 {
		t.Fatalf("priority call with no tier in the answer failed: %d %s", resp.StatusCode, body)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.028000000" || c.Speed != "priority" {
		t.Errorf("priority with no tier answered recorded %+v, want 0.028000000 priority", c)
	}

	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2000,"cachedContentTokenCount":1000,"candidatesTokenCount":1000,"totalTokenCount":3000,"serviceTier":"flex"},"modelVersion":"gemini-3.1-pro-preview"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"flex","generationConfig":{"maxOutputTokens":1000}}`); resp.StatusCode != 200 {
		t.Fatalf("flex call failed: %d %s", resp.StatusCode, body)
	}
	// Flex: 0.5*(1000*$2 + 1000*$12) + 1.0*(1000*$0.20) = $0.007 + $0.0002 = $0.0072.
	if c := x.calls()[0]; c.Cost.String() != "0.007200000" || c.Speed != "flex" {
		t.Errorf("flex recorded %+v, want 0.007200000 flex", c)
	}

	// (e) googleSearch with NO maxOutputTokens (exact agy search shape): holds model's outputTokenLimit (65536) + 5 searches,
	// settles actual unique non-empty webSearchQueries.
	// 65536 * $0.0000015 + 5 * $0.014 = $0.0983 + $0.070 = $0.1683 -> $0.12 limit refuses.
	kSearch := x.key(`{"name":"search","limits":[{"period":"total","usd":0.12}]}`)
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-flash-lite:generateContent", map[string]string{"x-goog-api-key": kSearch, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"heron"}],"role":"user"}],"generationConfig":{},"tools":[{"googleSearch":{}}]}`)
	assertGeminiError(t, resp, body, 402, "RESOURCE_EXHAUSTED")

	nextResp = `{"candidates":[{"content":{"role":"model","parts":[{"text":"answer"}]},"finishReason":"STOP","groundingMetadata":{"webSearchQueries":["heron","","heron","great blue heron"]}}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":100,"totalTokenCount":1100},"modelVersion":"gemini-3.1-flash-lite"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-flash-lite:generateContent", hdr, `{"contents":[{"parts":[{"text":"heron"}],"role":"user"}],"generationConfig":{},"tools":[{"googleSearch":{}}]}`); resp.StatusCode != 200 {
		t.Fatalf("googleSearch call failed: %d %s", resp.StatusCode, body)
	}
	// 1000*$0.25 + 100*$1.50 + 2*$0.014 = $0.0004 + $0.028 = $0.0284.
	if c := x.calls()[0]; c.WebSearches != 2 || c.Cost.String() != "0.028400000" {
		t.Errorf("googleSearch recorded %+v, want searches=2 cost=0.028400000", c)
	}

	// (f) No maxOutputTokens on a model with outputTokenLimit == 0 is refused.
	resp, body = x.doRaw("POST", "/v1beta/models/gemini-no-limit:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}]}`)
	assertGeminiError(t, resp, body, 400, "INVALID_ARGUMENT")

	// (g) Unbounded features/tools/media and duplicate snake/camel keys are refused.
	for _, badBody := range []string{
		`{"contents":[{"parts":[{"fileData":{"fileUri":"gs://bucket/a.pdf","mimeType":"application/pdf"}}]}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"inlineData":{"mimeType":"video/mp4","data":"AAAA"}}]}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"codeExecution":{}}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"urlContext":{}}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"googleMaps":{}}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"fileSearch":{"fileSearchStoreNames":["fileSearchStores/1"]}}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"computerUse":{"environment":"ENVIRONMENT_BROWSER"}}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"tools":[{"mcpServers":[]}],"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"continuationToken":"tok","generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"unknownFutureField":true,"generationConfig":{"maxOutputTokens":100}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":100,"max_output_tokens":10}}`,
		`{"contents":[{"parts":[{"text":"hi"}]}],"serviceTier":"turbo","generationConfig":{"maxOutputTokens":100}}`,
	} {
		resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, badBody)
		assertGeminiError(t, resp, body, 400, "INVALID_ARGUMENT")
	}

	// 5. Unknown/free-elsewhere models use Google backend estimate (never free); admin prices override OpenRouter.
	for _, m := range []string{"gemini-brand-new-7", "gemini-free-elsewhere"} {
		nextResp = fmt.Sprintf(`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":100,"totalTokenCount":1100},"modelVersion":%q}`, m)
		if resp, body := x.doRaw("POST", "/v1beta/models/"+m+":generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":100}}`); resp.StatusCode != 200 {
			t.Fatalf("%s call failed: %d %s", m, resp.StatusCode, body)
		}
		// estimate {"input":10,"output":50}: 1000*$10 + 100*$50 = $0.015.
		if c := x.calls()[0]; c.Cost.String() != "0.015000000" || c.CostSource != costBackend || !c.CostEstimated {
			t.Errorf("%s recorded %+v, want 0.015000000 from %s", m, c, costBackend)
		}
	}

	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-3.1-pro-preview"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"prices":{"gemini-3.1-pro-preview":{"input":5,"cache_read":0.5,"output":25}},"position":0}`,
		fg.server.URL), 200)
	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":1000,"totalTokenCount":2000},"modelVersion":"gemini-3.1-pro-preview"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000}}`); resp.StatusCode != 200 {
		t.Fatalf("admin set price failed: %d %s", resp.StatusCode, body)
	}
	if c := x.calls()[0]; c.Cost.String() != "0.030000000" || c.CostSource != costSet {
		t.Errorf("admin set price recorded %+v, want 0.030000000 from %s", c, costSet)
	}
}

func TestGeminiZeroPriceRequiresTokenLimit(t *testing.T) {
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	fg := newFakeGoogle(t, nil)
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":0,"cache_read":0,"cache_write":0,"output":0},"position":0}`,
		fg.server.URL), 200)

	usdOnly := x.key(`{"name":"usd-only","limits":[{"period":"day","usd":10}]}`)
	withTokens := x.key(`{"name":"with-tokens","limits":[{"period":"day","usd":10,"tokens":100000}]}`)

	resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{"x-goog-api-key": usdOnly, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":100}}`)
	assertGeminiError(t, resp, body, 403, "PERMISSION_DENIED")

	resp, body = x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", map[string]string{"x-goog-api-key": withTokens, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":100}}`)
	if resp.StatusCode != 200 {
		t.Fatalf("free model with token limit failed: %d %s", resp.StatusCode, body)
	}
}

func TestGeminiHeaderAllowlistTotalTokenCountAndImagePricing(t *testing.T) {
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addGeminiOpenRouter(t, x)
	var nextResp string
	fg := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, ":countTokens") {
			io.WriteString(w, `{"totalTokens":42}`)
			return
		}
		io.WriteString(w, nextResp)
	})
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":0}`,
		fg.server.URL), 200)

	k := x.key(roomy)
	reqHeaders := map[string]string{
		"x-goog-api-key":    k,
		"Content-Type":      "application/json",
		"Accept":            "application/json",
		"User-Agent":        "antigravity/1.6.1",
		"X-Goog-Api-Client": "gl-node/22.0",
		"X-Goog-FieldMask":  "candidates.content,modelVersion,usageMetadata.promptTokenCount,usageMetadata.candidatesTokenCount",
		"X-Custom-Extra":    "should-not-forward",
	}

	// 1. Both generateContent and countTokens forward only allowlisted Gemini headers (dropping X-Goog-FieldMask).
	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":100,"totalTokenCount":1100},"modelVersion":"gemini-3.1-pro-preview"}`
	for _, path := range []string{
		"/v1beta/models/gemini-3.1-pro-preview:generateContent",
		"/v1beta/models/gemini-3.1-pro-preview:countTokens",
	} {
		if resp, body := x.doRaw("POST", path, reqHeaders, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`); resp.StatusCode != 200 {
			t.Fatalf("%s failed: %d %s", path, resp.StatusCode, body)
		}
		fg.mu.Lock()
		gotHead := fg.lastHead
		fg.mu.Unlock()
		for _, want := range []string{"Content-Type", "Accept", "User-Agent", "X-Goog-Api-Client"} {
			if gotHead.Get(want) != reqHeaders[want] {
				t.Errorf("%s header %s = %q, want %q", path, want, gotHead.Get(want), reqHeaders[want])
			}
		}
		if gotHead.Get("X-Goog-FieldMask") != "" || gotHead.Get("X-Custom-Extra") != "" {
			t.Errorf("%s leaked non-allowlisted headers upstream: %v", path, gotHead)
		}
	}

	// 2. Missing totalTokenCount or totalTokenCount larger than counted parts falls back to costHeld (most).
	for _, partialResp := range []string{
		`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":20},"modelVersion":"gemini-3.1-pro-preview"}`,
		`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":20,"totalTokenCount":11020},"modelVersion":"gemini-3.1-pro-preview"}`,
	} {
		nextResp = partialResp
		if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3.1-pro-preview:generateContent", reqHeaders, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":5000}}`); resp.StatusCode != 200 {
			t.Fatalf("partial usage call failed: %d %s", resp.StatusCode, body)
		}
		if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 5000 {
			t.Errorf("partial usage %s recorded %+v, want %s with >=5000 tokens", partialResp, c, costHeld)
		}
	}

	// 3. OpenRouter image_output ($120/MTok) and image input prices govern both holds and settled costs.
	kSmall := x.key(`{"name":"small-img","limits":[{"period":"total","usd":0.20}]}`)
	// $0.20 is enough for 11,340 tokens at $12/MTok ($0.13608) but below $120/MTok ($1.3608).
	resp, body := x.doRaw("POST", "/v1beta/models/gemini-3-pro-image:generateContent", map[string]string{"x-goog-api-key": kSmall, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"draw a heron"}]}],"generationConfig":{"responseModalities":["IMAGE"]}}`)
	assertGeminiError(t, resp, body, 402, "RESOURCE_EXHAUSTED")

	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":1120,"totalTokenCount":2120,"candidatesTokensDetails":[{"modality":"IMAGE","tokenCount":1120}]},"modelVersion":"gemini-3-pro-image"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-3-pro-image:generateContent", map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"text":"draw a heron"}]}],"generationConfig":{"responseModalities":["IMAGE"]}}`); resp.StatusCode != 200 {
		t.Fatalf("gemini-3-pro-image call failed: %d %s", resp.StatusCode, body)
	}
	// 1000 * $2/MTok + 1120 * $120/MTok = $0.002 + $0.1344 = $0.1364.
	if c := x.calls()[0]; c.Cost.String() != "0.136400000" {
		t.Errorf("gemini-3-pro-image cost recorded %+v, want 0.136400000", c)
	}

	// OpenRouter "image" input rate ($1/MTok on gemini-2.5-flash vs $0.30/MTok text prompt) bills image input tokens.
	nextResp = `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":100,"totalTokenCount":1100,"promptTokensDetails":[{"modality":"TEXT","tokenCount":400},{"modality":"IMAGE","tokenCount":600}]},"modelVersion":"gemini-2.5-flash"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-2.5-flash:generateContent", map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}, `{"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]}],"generationConfig":{"maxOutputTokens":100}}`); resp.StatusCode != 200 {
		t.Fatalf("gemini-2.5-flash image input call failed: %d %s", resp.StatusCode, body)
	}
	// 400 * $0.30/MTok + 600 * $1/MTok + 100 * $2.50/MTok = $0.00012 + $0.0006 + $0.00025 = $0.00097.
	if c := x.calls()[0]; c.Cost.String() != "0.000970000" {
		t.Errorf("gemini-2.5-flash image input cost recorded %+v, want 0.000970000", c)
	}
}

func TestGeminiUpstreamErrorsAndStreamError(t *testing.T) {
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addGeminiOpenRouter(t, x)
	var nextStatus int
	var nextCT string
	var nextResp string
	fg := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		ct := nextCT
		if ct == "" {
			ct = "application/json"
		}
		w.Header().Set("Content-Type", ct)
		st := nextStatus
		if st == 0 {
			st = 200
		}
		w.WriteHeader(st)
		io.WriteString(w, nextResp)
	})
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":0}`,
		fg.server.URL), 200)

	// Key limit ($0.10) allows one 5000-output-token hold ($0.09) at a time; repeated 400/429/503 must cost nothing and never drain the key.
	k := x.key(`{"name":"err-budget","limits":[{"period":"total","usd":0.10}]}`)
	hdr := map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}
	reqBody := `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":5000}}`

	for _, tc := range []struct {
		status int
		body   string
	}{
		{400, `{"error":{"code":400,"message":"bad argument","status":"INVALID_ARGUMENT"}}`},
		{429, `{"error":{"code":429,"message":"rate limited","status":"RESOURCE_EXHAUSTED"}}`},
		{503, `{"error":{"code":503,"message":"unavailable","status":"UNAVAILABLE"}}`},
	} {
		nextStatus = tc.status
		nextCT = "application/json"
		nextResp = tc.body
		resp, body := x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdr, reqBody)
		if resp.StatusCode != tc.status || body != tc.body {
			t.Fatalf("status %d got %d %s", tc.status, resp.StatusCode, body)
		}
		if c := x.calls()[0]; c.Status != tc.status || c.Cost != 0 || c.Tokens != 0 || c.CostSource != costNone {
			t.Errorf("upstream %d recorded %+v, want cost=0 tokens=0 source=%s", tc.status, c, costNone)
		}
	}

	// Key still has its full $0.10 left, so a normal call succeeds.
	nextStatus = 200
	nextCT = "application/json"
	nextResp = `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":50,"totalTokenCount":150,"serviceTier":"standard"},"modelVersion":"gemini-helium"}`
	if resp, body := x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent", hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":1000}}`); resp.StatusCode != 200 {
		t.Fatalf("post-error call failed (key drained?): %d %s", resp.StatusCode, body)
	}

	// An error inside a stream that began with HTTP 200 stays unknown usage and charges the held maximum.
	kStream := x.key(roomy)
	hdrStream := map[string]string{"x-goog-api-key": kStream, "Content-Type": "application/json"}
	for _, sc := range []struct {
		path string
		ct   string
		resp string
	}{
		{"/v1beta/models/gemini-helium:streamGenerateContent?alt=sse", "text/event-stream", `data: {"error":{"code":500,"message":"stream failed","status":"INTERNAL"}}` + "\r\n\r\n"},
		{"/v1beta/models/gemini-helium:streamGenerateContent", "application/json", `[{"error":{"code":500,"message":"stream failed","status":"INTERNAL"}}]`},
	} {
		nextStatus = 200
		nextCT = sc.ct
		nextResp = sc.resp
		if resp, _ := x.doRaw("POST", sc.path, hdrStream, reqBody); resp.StatusCode != 200 {
			t.Fatalf("%s got %d", sc.path, resp.StatusCode)
		}
		if c := x.calls()[0]; c.CostSource != costHeld || c.Tokens < 5000 {
			t.Errorf("%s stream error recorded %+v, want %s >=5000", sc.path, c, costHeld)
		}
	}
}

func TestGeminiCallHeaderInAllModes(t *testing.T) {
	x := start(t, answer)
	x.admin("DELETE", "/api/backends/fake", "", 200)
	addGeminiOpenRouter(t, x)
	fg := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		if r.URL.Path == "/v1beta/models/gemini-helium:streamGenerateContent" {
			if r.URL.Query().Get("alt") == "sse" {
				w.Header().Set("Content-Type", "text/event-stream")
				io.WriteString(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":5,\"totalTokenCount\":15},\"modelVersion\":\"gemini-helium\"}\n\n")
				return
			}
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `[{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}]`)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-helium"}`)
	})
	x.t.Setenv("IC_CREDENTIAL_GOOGLE", "google-secret")
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":10,"cache_read":10,"cache_write":10,"output":50},"position":0}`,
		fg.server.URL), 200)

	k := x.key(roomy)
	hdr := map[string]string{"x-goog-api-key": k, "Content-Type": "application/json"}
	for _, path := range []string{
		"/v1beta/models/gemini-helium:generateContent",
		"/v1beta/models/gemini-helium:streamGenerateContent",
		"/v1beta/models/gemini-helium:streamGenerateContent?alt=sse",
	} {
		resp, body := x.doRaw("POST", path, hdr, `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":64}}`)
		if resp.StatusCode != 200 {
			t.Fatalf("%s: got %d %s", path, resp.StatusCode, body)
		}
		callID := resp.Header.Get("X-Inference-Control-Call")
		if callID == "" {
			t.Fatalf("%s missing X-Inference-Control-Call header", path)
		}
		if remHdr := resp.Header.Get("X-Inference-Control-Remaining-USD"); remHdr == "" {
			t.Fatalf("%s missing X-Inference-Control-Remaining-USD header", path)
		} else if _, err := parseUSD(remHdr); err != nil {
			t.Fatalf("%s bad X-Inference-Control-Remaining-USD %q: %v", path, remHdr, err)
		}
		x.s.running.Wait()
		gotResp, gotBody := x.do("GET", "/v1/calls/"+callID, k, "")
		if gotResp.StatusCode != 200 {
			t.Fatalf("GET /v1/calls/%s for %s: got %d %s", callID, path, gotResp.StatusCode, gotBody)
		}
	}
}

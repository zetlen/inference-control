package main

import (
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

const (
	pathMessages  = "/v1/messages"
	pathResponses = "/v1/responses"
	pathChat      = "/v1/chat/completions"
	pathGemini    = "/v1beta/models/gemini-helium:generateContent"
	pathCount     = "/v1beta/models/gemini-helium:countTokens"
)

// addRules adds to the rules that the gateway has, because keys may refer to them.
func (x *setup) addRules(kdl string) {
	x.t.Helper()
	x.admin("PUT", "/api/rules", x.admin("GET", "/api/rules", "", 200)+"\n"+kdl, 200)
}

// restrictedKey makes a key whose rules are the lines given, and that has room for any call of these tests.
func restrictedKey(x *setup, lines string) string {
	x.t.Helper()
	name := fmt.Sprintf("set-%d", len(x.admin("GET", "/api/rules", "", 200)))
	x.addRules(fmt.Sprintf("rules %s {\n%s\n}", name, lines))
	return x.key(`{"name":"restricted","limits":[{"period":"total","usd":1000,"tokens":1000000000}],"rules":"` + name + `"}`)
}

func startWithGoogle(t *testing.T, h http.HandlerFunc) (*setup, *fakeGoogle) {
	x := start(t, h)
	fg := newFakeGoogle(t, nil)
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":1,"output":1},"position":2}`,
		fg.server.URL), 200)
	return x, fg
}

func TestAPartThatCouldLengthenTheAnswerIsRefusedToAKeyWithAMaximum(t *testing.T) {
	b64 := func(s string) string { return base64.StdEncoding.EncodeToString([]byte(s)) }
	pdf, txt := b64("%PDF-1.7\n\xe2\xe3"), b64("only text")
	claude := func(block string) string {
		return `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":[` + block + `]}]}`
	}
	claudeWith := func(fields string) string {
		return `{"model":"claude-opus-5-5","max_tokens":10,"messages":[{"role":"user","content":"hi"}],` + fields + `}`
	}
	chat := func(part string) string {
		return `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[{"role":"user","content":[` + part + `]}]}`
	}
	chatWith := func(fields string) string {
		return `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[{"role":"user","content":"hi"}],` + fields + `}`
	}
	responses := func(item string) string {
		return `{"model":"gpt-6.1-terra","max_output_tokens":10,"input":[` + item + `]}`
	}
	responsesWith := func(fields string) string {
		return `{"model":"gpt-6.1-terra","max_output_tokens":10,"input":"hi",` + fields + `}`
	}
	geminiWith := func(fields, config string) string {
		return `{"contents":[{"parts":[{"text":"hi"}]}],` + fields + `"generationConfig":{"maxOutputTokens":10` + config + `}}`
	}

	x, _ := startWithGoogle(t, answer)
	k := restrictedKey(x, "max-output-tokens 1000")
	for _, c := range []struct {
		what, path, body string
		want             int
	}{
		{"OpenAI's search tool", pathResponses, responsesWith(`"tools":[{"type":"web_search"}]`), 403},
		{"a search tool written with escapes", pathResponses, responsesWith(`"tools":[{"type":"web\u005fsearch"}]`), 403},
		{"a search tool in a group", pathResponses, responsesWith(`"tools":[{"type":"namespace","name":"n","tools":[{"type":"web_search"}]}]`), 403},
		{"Codex's search tool", pathResponses, responses(`{"type":"additional_tools","role":"developer","tools":[{"type":"web_search"}]}`), 403},
		{"a search tool that a tool search found", pathResponses, responses(`{"type":"tool_search_output","tools":[{"type":"web_search"}]}`), 403},
		{"a search tool that is only chosen", pathChat, chatWith(`"tool_choice":{"type":"openrouter:web_search"}`), 403},
		{"a fallback that searches", pathMessages, claudeWith(`"fallbacks":[{"model":"claude-opus-5-5:online"}]`), 403},
		{"a tool named almost like Claude's search", pathMessages, claudeWith(`"tools":[{"type":"web_searches","name":"web_search"}]`), 403},
		{"a tool that fetches pages", pathMessages, claudeWith(`"tools":[{"type":"web_fetch_20260318","name":"web_fetch"}]`), 403},
		{"a tool that runs code", pathResponses, responsesWith(`"tools":[{"type":"code_interpreter","container":{"type":"auto"}}]`), 403},
		{"a tool nobody knows yet", pathChat, chatWith(`"tools":[{"type":"openrouter:brand_new"}]`), 403},
		{"a tool whose type is not text", pathChat, chatWith(`"tools":[{"type":["web_search"]}]`), 403},
		{"a plugin that fetches pages", pathChat, chatWith(`"plugins":[{"id":"web-fetch"}]`), 403},
		{"a plugin that fetches pages and cannot be switched off", pathChat, chatWith(`"plugins":[{"id":"web-fetch","enabled":false}]`), 403},
		{"a tool that fetches pages and is only chosen", pathChat, chatWith(`"tool_choice":{"type":"openrouter:web_fetch"}`), 403},
		{"settings for the service behind OpenRouter", pathChat, chatWith(`"provider":{"options":{"anthropic":{"tools":[{"type":"web_search_20250305"}]}}}`), 403},
		{"a preset", pathChat, chatWith(`"preset":"@preset/x"`), 403},
		{"servers of tools", pathMessages, claudeWith(`"mcp_servers":[{"type":"url","url":"https://x"}]`), 403},
		{"a fallback to a model that is not Claude", pathMessages, claudeWith(`"fallbacks":[{"model":"perplexity/sonar"}]`), 403},

		// Calls whose longest answer is known.
		{"OpenRouter's search plugin", pathChat, chatWith(`"plugins":[{"id":"web"}]`), 200},
		{"Gemini's search tool", pathGemini, geminiWith(`"tools":[{"googleSearch":{}}],`, ``), 200},
		{"the caller's own tools", pathMessages, claudeWith(`"tools":[{"name":"web_search","input_schema":{"type":"object","properties":{"image_url":{"type":"string"},"audio":{"type":"string"}}}},{"type":"bash_20250124","name":"bash"},{"type":"text_editor_20250728","name":"e"},{"type":"tool_search_tool_regex","name":"s"}]`), 200},
		{"a call to the caller's own tool", pathMessages, claude(`{"type":"tool_use","id":"t","name":"draw","input":{"type":"image","image_url":"data:application/pdf;base64,` + pdf + `","tools":[{"type":"web_search"}]}}`), 200},
		{"reasoning and the results of an earlier search", pathMessages, claude(`{"type":"redacted_thinking","data":"` + pdf + `"},{"type":"server_tool_use","id":"s","name":"web_search","input":{"query":"q"}},{"type":"web_search_tool_result","tool_use_id":"s","content":[{"type":"web_search_result","url":"https://x","title":"t"}]}`), 200},
		{"reasoning that Chat sends back", pathChat, `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[{"role":"assistant","content":"hi","images":[],"reasoning_details":[{"type":"reasoning.encrypted","data":"` + pdf + `","format":"anthropic-claude-v1"}]}]}`, 200},
		{"the environment of an earlier shell command", pathResponses, responses(`{"type":"local_shell_call","call_id":"c","action":{"type":"exec","command":["ls"],"env":{"IMAGE_TAG":"v1","URL":"x"}}}`), 200},
		{"the choice of the caller's own tool", pathMessages, claudeWith(`"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"tool","name":"f"}`), 200},
		{"the choice of a service behind OpenRouter", pathChat, chatWith(`"provider":{"order":["openai"],"options":{}}`), 200},
		{"a text document", pathMessages, claude(`{"type":"document","source":{"type":"text","media_type":"text/plain","data":"about %PDF- files"}}`), 200},
		{"a text file", pathChat, chat(`{"type":"file","file":{"filename":"a.txt","file_data":"data:text/plain;base64,` + txt + `"}}`), 200},
		{"a fallback to another Claude", pathMessages, claudeWith(`"fallbacks":[{"model":"claude-haiku-5-5"}]`), 200},
		{"Codex's own tools", pathResponses, responsesWith(`"tools":[{"type":"function","name":"shell","parameters":{"type":"object"}},{"type":"custom","name":"apply_patch"},{"type":"local_shell"},{"type":"tool_search","execution":"client"},{"type":"namespace","name":"n","tools":[{"type":"function","name":"f"}]}],"tool_choice":"auto"`), 200},
		{"a search plugin that is off", pathChat, chatWith(`"plugins":[{"id":"web","enabled":false},{"id":"response-healing"}],"web_search_options":null`), 200},
		{"an image", pathChat, chat(`{"type":"image_url","image_url":{"url":"https://x/y.png"}}`), 200},
		{"a PDF", pathMessages, claude(`{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"` + pdf + `"}}`), 200},
		{"a tool that draws", pathResponses, responsesWith(`"tools":[{"type":"image_generation"}]`), 403},
		{"a function in Gemini", pathGemini, geminiWith(`"tools":[{"functionDeclarations":[{"name":"googleSearch","parameters":{"type":"object"}}]}],`, `,"responseModalities":["TEXT"]`), 200},
	} {
		resp, b := x.do("POST", c.path, k, c.body)
		if resp.StatusCode != c.want || (c.want == 403 && !strings.Contains(b, "the gateway cannot tell how much")) {
			t.Errorf("%s: got %d %s, want %d", c.what, resp.StatusCode, b, c.want)
		}
	}
}

// A variant or a preset in the name can add a search or anything else that nothing is held for.
func TestAVariantOfAModelIsNotAModel(t *testing.T) {
	x := start(t, answer)
	k := x.key(roomy)
	for _, model := range []string{"claude-opus-5-5:online", "@preset/x", "claude-opus-5-5@preset/x"} {
		if resp, b := x.do("POST", pathMessages, k, strings.Replace(opus, "claude-opus-5-5", model, 1)); resp.StatusCode != 404 {
			t.Errorf("%s: got %d %s, want 404", model, resp.StatusCode, b)
		}
	}
}

func TestACallLargerThanItsKeyAllowsIsRefused(t *testing.T) {
	x, _ := startWithGoogle(t, answer)
	small := restrictedKey(x, fmt.Sprintf("max-request-bytes %d", len(opus)))
	short := restrictedKey(x, "max-output-tokens 100")
	const gem = `{"contents":[{"parts":[{"text":"hi"}]}]`
	for _, c := range []struct {
		what, path, key, body string
		want                  int
	}{
		{"as many bytes as allowed", pathMessages, small, opus, 200},
		{"a byte more", pathMessages, small, opus + " ", 403},
		{"a byte more in Gemini", pathGemini, small, gem + strings.Repeat(" ", len(opus)-len(gem)) + "}", 403},
		{"a byte more in a token count", pathCount, small, gem + strings.Repeat(" ", len(opus)-len(gem)) + "}", 403},
		// Reading these would be a 400, so the size is checked first.
		{"too large to be read", pathMessages, small, strings.Repeat("[", len(opus)+1), 403},
		{"too large to be read in Gemini", pathGemini, small, strings.Repeat("[", len(opus)+1), 403},
		{"too large to be read as a token count", pathCount, small, strings.Repeat("[", len(opus)+1), 403},
		{"as long an answer as allowed", pathMessages, short, opus, 200},
		{"a longer answer", pathMessages, short, strings.Replace(opus, `100`, `101`, 1), 403},
		{"no length in Responses", pathResponses, short, `{"model":"gpt-6.1-terra","input":"hi"}`, 403},
		{"several answers that together are longer", pathChat, short, `{"model":"gpt-6.1-terra","n":2,"max_tokens":51,"messages":[]}`, 403},
		{"several answers that fit together", pathChat, short, `{"model":"gpt-6.1-terra","n":2,"max_tokens":50,"messages":[]}`, 200},
		{"a search that allows another answer", pathMessages, short, `{"model":"claude-opus-5-5","max_tokens":60,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":1}]}`, 403},
		{"a fallback with a longer answer", pathMessages, short, `{"model":"claude-opus-5-5","max_tokens":10,"messages":[],"fallbacks":[{"model":"claude-haiku-5-5","max_tokens":91}]}`, 403},
		{"a fallback that fits", pathMessages, short, `{"model":"claude-opus-5-5","max_tokens":10,"messages":[],"fallbacks":[{"model":"claude-haiku-5-5","max_tokens":90}]}`, 200},
		{"a search after which OpenRouter asks for another answer", pathChat, short, `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[],"tools":[{"type":"web_search"}]}`, 403},
		{"another tool that OpenRouter runs", pathMessages, short, `{"model":"claude-opus-5-5","max_tokens":10,"messages":[],"tools":[{"type":"openrouter:datetime"}]}`, 403},
		{"a search by Claude that fits", pathMessages, short, `{"model":"claude-opus-5-5","max_tokens":50,"messages":[],"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":1}]}`, 200},
		{"a tool with a model that writes", pathChat, short, `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[],"tools":[{"type":"openrouter:subagent","parameters":{"max_completion_tokens":5000}}]}`, 403},
		{"an image, which is longer than the length set", pathGemini, short, gem + `,"generationConfig":{"maxOutputTokens":10,"responseModalities":["IMAGE"]}}`, 403},
		{"no length in Gemini", pathGemini, short, gem + `}`, 403},
		{"several answers in Gemini", pathGemini, short, gem + `,"generationConfig":{"maxOutputTokens":51,"candidateCount":2}}`, 403},
		{"a short answer in Gemini", pathGemini, short, gem + `,"generationConfig":{"maxOutputTokens":100}}`, 200},
		{"a token count, which has no answer", pathCount, short, gem + `}`, 200},
	} {
		if resp, b := x.do("POST", c.path, c.key, c.body); resp.StatusCode != c.want {
			t.Errorf("%s: got %d %s, want %d", c.what, resp.StatusCode, b, c.want)
		}
	}
}

// sendUnended sends the start of a body and never its end. The size is the one that it announces, and zero announces
// none. It returns the status and the Retry-After header.
func (x *setup) sendUnended(path, key, start string, size int64) (int, string) {
	x.t.Helper()
	body, feed := io.Pipe()
	go io.WriteString(feed, start)
	// The time only ends a test that fails.
	ctx, cancel := context.WithTimeout(x.t.Context(), 5*time.Second)
	defer cancel()
	// The client waits for the body before it gives up.
	context.AfterFunc(ctx, func() { feed.CloseWithError(ctx.Err()) })
	req, err := http.NewRequestWithContext(ctx, "POST", x.url+path, body)
	if err != nil {
		x.t.Fatal(err)
	}
	req.ContentLength = size
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		x.t.Errorf("%s: %v", path, err)
		return 0, ""
	}
	resp.Body.Close()
	return resp.StatusCode, resp.Header.Get("Retry-After")
}

func TestABodyThatIsTooLargeOrStallsIsNotWaitedFor(t *testing.T) {
	x, _ := startWithGoogle(t, answer)
	small, roomy := restrictedKey(x, "max-request-bytes 10"), x.key(roomy)
	for _, path := range []string{pathMessages, pathGemini} {
		if status, _ := x.sendUnended(path, small, "{          ", 0); status != 403 {
			t.Errorf("%s: a body past the key's max-request-bytes got %d, want 403", path, status)
		}
		if status, _ := x.sendUnended(path, small, "", 11); status != 403 {
			t.Errorf("%s: a body that announces too many bytes and sends none got %d, want 403", path, status)
		}
		if status, _ := x.sendUnended(path, roomy, "", maxBody+1); status != 400 {
			t.Errorf("%s: a body that announces more than any key can send got %d, want 400", path, status)
		}
	}
	x.s.bodyWait = time.Nanosecond
	for _, path := range []string{pathMessages, pathGemini} {
		if status, _ := x.sendUnended(path, roomy, "{", 0); status != 400 {
			t.Errorf("%s: a body that stalls got %d, want 400", path, status)
		}
	}
}

func TestTheBodiesOfRunningCallsHaveABoundTogether(t *testing.T) {
	arrived, answers := make(chan struct{}), make(chan struct{})
	x, _ := startWithGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		arrived <- struct{}{}
		<-answers
		answer(w, r)
	})
	keys := make([]string, 5)
	for i := range keys {
		keys[i] = x.key(fmt.Sprintf(`{"name":"key %d","limits":[{"period":"month","usd":100}]}`, i))
	}
	x.s.maxBodies = keysThatFillBodies * int64(len(opus)+10) // room for one of these calls for each of four keys
	statuses := make(chan int, 4)
	run := func(k string) {
		go func() {
			resp, _ := x.do("POST", pathMessages, k, opus)
			statuses <- resp.StatusCode
		}()
		<-arrived
	}
	// These bodies never end, so an answer also shows that the gateway does not wait for the rest.
	refused := func(k, start string, want int) {
		t.Helper()
		for _, path := range []string{pathMessages, pathGemini, pathCount} {
			if status, retry := x.sendUnended(path, k, start, 0); status != want || retry == "" {
				t.Errorf("%s: a call that does not fit got %d and Retry-After %q, want %d and a time", path, status, retry, want)
			}
		}
	}
	run(keys[0])
	refused(keys[0], "{          ", 429)
	// The first key has used its share, and the others still have theirs.
	for _, k := range keys[1:4] {
		run(k)
	}
	refused(keys[4], "{"+strings.Repeat(" ", 60), 503)
	close(answers)
	for range 4 {
		if status := <-statuses; status != 200 {
			t.Errorf("a call that fits got %d", status)
		}
	}
	// The gateway forgets a body a moment after the caller has the answer.
	go func() {
		for range arrived {
		}
	}()
	defer close(arrived)
	for _, k := range []string{keys[0], keys[4]} {
		for deadline := time.Now().Add(30 * time.Second); ; time.Sleep(time.Millisecond) {
			if resp, b := x.do("POST", pathMessages, k, opus); resp.StatusCode == 200 {
				break
			} else if resp.StatusCode != 429 && resp.StatusCode != 503 || time.Now().After(deadline) {
				t.Fatalf("a call after the others ended got %d %s", resp.StatusCode, b)
			}
		}
	}
}

func TestABodyNestedTooDeepIsRefused(t *testing.T) {
	x, _ := startWithGoogle(t, answer)
	k := x.key(`{"name":"nested","limits":[{"period":"total","usd":1000,"tokens":1000000000}]}`)
	// The object around a value is one level of the 64.
	nest := func(levels int) string { return strings.Repeat("[", levels) + strings.Repeat("]", levels) }
	claude := func(metadata string) string {
		return `{"model":"claude-opus-5-5","max_tokens":10,"messages":[],"metadata":` + metadata + `}`
	}
	brackets := strings.Repeat("[{", 100)
	deep := nest(64)
	for _, c := range []struct {
		what, path, body string
		want             int
		shape            string
	}{
		{"at the limit", pathMessages, claude(nest(63)), 200, ""},
		{"brackets in a string", pathMessages, claude(`"` + brackets + `"`), 200, ""},
		{"brackets after an escaped quote", pathMessages, claude(`"\"` + brackets + `"`), 200, ""},
		{"a string that ends in a backslash", pathMessages, claude(`["\\",` + nest(63) + `]`), 400, `"type":"invalid_request_error"`},
		{"Anthropic", pathMessages, claude(deep), 400, `"type":"invalid_request_error"`},
		{"Responses", pathResponses, `{"model":"gpt-6.1-terra","input":` + deep + `}`, 400, `"type":"invalid_request_error"`},
		{"Gemini", pathGemini, `{"contents":[],"labels":` + deep + `}`, 400, `"status":"INVALID_ARGUMENT"`},
		{"a token count", pathCount, `{"contents":` + deep + `}`, 400, `"status":"INVALID_ARGUMENT"`},
	} {
		resp, b := x.do("POST", c.path, k, c.body)
		if resp.StatusCode != c.want || !strings.Contains(b, c.shape) || (c.want == 400 && !strings.Contains(b, "64 deep")) {
			t.Errorf("%s: got %d %s, want %d", c.what, resp.StatusCode, b, c.want)
		}
	}
}

func TestAnEmbeddingCallObeysItsKeysRestrictions(t *testing.T) {
	x := startEmbeddingsGateway(t)
	fb := newFakeEmbeddingsBackend(t, nil)
	x.admin("PUT", "/api/backends/openrouter", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10,"output":50}}`, 200)
	k := restrictedKey(x, "max-output-tokens 1")
	if resp, b := x.do("POST", "/v1/embeddings", k, `{"model":"text-embedding-3-small","input":"hi"}`); resp.StatusCode != 200 {
		t.Errorf("text: got %d %s", resp.StatusCode, b)
	}
}

// These tools run a model, or draw with one, when the call names none.
func TestAKeyLimitedToAModelCannotUseAToolThatRunsAnother(t *testing.T) {
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"usage":{"input_tokens":10,"output_tokens":10,"prompt_tokens":10,"completion_tokens":10}}`)
	})
	k := x.key(`{"name":"narrow","limits":[{"period":"month","usd":1}],"models":["gpt-6.1-terra"]}`)
	for kind, want := range map[string]int{
		"openrouter:fusion": 403, "openrouter:advisor": 403, "openrouter:subagent": 403, "openrouter:image_generation": 403,
		"image_generation": 403, "openrouter:of_tomorrow": 403, "openrouter:datetime": 200, "openrouter:web_search": 200,
	} {
		for path, content := range map[string]string{pathChat: `"messages":[]`, "/v1/responses": `"input":"hi"`} {
			if resp, b := x.do("POST", path, k, `{"model":"gpt-6.1-terra",`+content+`,"tools":[{"type":"`+kind+`"}]}`); resp.StatusCode != want {
				t.Errorf("%s on %s: got %d %s, want %d", kind, path, resp.StatusCode, b, want)
			}
		}
	}
}

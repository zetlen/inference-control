package main

import (
	"encoding/base64"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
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

func TestABlockedSearchIsRefusedInEveryFormItTakes(t *testing.T) {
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
	k := restrictedKey(x, "block web_search")
	for _, c := range []struct {
		what, path, body string
		want             int
	}{
		// Web search.
		{"Claude's search tool", pathMessages, claudeWith(`"tools":[{"type":"web_search_20260318","name":"web_search","max_uses":1}]`), 403},
		{"a search tool added in the middle of a conversation", pathMessages, claude(`{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search_20250305","name":"web_search","max_uses":1}}}`), 403},
		{"a search tool added inside a tool's result", pathMessages, claude(`{"type":"tool_result","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search_20250305","max_uses":1}}}]}`), 403},
		{"OpenAI's search tool", pathResponses, responsesWith(`"tools":[{"type":"web_search"}]`), 403},
		{"OpenAI's search tool with no calls allowed", pathResponses, responsesWith(`"tools":[{"type":"web_search_preview_2025_03_11"}],"max_tool_calls":0`), 403},
		{"a search tool written with escapes", pathResponses, responsesWith(`"tools":[{"type":"web\u005fsearch"}]`), 403},
		{"a search tool in a group", pathResponses, responsesWith(`"tools":[{"type":"namespace","name":"n","tools":[{"type":"web_search"}]}]`), 403},
		{"Codex's search tool", pathResponses, responses(`{"type":"additional_tools","role":"developer","tools":[{"type":"web_search"}]}`), 403},
		{"a search tool that a tool search found", pathResponses, responses(`{"type":"tool_search_output","tools":[{"type":"web_search"}]}`), 403},
		{"a search tool that is only chosen", pathChat, chatWith(`"tool_choice":{"type":"openrouter:web_search"}`), 403},
		{"OpenRouter's search tool", pathChat, chatWith(`"tools":[{"type":"openrouter:web_search"}]`), 403},
		{"OpenRouter's search plugin", pathChat, chatWith(`"plugins":[{"id":"web"}]`), 403},
		{"OpenRouter's search plugin in Messages", pathMessages, claudeWith(`"plugins":[{"id":"file-parser"},{"id":"web","enabled":true}]`), 403},
		{"a fallback that searches", pathMessages, claudeWith(`"fallbacks":[{"model":"claude-opus-5-5:online"}]`), 403},
		{"search options", pathChat, chatWith(`"web_search_options":{}`), 403},
		{"Gemini's search tool", pathGemini, geminiWith(`"tools":[{"googleSearch":{}}],`, ``), 403},
		{"Gemini's search tool in snake case", pathGemini, geminiWith(`"tools":[{"google_search":{}}],`, ``), 403},
		{"Gemini's search tool in a token count", pathCount, `{"generateContentRequest":{"model":"models/gemini-helium","contents":[],"tools":[{"googleSearch":{}}]}}`, 403},

		// Parts that could search unseen.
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

		// Calls that do not search.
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
		{"a tool that draws", pathResponses, responsesWith(`"tools":[{"type":"image_generation"}]`), 200},
		{"a function in Gemini", pathGemini, geminiWith(`"tools":[{"functionDeclarations":[{"name":"googleSearch","parameters":{"type":"object"}}]}],`, `,"responseModalities":["TEXT"]`), 200},
	} {
		resp, b := x.do("POST", c.path, k, c.body)
		if resp.StatusCode != c.want || (c.want == 403 && !strings.Contains(b, "may not use web_search")) {
			t.Errorf("%s: got %d %s, want %d", c.what, resp.StatusCode, b, c.want)
		}
	}
}

func TestABlockedSearchIsRefusedInAModelThatSearchesByItself(t *testing.T) {
	var down atomic.Bool
	const models = `{"data":[
		{"id":"claude-opus-5-5","pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"perplexity/sonar","pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"google/gemini-nano-banana-3","pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"typesafe/jev-router","pricing":{"prompt":"-1","completion":"-1"}},
		{"id":"openrouter/free","pricing":{"prompt":"0.000001","completion":"0.000001"}}]}`
	x := newCleanGateway(t)
	back := newFailingBackend(t, models, &down, 429, `{"error":{"message":"busy"}}`)
	putOpenRouterBackend(x, back.server.URL, paidPrice, 0)
	body := func(model string) string { return strings.Replace(opus, "claude-opus-5-5", model, 1) }

	open := x.key(`{"name":"open","limits":[{"period":"total","usd":1000,"tokens":1000000000}]}`)
	k := restrictedKey(x, "block web_search")
	for model, blocked := range map[string]bool{
		"claude-opus-5-5":             false,
		"perplexity/sonar":            true,
		"google/gemini-nano-banana-3": false,
		"openrouter/free":             true,
		"typesafe/jev-router":         true,
	} {
		if resp, b := x.do("POST", pathMessages, open, body(model)); resp.StatusCode != 200 {
			t.Errorf("%s with nothing blocked: got %d %s", model, resp.StatusCode, b)
		}
		if resp, b := x.do("POST", pathMessages, k, body(model)); (resp.StatusCode == 403) != blocked {
			t.Errorf("%s with web_search blocked: got %d %s", model, resp.StatusCode, b)
		}
		if _, list := x.do("GET", "/v1/models", k, ""); strings.Contains(list, `"openrouter/`+model+`"`) == blocked {
			t.Errorf("%s with web_search blocked: the list of models is %s", model, list)
		}
	}

	// A variant or a preset in the name is not in the backend's list of models, so no key can use it.
	for _, model := range []string{"claude-opus-5-5:online", "@preset/x", "claude-opus-5-5@preset/x"} {
		if resp, b := x.do("POST", pathMessages, open, body(model)); resp.StatusCode != 404 {
			t.Errorf("%s: got %d %s, want 404", model, resp.StatusCode, b)
		}
	}

	x.addRules(`fallback claude-opus-5-5 { try "perplexity/sonar" }`)
	down.Store(true)
	back.reset()
	if resp, b := x.do("POST", pathMessages, restrictedKey(x, "block web_search"), opus); resp.StatusCode != 429 || len(back.recorded()) != 1 {
		t.Errorf("a fallback to a model that searches: got %d %s after %d calls, want the first backend's 429", resp.StatusCode, b, len(back.recorded()))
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
	k := restrictedKey(x, "block web_search; max-output-tokens 1")
	if resp, b := x.do("POST", "/v1/embeddings", k, `{"model":"text-embedding-3-small","input":"hi"}`); resp.StatusCode != 200 {
		t.Errorf("text: got %d %s", resp.StatusCode, b)
	}
	if resp, b := x.do("POST", "/v1/embeddings", k, `{"model":"text-embedding-3-small","input":"hi","web_search_options":{}}`); resp.StatusCode != 403 {
		t.Errorf("a search: got %d %s, want 403", resp.StatusCode, b)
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

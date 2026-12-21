package main

import (
	"encoding/base64"
	"fmt"
	"net/http"
	"slices"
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

// restrictedKey makes a key with the restrictions given and room for any call of these tests.
func restrictedKey(x *setup, restrictions string) string {
	x.t.Helper()
	return x.key(`{"name":"restricted","limits":[{"period":"total","usd":1000,"tokens":1000000000}],"restrictions":` + restrictions + `}`)
}

func startWithGoogle(t *testing.T, h http.HandlerFunc) (*setup, *fakeGoogle) {
	x := start(t, h)
	fg := newFakeGoogle(t, nil)
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":1,"output":1},"position":2}`,
		fg.server.URL), 200)
	return x, fg
}

func TestABlockedFeatureIsRefusedInEveryFormItTakes(t *testing.T) {
	b64 := func(s string) string { return base64.StdEncoding.EncodeToString([]byte(s)) }
	pdf, png, zip, txt := b64("%PDF-1.7\n\xe2\xe3"), b64("\x89PNG\r\n\x1a\n\x00"), b64("PK\x03\x04\xff\xfe"), b64("only text")
	padded := b64(strings.Repeat("text ", 400) + "%PDF-1.7\n")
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
	gemini := func(part string) string {
		return `{"contents":[{"role":"user","parts":[` + part + `]}],"generationConfig":{"maxOutputTokens":10}}`
	}
	geminiWith := func(fields, config string) string {
		return `{"contents":[{"parts":[{"text":"hi"}]}],` + fields + `"generationConfig":{"maxOutputTokens":10` + config + `}}`
	}
	search, images, audio, pdfs := []string{featureWebSearch}, []string{featureImages}, []string{featureAudio}, []string{featurePDFs}
	var none []string

	x, _ := startWithGoogle(t, answer)
	keys := map[string]string{}
	for _, f := range features {
		keys[f] = restrictedKey(x, `{"block":["`+f+`"]}`)
	}
	for _, c := range []struct {
		what, path, body string
		uses             []string
	}{
		// Web search.
		{"Claude's search tool", pathMessages, claudeWith(`"tools":[{"type":"web_search_20260318","name":"web_search","max_uses":1}]`), search},
		{"a search tool added in the middle of a conversation", pathMessages, claude(`{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search_20250305","name":"web_search","max_uses":1}}}`), search},
		{"a search tool added inside a tool's result", pathMessages, claude(`{"type":"tool_result","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"type":"web_search_20250305","max_uses":1}}}]}`), search},
		{"OpenAI's search tool", pathResponses, responsesWith(`"tools":[{"type":"web_search"}]`), search},
		{"OpenAI's search tool with no calls allowed", pathResponses, responsesWith(`"tools":[{"type":"web_search_preview_2025_03_11"}],"max_tool_calls":0`), search},
		{"a search tool written with escapes", pathResponses, responsesWith(`"tools":[{"type":"web\u005fsearch"}]`), search},
		{"a search tool under names in capitals, for a backend that ignores case", pathChat, chatWith(`"Tool_Choice":{"type":"web_search"}`), search},
		{"a search tool in a group", pathResponses, responsesWith(`"tools":[{"type":"namespace","name":"n","tools":[{"type":"web_search"}]}]`), search},
		{"Codex's search tool", pathResponses, responses(`{"type":"additional_tools","role":"developer","tools":[{"type":"web_search"}]}`), search},
		{"a search tool that a tool search found", pathResponses, responses(`{"type":"tool_search_output","tools":[{"type":"web_search"}]}`), search},
		{"a search tool that is only chosen", pathChat, chatWith(`"tool_choice":{"type":"openrouter:web_search"}`), search},
		{"a search that returns images", pathResponses, responsesWith(`"tools":[{"type":"web_search","search_content_types":["text","image"]}]`), []string{featureWebSearch, featureImages}},
		{"OpenRouter's search tool", pathChat, chatWith(`"tools":[{"type":"openrouter:web_search"}]`), search},
		{"OpenRouter's search plugin", pathChat, chatWith(`"plugins":[{"id":"web"}]`), search},
		{"OpenRouter's search plugin in Messages", pathMessages, claudeWith(`"plugins":[{"id":"file-parser"},{"id":"web","enabled":true}]`), search},
		{"a fallback that searches", pathMessages, claudeWith(`"fallbacks":[{"model":"claude-opus-5-5:online"}]`), features},
		{"search options", pathChat, chatWith(`"web_search_options":{}`), search},
		{"a maker's own setting for searches", pathChat, chatWith(`"search_parameters":{"mode":"on"}`), search},
		{"a search of X", pathChat, chatWith(`"x_search_filter":{}`), search},
		{"Gemini's search tool", pathGemini, geminiWith(`"tools":[{"googleSearch":{}}],`, ``), search},
		{"Gemini's search tool in snake case", pathGemini, geminiWith(`"tools":[{"google_search":{}}],`, ``), search},
		{"Gemini's search tool in a token count", pathCount, `{"generateContentRequest":{"model":"models/gemini-helium","contents":[],"tools":[{"googleSearch":{}}]}}`, search},

		// Parts that could use any feature.
		{"a tool that fetches pages", pathMessages, claudeWith(`"tools":[{"type":"web_fetch_20260318","name":"web_fetch"}]`), features},
		{"a tool that runs code", pathResponses, responsesWith(`"tools":[{"type":"code_interpreter","container":{"type":"auto"}}]`), features},
		{"a tool nobody knows yet", pathChat, chatWith(`"tools":[{"type":"openrouter:brand_new"}]`), features},
		{"a tool whose type is not text", pathChat, chatWith(`"tools":[{"type":["web_search"]}]`), features},
		{"a plugin that fetches pages", pathChat, chatWith(`"plugins":[{"id":"web-fetch"}]`), features},
		{"a plugin that fetches pages and cannot be switched off", pathChat, chatWith(`"plugins":[{"id":"web-fetch","enabled":false}]`), features},
		{"a tool that fetches pages and is only chosen", pathChat, chatWith(`"tool_choice":{"type":"openrouter:web_fetch"}`), features},
		{"settings for the service behind OpenRouter", pathChat, chatWith(`"provider":{"options":{"anthropic":{"tools":[{"type":"web_search_20250305"}]}}}`), features},
		{"a preset", pathChat, chatWith(`"preset":"@preset/x"`), features},
		{"servers of tools", pathMessages, claudeWith(`"mcp_servers":[{"type":"url","url":"https://x"}]`), features},
		{"a fallback to a model that is not Claude", pathMessages, claudeWith(`"fallbacks":[{"model":"perplexity/sonar"}]`), features},

		// Images, both ways.
		{"an image in Messages", pathMessages, claude(`{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + png + `"}}`), images},
		{"an image by address in a tool's result", pathMessages, claude(`{"type":"tool_result","content":[{"type":"image","source":{"type":"url","url":"https://x/y.png"}}]}`), images},
		{"an image inside a document", pathMessages, claude(`{"type":"document","source":{"type":"content","content":[{"type":"image","source":{"type":"url","url":"https://x"}}]}}`), images},
		{"an image in Chat", pathChat, chat(`{"type":"image_url","image_url":{"url":"https://x/y.png"}}`), images},
		{"an image in Chat with no type", pathChat, chat(`{"image_url":{"url":"data:image/png;base64,` + png + `"}}`), images},
		{"an image in Responses", pathResponses, responses(`{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,` + png + `"}]}`), images},
		{"an image in the output of a function", pathResponses, responses(`{"type":"function_call_output","call_id":"c","output":[{"type":"input_image","image_url":"https://x/y.png"}]}`), images},
		{"a screenshot", pathResponses, responses(`{"type":"computer_call_output","call_id":"c","output":{"type":"computer_screenshot","image_url":"data:image/png;base64,` + png + `"}}`), images},
		{"an image sent as a file", pathChat, chat(`{"type":"file","file":{"file_data":"data:image/png;base64,` + png + `"}}`), images},
		{"an image in Gemini", pathGemini, gemini(`{"inlineData":{"mimeType":"image/png","data":"` + png + `"}}`), images},
		{"an image in the response of a function in Gemini", pathGemini, gemini(`{"functionResponse":{"name":"f","response":{},"parts":[{"inline_data":{"mime_type":"image/png","data":"` + png + `"}}]}}`), images},
		{"an image in a token count in snake case", pathCount, `{"generate_content_request":{"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"` + png + `"}}]}]}}`, images},
		{"an image in a token count", pathCount, `{"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"` + png + `"}}]}]}`, images},
		{"a tool that draws", pathResponses, responsesWith(`"tools":[{"type":"image_generation"}]`), images},
		{"an answer with images in Chat", pathChat, chatWith(`"modalities":["text","image"]`), images},
		{"an answer with images in Gemini", pathGemini, geminiWith(``, `,"responseModalities":["TEXT","IMAGE"]`), images},

		// Audio, both ways.
		{"audio in Chat", pathChat, chat(`{"type":"input_audio","input_audio":{"data":"aaaa","format":"mp3"}}`), audio},
		{"audio in Responses", pathResponses, responses(`{"role":"user","content":[{"type":"input_audio","audio_url":"data:audio/wav;base64,aaaa"}]}`), audio},
		{"audio in Gemini", pathGemini, gemini(`{"inlineData":{"mimeType":"audio/mp3","data":"aaaa"}}`), audio},
		{"an earlier spoken answer", pathChat, `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[{"role":"assistant","audio":{"id":"a"}}]}`, audio},
		{"an answer with audio in Chat", pathChat, chatWith(`"modalities":["text","audio"],"audio":{"voice":"alloy","format":"wav"}`), audio},
		{"an answer with audio in Gemini", pathGemini, geminiWith(``, `,"speech_config":{}`), audio},

		// PDFs.
		{"a PDF in Messages", pathMessages, claude(`{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"` + pdf + `"}}`), pdfs},
		{"a PDF in a tool's result", pathMessages, claude(`{"type":"tool_result","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"` + pdf + `"}}]}`), pdfs},
		{"a PDF with no label", pathMessages, claude(`{"type":"document","source":{"type":"base64","data":"` + pdf + `"}}`), pdfs},
		{"a PDF in Chat", pathChat, chat(`{"type":"file","file":{"filename":"a.pdf","file_data":"data:application/pdf;base64,` + pdf + `"}}`), pdfs},
		{"a PDF in Responses with no label", pathResponses, responses(`{"role":"user","content":[{"type":"input_file","filename":"a.txt","file_data":"` + pdf + `"}]}`), pdfs},
		{"a PDF labelled as text", pathGemini, gemini(`{"inlineData":{"mimeType":"text/plain","data":"` + padded + `"}}`), pdfs},
		{"a PDF labelled as an image", pathChat, chat(`{"type":"image_url","image_url":{"url":"data:image/png;base64,` + pdf + `"}}`), []string{featureImages, featurePDFs}},
		{"a PDF labelled as an image, with a space in its data", pathChat, chat(`{"type":"file","file":{"file_data":"data:image/png;base64,JVB ` + pdf[3:] + `"}}`), []string{featureImages, featurePDFs}},
		{"a PDF by address in a token count", pathCount, `{"contents":[{"parts":[{"fileData":{"mimeType":"application/pdf","fileUri":"https://x/y"}}]}]}`, pdfs},
		{"a file of an unknown kind", pathChat, chat(`{"type":"file","file":{"file_data":"` + zip + `"}}`), pdfs},
		{"a PDF in Gemini", pathGemini, gemini(`{"inlineData":{"mimeType":"application/pdf","data":"` + pdf + `"}}`), pdfs},

		// Calls that only look as if they used a feature.
		{"the caller's own tools", pathMessages, claudeWith(`"tools":[{"name":"web_search","input_schema":{"type":"object","properties":{"image_url":{"type":"string"},"audio":{"type":"string"}}}},{"type":"bash_20250124","name":"bash"},{"type":"text_editor_20250728","name":"e"},{"type":"tool_search_tool_regex","name":"s"}]`), none},
		{"a call to the caller's own tool", pathMessages, claude(`{"type":"tool_use","id":"t","name":"draw","input":{"type":"image","image_url":"data:application/pdf;base64,` + pdf + `","tools":[{"type":"web_search"}]}}`), none},
		{"reasoning and the results of an earlier search", pathMessages, claude(`{"type":"redacted_thinking","data":"` + pdf + `"},{"type":"server_tool_use","id":"s","name":"web_search","input":{"query":"q"}},{"type":"web_search_tool_result","tool_use_id":"s","content":[{"type":"web_search_result","url":"https://x","title":"t"}]}`), none},
		{"reasoning that Chat sends back", pathChat, `{"model":"gpt-6.1-terra","max_tokens":10,"messages":[{"role":"assistant","content":"hi","images":[],"reasoning_details":[{"type":"reasoning.encrypted","data":"` + pdf + `","format":"anthropic-claude-v1"}]}]}`, none},
		{"the environment of an earlier shell command", pathResponses, responses(`{"type":"local_shell_call","call_id":"c","action":{"type":"exec","command":["ls"],"env":{"IMAGE_TAG":"v1","URL":"x"}}}`), none},
		{"the choice of the caller's own tool", pathMessages, claudeWith(`"tools":[{"name":"f","input_schema":{}}],"tool_choice":{"type":"tool","name":"f"}`), none},
		{"the choice of a service behind OpenRouter", pathChat, chatWith(`"provider":{"order":["openai"],"options":{}}`), none},
		{"a text document", pathMessages, claude(`{"type":"document","source":{"type":"text","media_type":"text/plain","data":"about %PDF- files"}}`), none},
		{"a text file", pathChat, chat(`{"type":"file","file":{"filename":"a.txt","file_data":"data:text/plain;base64,` + txt + `"}}`), none},
		{"a fallback to another Claude", pathMessages, claudeWith(`"fallbacks":[{"model":"claude-haiku-5-5"}]`), none},
		{"Codex's own tools", pathResponses, responsesWith(`"tools":[{"type":"function","name":"shell","parameters":{"type":"object"}},{"type":"custom","name":"apply_patch"},{"type":"local_shell"},{"type":"tool_search","execution":"client"},{"type":"namespace","name":"n","tools":[{"type":"function","name":"f"}]}],"tool_choice":"auto"`), none},
		{"a search plugin that is off", pathChat, chatWith(`"plugins":[{"id":"web","enabled":false},{"id":"response-healing"}],"web_search_options":null`), none},
		{"a function in Gemini", pathGemini, geminiWith(`"tools":[{"functionDeclarations":[{"name":"googleSearch","parameters":{"type":"object"}}]}],`, `,"responseModalities":["TEXT"]`), none},
	} {
		for _, f := range features {
			resp, b := x.do("POST", c.path, keys[f], c.body)
			want := 200
			if slices.Contains(c.uses, f) {
				want = 403
			}
			if resp.StatusCode != want || (want == 403 && !strings.Contains(b, "may not use "+f)) {
				t.Errorf("%s, with %s blocked: got %d %s, want %d", c.what, f, resp.StatusCode, b, want)
			}
		}
	}
}

func TestABlockedFeatureIsRefusedInAModelThatHasItByItself(t *testing.T) {
	var down atomic.Bool
	const models = `{"data":[
		{"id":"claude-opus-5-5","architecture":{"output_modalities":["text"]},"pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"perplexity/sonar","architecture":{"output_modalities":["text"]},"pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"google/gemini-nano-banana-3","architecture":{"output_modalities":["image","text"]},"pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"openai/gpt-audio","pricing":{"prompt":"0.000001","completion":"0.000001"}},
		{"id":"typesafe/jev-router","pricing":{"prompt":"-1","completion":"-1"}},
		{"id":"openrouter/free","architecture":{"output_modalities":["text"]},"pricing":{"prompt":"0.000001","completion":"0.000001"}}]}`
	x := newCleanGateway(t)
	back := newFailingBackend(t, models, &down, 429, `{"error":{"message":"busy"}}`)
	putOpenRouterBackend(x, back.server.URL, paidPrice, 0)
	body := func(model string) string { return strings.Replace(opus, "claude-opus-5-5", model, 1) }

	open := restrictedKey(x, `{}`)
	for model, uses := range map[string][]string{
		"claude-opus-5-5":             nil,
		"perplexity/sonar":            {featureWebSearch},
		"google/gemini-nano-banana-3": {featureImages},
		"openai/gpt-audio":            {featureAudio},
		"openrouter/free":             features,
		"typesafe/jev-router":         features,
	} {
		if resp, b := x.do("POST", pathMessages, open, body(model)); resp.StatusCode != 200 {
			t.Errorf("%s with nothing blocked: got %d %s", model, resp.StatusCode, b)
		}
		for _, f := range features {
			k := restrictedKey(x, `{"block":["`+f+`"]}`)
			blocked := slices.Contains(uses, f)
			if resp, b := x.do("POST", pathMessages, k, body(model)); (resp.StatusCode == 403) != blocked {
				t.Errorf("%s with %s blocked: got %d %s", model, f, resp.StatusCode, b)
			}
			if _, list := x.do("GET", "/v1/models", k, ""); strings.Contains(list, `"openrouter/`+model+`"`) == blocked {
				t.Errorf("%s with %s blocked: the list of models is %s", model, f, list)
			}
		}
	}

	// A variant or a preset in the name is not in the backend's list of models, so no key can use it.
	for _, model := range []string{"claude-opus-5-5:online", "@preset/x", "claude-opus-5-5@preset/x"} {
		if resp, b := x.do("POST", pathMessages, open, body(model)); resp.StatusCode != 404 {
			t.Errorf("%s: got %d %s, want 404", model, resp.StatusCode, b)
		}
	}

	x.admin("PUT", "/api/fallbacks", `{"fallbacks":{"claude-opus-5-5":["perplexity/sonar"]}}`, 200)
	down.Store(true)
	back.reset()
	if resp, b := x.do("POST", pathMessages, restrictedKey(x, `{"block":["web_search"]}`), opus); resp.StatusCode != 429 || len(back.recorded()) != 1 {
		t.Errorf("a fallback to a model that searches: got %d %s after %d calls, want the first backend's 429", resp.StatusCode, b, len(back.recorded()))
	}
}

func TestACallLargerThanItsKeyAllowsIsRefused(t *testing.T) {
	x, _ := startWithGoogle(t, answer)
	small := restrictedKey(x, fmt.Sprintf(`{"max_request_bytes":%d}`, len(opus)))
	short := restrictedKey(x, `{"max_output_tokens":100}`)
	const gem = `{"contents":[{"parts":[{"text":"hi"}]}]`
	for _, c := range []struct {
		what, path, key, body string
		want                  int
	}{
		{"as many bytes as allowed", pathMessages, small, opus, 200},
		{"a byte more", pathMessages, small, opus + " ", 403},
		{"a byte more in Gemini", pathGemini, small, gem + strings.Repeat(" ", len(opus)-len(gem)) + "}", 403},
		{"a byte more in a token count", pathCount, small, gem + strings.Repeat(" ", len(opus)-len(gem)) + "}", 403},
		{"as long an answer as allowed", pathMessages, short, opus, 200},
		{"a longer answer", pathMessages, short, strings.Replace(opus, `100`, `101`, 1), 403},
		{"no length in Responses", pathResponses, short, `{"model":"gpt-6.1-terra","input":"hi"}`, 403},
		{"a length in a field that Chat has and Responses ignores", pathResponses, short, `{"model":"gpt-6.1-terra","input":"hi","max_tokens":5}`, 403},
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

func TestAnEmbeddingCallObeysItsKeysRestrictions(t *testing.T) {
	x := startEmbeddingsGateway(t)
	fb := newFakeEmbeddingsBackend(t, nil)
	x.admin("PUT", "/api/backends/openrouter", `{"base_url":"`+fb.server.URL+`","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":10,"output":50}}`, 200)
	k := restrictedKey(x, `{"block":["images"],"max_output_tokens":1}`)
	if resp, b := x.do("POST", "/v1/embeddings", k, `{"model":"text-embedding-3-small","input":"hi"}`); resp.StatusCode != 200 {
		t.Errorf("text: got %d %s", resp.StatusCode, b)
	}
	if resp, b := x.do("POST", "/v1/embeddings", k, `{"model":"text-embedding-3-small","input":[{"content":[{"type":"image_url","image_url":{"url":"https://x/y.png"}}]}]}`); resp.StatusCode != 403 {
		t.Errorf("an image: got %d %s, want 403", resp.StatusCode, b)
	}
	pdfless := restrictedKey(x, `{"block":["pdfs"]}`)
	if resp, b := x.do("POST", "/v1/embeddings", pdfless, `{"model":"text-embedding-3-small","input":[{"content":[{"type":"input_file","input_file":{"data":"data:application/pdf;base64,JVBERi0x"}}]}]}`); resp.StatusCode != 403 {
		t.Errorf("a PDF: got %d %s, want 403", resp.StatusCode, b)
	}
}

func TestAnAdministratorChangesAKeysRestrictions(t *testing.T) {
	x := start(t, answer)
	k := x.key(roomy)
	const searching = `{"model":"gpt-6.1-terra","tools":[{"type":"web_search"}],"input":"hi"}`
	path := fmt.Sprintf("/api/keys/%d/restrictions", tokKeyID(t, x, k))
	expect := func(what string, want int) {
		t.Helper()
		if resp, b := x.do("POST", pathResponses, k, searching); resp.StatusCode != want {
			t.Errorf("%s: got %d %s, want %d", what, resp.StatusCode, b, want)
		}
	}
	expect("a key with no restrictions", 200)
	x.admin("PUT", path, `{"block":["web_search"]}`, 200)
	expect("the same key after web search is blocked", 403)
	if list := x.admin("GET", "/api/keys", "", 200); !strings.Contains(list, `"restrictions":{"block":["web_search"]}`) {
		t.Errorf("the list of keys is %s", list)
	}
	for _, body := range []string{`{"block":["web_serach"]}`, `{"blocks":["images"]}`, `{"max_output_tokens":0}`, `{"max_request_bytes":-1}`} {
		x.admin("PUT", path, body, 400)
		x.admin("POST", "/api/keys", `{"name":"wrong","limits":[{"period":"day","usd":5}],"restrictions":`+body+`}`, 400)
	}
	expect("the same key after changes that were refused", 403)
	x.admin("PUT", path, `{}`, 200)
	expect("the same key after its restrictions are lifted", 200)
	x.admin("PUT", "/api/keys/999999/restrictions", `{}`, 404)
}

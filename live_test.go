package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"strings"
	"sync/atomic"
	"testing"
)

// countingBackend answers in every format as a real backend does, and writes 50 tokens or as many as allowed.
func countingBackend(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var q struct {
		Stream     bool              `json:"stream"`
		Limit1     int64             `json:"max_tokens"`
		Limit2     int64             `json:"max_output_tokens"`
		Limit3     int64             `json:"max_completion_tokens"`
		Tools      []json.RawMessage `json:"tools"`
		Generation struct {
			Limit float64 `json:"maxOutputTokens"`
		} `json:"generationConfig"`
	}
	// The odd spelling of a number is not one that an int64 can be read from.
	json.Unmarshal(bytes.ReplaceAll(body, []byte(".0e0"), nil), &q)
	out := int64(50)
	if limit := q.Limit1 + q.Limit2 + q.Limit3 + int64(q.Generation.Limit); limit > 0 {
		out = min(out, limit)
	}
	events := func(lines ...string) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range lines {
			fmt.Fprintf(w, "data: %s\n\n", l)
			w.(http.Flusher).Flush()
		}
	}
	switch r.URL.Path {
	case pathMessages:
		use := fmt.Sprintf(`"usage":{"input_tokens":20,"output_tokens":%d,"server_tool_use":{"web_search_requests":%d}}`, out, len(q.Tools))
		if q.Stream {
			events(`{"type":"message_start","message":{"model":"claude-opus-5.5","usage":{"input_tokens":20,"output_tokens":1}}}`,
				`{"type":"message_delta",`+use+`}`, `{"type":"message_stop"}`)
			return
		}
		io.WriteString(w, `{"model":"claude-opus-5.5",`+use+`}`)
	case pathResponses:
		search := strings.Repeat(`{"type":"web_search_call","status":"completed","action":{"type":"search"}}`, len(q.Tools))
		answer := fmt.Sprintf(`{"model":"openai/gpt-6.1-terra","output":[%s],"usage":{"input_tokens":20,"output_tokens":%d}}`, search, out)
		if q.Stream {
			events(`{"type":"response.created"}`, `{"type":"response.completed","response":`+answer+`}`)
			return
		}
		io.WriteString(w, answer)
	case pathChat:
		answer := fmt.Sprintf(`{"model":"openai/gpt-6.1-terra","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":%d}}`, out)
		if q.Stream {
			events(`{"choices":[{"delta":{"content":"1"}}]}`, answer, `[DONE]`)
			return
		}
		io.WriteString(w, answer)
	default:
		grounding := ""
		if len(q.Tools) > 0 {
			grounding = `,"groundingMetadata":{"webSearchQueries":["go"]}`
		}
		answer := fmt.Sprintf(`{"candidates":[{"finishReason":"STOP"%s}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":%d,"totalTokenCount":%d},"modelVersion":"gemini-helium"}`, grounding, out, 20+out)
		if strings.Contains(r.URL.Path, ":stream") {
			events(answer)
			return
		}
		io.WriteString(w, answer)
	}
}

// The live suite runs against real backends only by hand, because it spends money. Here it runs against fake ones.
func TestTheLiveSuiteTellsAnHonestBackendFromAFalseOne(t *testing.T) {
	var made atomic.Int64
	var lies atomic.Bool
	backend := func(w http.ResponseWriter, r *http.Request) {
		made.Add(1)
		if lies.Load() {
			if r.URL.Path == pathMessages { // writes past the limit
				io.WriteString(w, `{"model":"claude-opus-5.5","usage":{"input_tokens":20,"output_tokens":5000}}`)
				return
			}
			io.WriteString(w, `{"model":"openai/gpt-6.1-terra"}`) // does not say what it used
			return
		}
		countingBackend(w, r)
	}
	x := start(t, backend)
	fg := newFakeGoogle(t, backend)
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":1,"output":1},"position":2}`,
		fg.server.URL), 200)
	made.Store(0)
	live := func(args ...string) (string, error) {
		cmd := exec.Command("go", append([]string{"run", "./live", "--url", x.url}, args...)...)
		cmd.Env = append(cmd.Environ(), "IC_ADMIN_TOKEN="+testAdmin)
		out, err := cmd.CombinedOutput()
		x.s.running.Wait()
		return string(out), err
	}

	if out, err := live(); err != nil || made.Load() != 0 || !strings.Contains(out, "google, gemini, gemini-helium: web search") {
		t.Errorf("without --spend: %v after %d calls\n%s", err, made.Load(), out)
	}
	if out, err := live("-spend", "20"); err == nil || made.Load() != 0 {
		t.Errorf("-spend with one dash: %v after %d calls, want it refused\n%s", err, made.Load(), out)
	}
	if out, err := live("--spend", "20"); err != nil || made.Load() != 22 || !strings.Contains(out, "22 passed, 0 failed, 0 not checked") {
		t.Errorf("honest backends: %v after %d calls\n%s", err, made.Load(), out)
	}
	if out, err := live("--spend", "0.01", "--backend", "fake"); !strings.Contains(out, "caller hangs up: the money left does not cover what the call holds: {\"error\"") {
		t.Errorf("too little money: %v\n%s", err, out)
	}
	lies.Store(true)
	out, err := live("--spend", "20", "--backend", "fake")
	if err == nil || !strings.Contains(out, "plain: the backend wrote more than the 64 tokens") || !strings.Contains(out, "plain: the gateway could not read the use") {
		t.Errorf("a false backend: %v\n%s", err, out)
	}
	if keys := x.admin("GET", "/api/keys", "", 200); strings.Contains(keys, `"revoked_at":null`) {
		t.Errorf("a key of the suite still works: %s", keys)
	}
}

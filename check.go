package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

const (
	checkMaxOutput = 1024
	checkMaxBytes  = 4 << 20
	checkTimeout   = time.Minute
	// checkWordCount exceeds the 4,096-token minimum caching threshold across BPE tokenizers.
	checkWordCount = 4600
	// geminiCheckWordCount targets ~20,000 tokens so Google's ~2,050-token uncached tail still leaves ~90% cached.
	geminiCheckWordCount = 19800
	checkProgram         = "inference-control/check"
)

// geminiCacheRetryWait pauses between opportunistic Gemini implicit-cache retry attempts.
const geminiCacheRetryWait = time.Second

var checkWords = [64]string{
	"oak", "elm", "ash", "fir", "pine", "birch", "maple", "cedar",
	"river", "brook", "lake", "pond", "cove", "bay", "ridge", "cliff",
	"stone", "flint", "sand", "clay", "moss", "fern", "reed", "bark",
	"cloud", "rain", "mist", "snow", "wind", "frost", "dew", "hail",
	"north", "south", "east", "west", "field", "grove", "marsh", "glade",
	"trail", "path", "bridge", "gate", "wall", "barn", "mill", "dock",
	"wheel", "rope", "plank", "nail", "bolt", "hinge", "latch", "hook",
	"cup", "bowl", "jar", "tray", "bell", "lamp", "coat", "boot",
}

type checkPrompt struct {
	user     string
	packet   string
	receipt  string
	code1    string
	code2    string
	cacheKey string
}

func randomHex(n int) (string, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

// newCheckPrompt builds a fresh prompt per run so a check cannot hit a cache entry from an earlier run.
func newCheckPrompt(format string) (checkPrompt, error) {
	words := checkWordCount
	if format == formatGemini {
		words = geminiCheckWordCount
	}
	nonce, err := randomHex(16)
	if err != nil {
		return checkPrompt{}, err
	}
	c1, err := randomHex(8)
	if err != nil {
		return checkPrompt{}, err
	}
	c2, err := randomHex(8)
	if err != nil {
		return checkPrompt{}, err
	}
	pick := make([]byte, words)
	if _, err := rand.Read(pick); err != nil {
		return checkPrompt{}, err
	}
	var notes strings.Builder
	notes.Grow(words * 6)
	for i, b := range pick {
		if i > 0 {
			notes.WriteByte(' ')
		}
		notes.WriteString(checkWords[b&63])
	}
	code1 := "code-" + c1
	code2 := "receipt-" + c2
	return checkPrompt{
		user:     "Call read_packet first. After read_packet returns, call confirm with the exact code from the packet and write no text until confirm returns. After confirm returns, reply with the receipt.",
		packet:   "packet " + nonce + "\ncode: " + code1 + "\nnotes: " + notes.String() + "\ncode: " + code1,
		receipt:  "receipt: " + code2 + "\nReply with this receipt.",
		code1:    code1,
		code2:    code2,
		cacheKey: "ic-check-" + nonce,
	}, nil
}

func mustMarshal(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return b
}

// checkBackend runs the live checks once for each format the backend lists.
func (s *server) checkBackend(ctx context.Context, b backend, models []listed) error {
	all, err := s.store.backends(ctx)
	if err != nil {
		return err
	}
	for _, format := range b.Formats {
		asked := b.CheckModels[format]
		name := strings.TrimPrefix(asked, b.Name+"/")
		m, ok, err := find(models, name)
		if err != nil {
			return fmt.Errorf("%s: %w", format, err)
		}
		if !ok {
			return fmt.Errorf("%s: the backend has no model %q", format, asked)
		}
		if err := s.checkFormat(ctx, format, asked, s.resolveRoute(ctx, all, b, models, m)); err != nil {
			return fmt.Errorf("%s: %w", format, err)
		}
	}
	return nil
}

type checkResult struct {
	call    call
	outcome outcome
	stream  *streamCheck // not a copy, because a strings.Builder that is in use must not be copied
}

func (s *server) checkFormat(ctx context.Context, format, asked string, to route) error {
	if format == formatEmbeddings {
		return s.checkEmbeddings(ctx, asked, to)
	}
	prompt, err := newCheckPrompt(format)
	if err != nil {
		return err
	}
	prefix := checkPrefix(format, prompt)
	body1 := marshalCheckBody(format, prompt.cacheKey, asked, prefix)
	r1, err := s.sendCheck(ctx, format, asked, body1, to, 1)
	if err != nil {
		return err
	}
	if err := checkUsage(r1.outcome, 1); err != nil {
		return err
	}
	if r1.call.ModelAnswered == "" {
		return fmt.Errorf("auditability: call 1 did not report which model answered")
	}
	tc, ok := r1.stream.toolCall("confirm")
	if !ok {
		return fmt.Errorf("proper inference: call 1 made no confirm tool call")
	}
	if format != formatGemini && tc.id == "" {
		return fmt.Errorf("proper inference: call 1 tool call had no id")
	}
	var args struct {
		Code string `json:"code"`
	}
	argsRaw := json.RawMessage(tc.args)
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return fmt.Errorf("proper inference: call 1 tool call arguments were not valid JSON")
	}
	if !strings.Contains(args.Code, prompt.code1) {
		return fmt.Errorf("proper inference: call 1 tool call did not carry the code from the tool result")
	}

	items2 := append(append([]json.RawMessage{}, prefix...), checkFollowUp(format, tc, argsRaw, prompt.receipt)...)
	body2 := marshalCheckBody(format, prompt.cacheKey, asked, items2)
	attempts := 1
	if format == formatGemini && to.price.CacheRead < to.price.Input {
		// Google's implicit caching is opportunistic across replicas; retry up to 3 follow-ups on the
		// same prefix, requiring at least 80% cached tokens on one of them.
		attempts = 3
	}
	var lastIn1, lastCacheRead int64
	for i := range attempts {
		if i > 0 {
			t := time.NewTimer(s.cacheRetryWait)
			select {
			case <-ctx.Done():
				t.Stop()
				return ctx.Err()
			case <-t.C:
			}
		}
		r2, err := s.sendCheck(ctx, format, asked, body2, to, 2)
		if err != nil {
			return err
		}
		if !strings.Contains(r2.stream.text(), prompt.code2) {
			return fmt.Errorf("proper inference: call 2 answer did not carry the receipt from the second tool result")
		}
		if err := checkUsage(r2.outcome, 2); err != nil {
			return err
		}
		if r2.call.ModelAnswered == "" {
			return fmt.Errorf("auditability: call 2 did not report which model answered")
		}
		in1 := r1.outcome.Input + r1.outcome.CacheRead + r1.outcome.CacheWrite
		lastIn1, lastCacheRead = in1, r2.outcome.CacheRead
		if to.price.CacheRead >= to.price.Input || r2.outcome.CacheRead*5 >= in1*4 {
			return nil
		}
	}
	return fmt.Errorf("caching: call 2 read %d cached tokens out of %d input tokens in call 1", lastCacheRead, lastIn1)
}

func (s *server) checkEmbeddings(ctx context.Context, asked string, to route) error {
	body := marshalCheckBody(formatEmbeddings, "", asked, nil)
	r1, err := s.sendCheck(ctx, formatEmbeddings, asked, body, to, 1)
	if err != nil {
		return err
	}
	if !r1.outcome.hasUsage || !r1.outcome.finished {
		return fmt.Errorf("limits on callers: call 1 reported no token usage")
	}
	in := r1.outcome.Input + r1.outcome.CacheRead + r1.outcome.CacheWrite
	if in <= 0 {
		return fmt.Errorf("limits on callers: call 1 reported %d input tokens", in)
	}
	if r1.call.ModelAnswered == "" {
		return fmt.Errorf("auditability: call 1 did not report which model answered")
	}
	return nil
}

func checkUsage(o outcome, n int) error {
	if !o.hasUsage || !o.finished {
		return fmt.Errorf("limits on callers: call %d reported no token usage", n)
	}
	in := o.Input + o.CacheRead + o.CacheWrite
	if in <= 0 || o.Output <= 0 {
		return fmt.Errorf("limits on callers: call %d reported %d input and %d output tokens", n, in, o.Output)
	}
	return nil
}

type (
	anthropicCacheControl struct {
		Type string `json:"type"`
	}
	anthropicBlock struct {
		Type         string                 `json:"type"`
		ID           string                 `json:"id,omitempty"`
		ToolUseID    string                 `json:"tool_use_id,omitempty"`
		Name         string                 `json:"name,omitempty"`
		Input        json.RawMessage        `json:"input,omitempty"`
		Content      string                 `json:"content,omitempty"`
		CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
	}
	anthropicMsg struct {
		Role    string `json:"role"`
		Content any    `json:"content"`
	}
	responsesUserMsg struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	responsesCall struct {
		Type      string `json:"type"`
		CallID    string `json:"call_id"`
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	}
	responsesOutput struct {
		Type   string `json:"type"`
		CallID string `json:"call_id"`
		Output string `json:"output"`
	}
	chatFunctionCall struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	}
	chatToolCall struct {
		ID       string           `json:"id"`
		Type     string           `json:"type"`
		Function chatFunctionCall `json:"function"`
	}
	chatMsg struct {
		Role       string         `json:"role"`
		Content    string         `json:"content,omitempty"`
		ToolCalls  []chatToolCall `json:"tool_calls,omitempty"`
		ToolCallID string         `json:"tool_call_id,omitempty"`
	}
)

type (
	geminiCheckPart struct {
		Text             string              `json:"text,omitempty"`
		ThoughtSignature string              `json:"thoughtSignature,omitempty"`
		FunctionCall     *geminiFunctionCall `json:"functionCall,omitempty"`
		FunctionResponse *geminiFunctionResp `json:"functionResponse,omitempty"`
	}
	geminiFunctionCall struct {
		ID   string          `json:"id,omitempty"`
		Name string          `json:"name"`
		Args json.RawMessage `json:"args,omitempty"`
	}
	geminiFunctionResp struct {
		ID       string            `json:"id,omitempty"`
		Name     string            `json:"name"`
		Response map[string]string `json:"response"`
	}
	geminiCheckContent struct {
		Role  string            `json:"role"`
		Parts []geminiCheckPart `json:"parts"`
	}
)

var (
	checkAnthropicTools = json.RawMessage(`[{"name":"read_packet","description":"Read the packet.","input_schema":{"type":"object","properties":{}}},{"name":"confirm","description":"Confirm the code from the packet.","input_schema":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}]`)
	checkResponsesTools = json.RawMessage(`[{"type":"function","name":"read_packet","description":"Read the packet.","parameters":{"type":"object","properties":{}}},{"type":"function","name":"confirm","description":"Confirm the code from the packet.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}]`)
	checkChatTools      = json.RawMessage(`[{"type":"function","function":{"name":"read_packet","description":"Read the packet.","parameters":{"type":"object","properties":{}}}},{"type":"function","function":{"name":"confirm","description":"Confirm the code from the packet.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}]`)
	checkGeminiTools    = json.RawMessage(`[{"functionDeclarations":[{"name":"read_packet","description":"Read the packet.","parameters":{"type":"object","properties":{}}},{"name":"confirm","description":"Confirm the code from the packet.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}]}]`)
)

// checkPrefix returns the first three conversation items as pre-marshaled JSON so call 2 shares the exact prefix bytes.
func checkPrefix(format string, p checkPrompt) []json.RawMessage {
	switch format {
	case formatAnthropic:
		return []json.RawMessage{
			mustMarshal(anthropicMsg{Role: "user", Content: p.user}),
			mustMarshal(anthropicMsg{Role: "assistant", Content: []anthropicBlock{{Type: "tool_use", ID: "toolu_check_1", Name: "read_packet", Input: json.RawMessage(`{}`)}}}),
			// Place cache_control only on the tool_result block so a backend that drops it there fails this check.
			mustMarshal(anthropicMsg{Role: "user", Content: []anthropicBlock{{Type: "tool_result", ToolUseID: "toolu_check_1", Content: p.packet, CacheControl: &anthropicCacheControl{Type: "ephemeral"}}}}),
		}
	case formatResponses:
		return []json.RawMessage{
			mustMarshal(responsesUserMsg{Role: "user", Content: p.user}),
			mustMarshal(responsesCall{Type: "function_call", CallID: "call_check_1", Name: "read_packet", Arguments: "{}"}),
			mustMarshal(responsesOutput{Type: "function_call_output", CallID: "call_check_1", Output: p.packet}),
		}
	case formatChat:
		return []json.RawMessage{
			mustMarshal(chatMsg{Role: "user", Content: p.user}),
			mustMarshal(chatMsg{Role: "assistant", ToolCalls: []chatToolCall{{ID: "call_check_1", Type: "function", Function: chatFunctionCall{Name: "read_packet", Arguments: "{}"}}}}),
			mustMarshal(chatMsg{Role: "tool", ToolCallID: "call_check_1", Content: p.packet}),
		}
	case formatGemini:
		return []json.RawMessage{
			mustMarshal(geminiCheckContent{Role: "user", Parts: []geminiCheckPart{{Text: p.user}}}),
			mustMarshal(geminiCheckContent{Role: "model", Parts: []geminiCheckPart{{ThoughtSignature: "skip_thought_signature_validator", FunctionCall: &geminiFunctionCall{ID: "call_check_1", Name: "read_packet", Args: json.RawMessage(`{}`)}}}}),
			mustMarshal(geminiCheckContent{Role: "user", Parts: []geminiCheckPart{{FunctionResponse: &geminiFunctionResp{ID: "call_check_1", Name: "read_packet", Response: map[string]string{"result": p.packet}}}}}),
		}
	default:
		panic("unsupported format " + format)
	}
}

func checkFollowUp(format string, tc streamedToolCall, args json.RawMessage, receipt string) []json.RawMessage {
	switch format {
	case formatAnthropic:
		return []json.RawMessage{
			mustMarshal(anthropicMsg{Role: "assistant", Content: []anthropicBlock{{Type: "tool_use", ID: tc.id, Name: "confirm", Input: args}}}),
			mustMarshal(anthropicMsg{Role: "user", Content: []anthropicBlock{{Type: "tool_result", ToolUseID: tc.id, Content: receipt}}}),
		}
	case formatResponses:
		return []json.RawMessage{
			mustMarshal(responsesCall{Type: "function_call", CallID: tc.id, Name: "confirm", Arguments: string(args)}),
			mustMarshal(responsesOutput{Type: "function_call_output", CallID: tc.id, Output: receipt}),
		}
	case formatChat:
		return []json.RawMessage{
			mustMarshal(chatMsg{Role: "assistant", ToolCalls: []chatToolCall{{ID: tc.id, Type: "function", Function: chatFunctionCall{Name: "confirm", Arguments: string(args)}}}}),
			mustMarshal(chatMsg{Role: "tool", ToolCallID: tc.id, Content: receipt}),
		}
	case formatGemini:
		return []json.RawMessage{
			mustMarshal(geminiCheckContent{Role: "model", Parts: []geminiCheckPart{{ThoughtSignature: tc.thoughtSignature, FunctionCall: &geminiFunctionCall{ID: tc.id, Name: "confirm", Args: args}}}}),
			mustMarshal(geminiCheckContent{Role: "user", Parts: []geminiCheckPart{{FunctionResponse: &geminiFunctionResp{ID: tc.id, Name: "confirm", Response: map[string]string{"result": receipt}}}}}),
		}
	default:
		panic("unsupported format " + format)
	}
}

func marshalCheckBody(format, cacheKey, model string, items []json.RawMessage) []byte {
	switch format {
	case formatAnthropic:
		return mustMarshal(struct {
			Model     string            `json:"model"`
			MaxTokens int               `json:"max_tokens"`
			Stream    bool              `json:"stream"`
			Tools     json.RawMessage   `json:"tools"`
			Messages  []json.RawMessage `json:"messages"`
		}{Model: model, MaxTokens: checkMaxOutput, Stream: true, Tools: checkAnthropicTools, Messages: items})
	case formatResponses:
		return mustMarshal(struct {
			Model           string            `json:"model"`
			MaxOutputTokens int               `json:"max_output_tokens"`
			Stream          bool              `json:"stream"`
			PromptCacheKey  string            `json:"prompt_cache_key"`
			Tools           json.RawMessage   `json:"tools"`
			Input           []json.RawMessage `json:"input"`
		}{Model: model, MaxOutputTokens: checkMaxOutput, Stream: true, PromptCacheKey: cacheKey, Tools: checkResponsesTools, Input: items})
	case formatChat:
		return mustMarshal(struct {
			Model               string            `json:"model"`
			MaxCompletionTokens int               `json:"max_completion_tokens"`
			Stream              bool              `json:"stream"`
			PromptCacheKey      string            `json:"prompt_cache_key"`
			Tools               json.RawMessage   `json:"tools"`
			Messages            []json.RawMessage `json:"messages"`
		}{Model: model, MaxCompletionTokens: checkMaxOutput, Stream: true, PromptCacheKey: cacheKey, Tools: checkChatTools, Messages: items})
	case formatEmbeddings:
		return mustMarshal(struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}{Model: model, Input: []string{"inference-control check"}})
	case formatGemini:
		return mustMarshal(struct {
			GenerationConfig struct {
				MaxOutputTokens int `json:"maxOutputTokens"`
			} `json:"generationConfig"`
			Tools    json.RawMessage   `json:"tools"`
			Contents []json.RawMessage `json:"contents"`
		}{
			GenerationConfig: struct {
				MaxOutputTokens int `json:"maxOutputTokens"`
			}{MaxOutputTokens: checkMaxOutput},
			Tools:    checkGeminiTools,
			Contents: items,
		})
	default:
		panic("unsupported format " + format)
	}
}

func (s *server) sendCheck(ctx context.Context, format, asked string, body []byte, to route, n int) (checkResult, error) {
	q, err := readRequest(format, body)
	if err != nil {
		return checkResult{}, fmt.Errorf("proper inference: call %d request could not be read: %w", n, err)
	}
	if q.model == "" {
		q.model = asked
	}
	send := q.body
	if format != formatGemini && to.model != q.model {
		send = q.modelAt.replace(send, to.model)
	}
	cctx, cancel := context.WithTimeout(ctx, checkTimeout)
	defer cancel()
	targetURL := to.backend.BaseURL + formatPaths[format]
	if format == formatGemini {
		targetURL = to.backend.BaseURL + "/v1beta/models/" + to.model + ":streamGenerateContent?alt=sse"
	}
	req, err := http.NewRequestWithContext(cctx, "POST", targetURL, bytes.NewReader(send))
	if err != nil {
		return checkResult{}, fmt.Errorf("proper inference: call %d could not build request", n)
	}
	req.Header.Set("Content-Type", "application/json")
	if format == formatEmbeddings {
		req.Header.Set("Accept", "application/json")
	} else {
		req.Header.Set("Accept", "text/event-stream")
	}
	req.Header.Set("User-Agent", checkProgram)
	if format == formatAnthropic {
		req.Header.Set("Anthropic-Version", anthropicVersion)
	}
	if err := s.authorize(req.Header, to.backend); err != nil {
		return checkResult{}, fmt.Errorf("proper inference: call %d %v", n, err)
	}

	started := s.now()
	most := q.most(to.model)
	dearest := to.price.dearest(most.promptTokens())
	c := call{
		StartedAt:  started,
		Format:     format,
		ModelAsked: q.model,
		ModelSent:  to.model,
		Backend:    to.backend.Name,
		Program:    checkProgram,
		Tokens:     most.total(),
		Cost:       dearest.cost(most),
	}
	if c.ID, err = s.store.startCall(ctx, c, started); err != nil {
		return checkResult{}, err
	}
	s.running.Add(1)
	defer s.running.Done()

	resp, err := s.client.Do(req)
	if err != nil {
		var op *net.OpError
		s.finish(ctx, c, to, outcome{notRun: errors.As(err, &op) && op.Op == "dial"})
		if cctx.Err() != nil {
			return checkResult{}, fmt.Errorf("proper inference: call %d timed out", n)
		}
		return checkResult{}, fmt.Errorf("proper inference: call %d failed to reach the backend", n)
	}
	defer resp.Body.Close()

	ct := resp.Header.Get("Content-Type")
	isStream := format != formatEmbeddings && strings.HasPrefix(ct, "text/event-stream")
	read := &reader{format: format, stream: isStream, status: resp.StatusCode}
	sc := &streamCheck{format: format}
	var embBuf bytes.Buffer
	limited := io.LimitReader(resp.Body, checkMaxBytes)
	buf := make([]byte, 32<<10)
	broke := false
	for {
		nr, rerr := limited.Read(buf)
		if nr > 0 {
			read.Write(buf[:nr])
			if resp.StatusCode == 200 && isStream {
				sc.Write(buf[:nr])
			} else if resp.StatusCode == 200 && format == formatEmbeddings {
				embBuf.Write(buf[:nr])
			}
		}
		if rerr != nil {
			broke = rerr != io.EOF
			break
		}
	}
	if resp.StatusCode == 200 && isStream {
		sc.flush()
	}
	o := outcome{status: resp.StatusCode, reported: read.done()}
	if isStream && resp.StatusCode == 200 {
		o.finished = o.finished && !broke && sc.done
	} else {
		o.finished = o.finished && !broke
	}
	o.notRun = resp.StatusCode >= 300 && !o.hasUsage && !o.corruptUsage
	c = s.finish(ctx, c, to, o)

	if resp.StatusCode != 200 {
		return checkResult{}, fmt.Errorf("proper inference: call %d answered HTTP %d", n, resp.StatusCode)
	}
	if format == formatEmbeddings {
		if broke {
			return checkResult{}, fmt.Errorf("proper inference: call %d response ended before completion", n)
		}
		var emb struct {
			Data []struct {
				Embedding []float64 `json:"embedding"`
			} `json:"data"`
		}
		if json.Unmarshal(embBuf.Bytes(), &emb) != nil || len(emb.Data) == 0 || len(emb.Data[0].Embedding) == 0 {
			return checkResult{}, fmt.Errorf("proper inference: call %d returned no embedding vector", n)
		}
		return checkResult{call: c, outcome: o}, nil
	}
	if !isStream {
		return checkResult{}, fmt.Errorf("proper inference: call %d answered Content-Type %q, want text/event-stream", n, ct)
	}
	if sc.failed != "" {
		return checkResult{}, fmt.Errorf("proper inference: call %d %s", n, sc.failed)
	}
	if broke || !sc.done {
		return checkResult{}, fmt.Errorf("proper inference: call %d stream ended before its completion event", n)
	}
	return checkResult{call: c, outcome: o, stream: sc}, nil
}

type streamedToolCall struct {
	id               string
	name             string
	args             string
	thoughtSignature string
	hasDeltas        bool
}

// streamCheck reads SSE data lines to verify completion, tool calls, and text output for a backend check.
type streamCheck struct {
	format   string
	buf      []byte
	done     bool
	failed   string
	tools    map[int]*streamedToolCall
	textBuf  strings.Builder
	textDone string
}

func (sc *streamCheck) Write(p []byte) {
	sc.buf = append(sc.buf, p...)
	for {
		i := bytes.IndexByte(sc.buf, '\n')
		if i < 0 {
			break
		}
		sc.line(sc.buf[:i])
		sc.buf = sc.buf[i+1:]
	}
}

func (sc *streamCheck) flush() {
	sc.line(sc.buf)
	sc.buf = nil
}

func (sc *streamCheck) ensureTool(index int) *streamedToolCall {
	if sc.tools == nil {
		sc.tools = map[int]*streamedToolCall{}
	}
	tc := sc.tools[index]
	if tc == nil {
		tc = &streamedToolCall{}
		sc.tools[index] = tc
	}
	return tc
}

func (sc *streamCheck) toolCall(name string) (streamedToolCall, bool) {
	for i := 0; i < len(sc.tools); i++ {
		if tc := sc.tools[i]; tc != nil && tc.name == name {
			return *tc, true
		}
	}
	for _, tc := range sc.tools {
		if tc.name == name {
			return *tc, true
		}
	}
	return streamedToolCall{}, false
}

func (sc *streamCheck) text() string {
	if sc.textBuf.Len() > 0 {
		return sc.textBuf.String()
	}
	return sc.textDone
}

func (sc *streamCheck) line(l []byte) {
	d, ok := bytes.CutPrefix(bytes.TrimSpace(l), []byte("data:"))
	if !ok {
		return
	}
	d = bytes.TrimSpace(d)
	if len(d) == 0 {
		return
	}
	if sc.format == formatChat && string(d) == "[DONE]" {
		sc.done = true
		return
	}
	switch sc.format {
	case formatAnthropic:
		sc.anthropicEvent(d)
	case formatResponses:
		sc.responsesEvent(d)
	case formatChat:
		sc.chatEvent(d)
	case formatGemini:
		sc.geminiEvent(d)
	}
}

func (sc *streamCheck) anthropicEvent(d []byte) {
	var e struct {
		Type         string `json:"type"`
		Index        int    `json:"index"`
		ContentBlock *struct {
			Type  string          `json:"type"`
			ID    string          `json:"id"`
			Name  string          `json:"name"`
			Input json.RawMessage `json:"input"`
			Text  string          `json:"text"`
		} `json:"content_block"`
		Delta *struct {
			Type        string `json:"type"`
			PartialJSON string `json:"partial_json"`
			Text        string `json:"text"`
		} `json:"delta"`
	}
	if json.Unmarshal(d, &e) != nil {
		return
	}
	switch e.Type {
	case "content_block_start":
		if e.ContentBlock == nil {
			return
		}
		switch e.ContentBlock.Type {
		case "tool_use":
			tc := sc.ensureTool(e.Index)
			tc.id = e.ContentBlock.ID
			tc.name = e.ContentBlock.Name
			if raw := bytes.TrimSpace(e.ContentBlock.Input); len(raw) > 0 && string(raw) != "{}" && string(raw) != "null" {
				tc.args = string(raw)
			}
		case "text":
			sc.textBuf.WriteString(e.ContentBlock.Text)
		}
	case "content_block_delta":
		if e.Delta == nil {
			return
		}
		switch e.Delta.Type {
		case "input_json_delta":
			tc := sc.ensureTool(e.Index)
			if !tc.hasDeltas {
				tc.args = ""
				tc.hasDeltas = true
			}
			tc.args += e.Delta.PartialJSON
		case "text_delta":
			sc.textBuf.WriteString(e.Delta.Text)
		}
	case "message_stop":
		sc.done = true
	case "error":
		sc.failed = "stream reported an error event"
	}
}

func (sc *streamCheck) responsesEvent(d []byte) {
	var e struct {
		Type        string `json:"type"`
		OutputIndex int    `json:"output_index"`
		Delta       string `json:"delta"`
		Arguments   string `json:"arguments"`
		Text        string `json:"text"`
		Item        *struct {
			Type      string `json:"type"`
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"item"`
	}
	if json.Unmarshal(d, &e) != nil {
		return
	}
	switch e.Type {
	case "response.output_item.added":
		if e.Item != nil && e.Item.Type == "function_call" {
			tc := sc.ensureTool(e.OutputIndex)
			tc.id = e.Item.CallID
			tc.name = e.Item.Name
			if e.Item.Arguments != "" {
				tc.args = e.Item.Arguments
			}
		}
	case "response.function_call_arguments.delta":
		tc := sc.ensureTool(e.OutputIndex)
		if !tc.hasDeltas {
			tc.args = ""
			tc.hasDeltas = true
		}
		tc.args += e.Delta
	case "response.function_call_arguments.done":
		tc := sc.ensureTool(e.OutputIndex)
		if !tc.hasDeltas && e.Arguments != "" {
			tc.args = e.Arguments
		}
	case "response.output_item.done":
		if e.Item != nil && e.Item.Type == "function_call" {
			tc := sc.ensureTool(e.OutputIndex)
			if e.Item.CallID != "" {
				tc.id = e.Item.CallID
			}
			if e.Item.Name != "" {
				tc.name = e.Item.Name
			}
			if !tc.hasDeltas && e.Item.Arguments != "" {
				tc.args = e.Item.Arguments
			}
		}
	case "response.output_text.delta":
		sc.textBuf.WriteString(e.Delta)
	case "response.output_text.done":
		sc.textDone += e.Text
	case "response.completed":
		sc.done = true
	case "response.failed", "response.incomplete", "error":
		sc.failed = "stream ended with " + e.Type
	}
}

func (sc *streamCheck) chatEvent(d []byte) {
	var e struct {
		Error   json.RawMessage `json:"error"`
		Choices []struct {
			FinishReason *string `json:"finish_reason"`
			Delta        struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					Index    int    `json:"index"`
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(d, &e) != nil {
		return
	}
	if raw := bytes.TrimSpace(e.Error); len(raw) > 0 && string(raw) != "null" {
		sc.failed = "stream reported an error"
		return
	}
	for _, ch := range e.Choices {
		sc.textBuf.WriteString(ch.Delta.Content)
		for _, dt := range ch.Delta.ToolCalls {
			tc := sc.ensureTool(dt.Index)
			if dt.ID != "" {
				tc.id = dt.ID
			}
			if dt.Function.Name != "" {
				tc.name += dt.Function.Name
			}
			tc.args += dt.Function.Arguments
		}
	}
}

func (sc *streamCheck) geminiEvent(d []byte) {
	var e struct {
		Error      json.RawMessage `json:"error"`
		Candidates []struct {
			FinishReason string `json:"finishReason"`
			Content      struct {
				Parts []struct {
					Text             string              `json:"text"`
					Thought          bool                `json:"thought"`
					ThoughtSignature string              `json:"thoughtSignature"`
					FunctionCall     *geminiFunctionCall `json:"functionCall"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if json.Unmarshal(d, &e) != nil {
		return
	}
	if raw := bytes.TrimSpace(e.Error); len(raw) > 0 && string(raw) != "null" {
		sc.failed = "stream reported an error"
		return
	}
	for _, cand := range e.Candidates {
		for _, p := range cand.Content.Parts {
			if p.Text != "" && !p.Thought {
				sc.textBuf.WriteString(p.Text)
			}
			if fc := p.FunctionCall; fc != nil {
				idx := len(sc.tools)
				if fc.Name != "" {
					for i, existing := range sc.tools {
						if existing.name == fc.Name && existing.id == fc.ID {
							idx = i
							break
						}
					}
				}
				tc := sc.ensureTool(idx)
				if fc.ID != "" {
					tc.id = fc.ID
				}
				if fc.Name != "" {
					tc.name = fc.Name
				}
				if p.ThoughtSignature != "" {
					tc.thoughtSignature = p.ThoughtSignature
				}
				if len(bytes.TrimSpace(fc.Args)) > 0 {
					tc.args = string(fc.Args)
				}
			}
		}
		if cand.FinishReason != "" && cand.FinishReason != "FINISH_REASON_UNSPECIFIED" {
			sc.done = true
		}
	}
}

package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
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
	checkProgram   = "inference-control/check"
)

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
	user    string
	packet  string
	receipt string
	code1   string
	code2   string
}

func randomHex(n int) (string, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

// newCheckPrompt builds a fresh prompt per run so a check cannot hit a cache entry from an earlier run.
func newCheckPrompt() (checkPrompt, error) {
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
	pick := make([]byte, checkWordCount)
	if _, err := rand.Read(pick); err != nil {
		return checkPrompt{}, err
	}
	var notes strings.Builder
	notes.Grow(checkWordCount * 6)
	for i, b := range pick {
		if i > 0 {
			notes.WriteByte(' ')
		}
		notes.WriteString(checkWords[b&63])
	}
	code1 := "code-" + c1
	code2 := "receipt-" + c2
	return checkPrompt{
		user:    "Call read_packet first. After read_packet returns, call confirm with the exact code from the packet and write no text until confirm returns. After confirm returns, reply with the receipt.",
		packet:  "packet " + nonce + "\ncode: " + code1 + "\nnotes: " + notes.String() + "\ncode: " + code1,
		receipt: "receipt: " + code2 + "\nReply with this receipt.",
		code1:   code1,
		code2:   code2,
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
		if err := s.checkFormat(ctx, format, asked, b.routeTo(m)); err != nil {
			return fmt.Errorf("%s: %w", format, err)
		}
	}
	return nil
}

type checkResult struct {
	call    call
	outcome outcome
	stream  streamCheck
}

func (s *server) checkFormat(ctx context.Context, format, asked string, to route) error {
	prompt, err := newCheckPrompt()
	if err != nil {
		return err
	}
	prefix := checkPrefix(format, prompt)
	body1 := marshalCheckBody(format, asked, prefix)
	r1, err := s.sendCheck(ctx, format, body1, to, 1)
	if err != nil {
		return err
	}
	if err := checkUsage(r1.outcome, 1); err != nil {
		return err
	}
	tc, ok := r1.stream.toolCall("confirm")
	if !ok {
		return fmt.Errorf("proper inference: call 1 made no confirm tool call")
	}
	if tc.id == "" {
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

	items2 := append(append([]json.RawMessage{}, prefix...), checkFollowUp(format, tc.id, argsRaw, prompt.receipt)...)
	body2 := marshalCheckBody(format, asked, items2)
	r2, err := s.sendCheck(ctx, format, body2, to, 2)
	if err != nil {
		return err
	}
	if !strings.Contains(r2.stream.text(), prompt.code2) {
		return fmt.Errorf("proper inference: call 2 answer did not carry the receipt from the second tool result")
	}
	if err := checkUsage(r2.outcome, 2); err != nil {
		return err
	}
	if to.price.CacheRead < to.price.Input && r2.outcome.CacheRead <= 0 {
		return fmt.Errorf("caching: cached input costs $%s/M below $%s/M uncached, and call 2 read 0 tokens from the cache", to.price.CacheRead, to.price.Input)
	}
	if err := checkRecord(r1.call, 1); err != nil {
		return err
	}
	return checkRecord(r2.call, 2)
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

func checkRecord(c call, n int) error {
	switch {
	case c.KeyID <= 0:
		return fmt.Errorf("auditability: call %d record is missing key_id", n)
	case c.StartedAt.IsZero():
		return fmt.Errorf("auditability: call %d record is missing started_at", n)
	case c.EndedAt == nil || c.EndedAt.Before(c.StartedAt):
		return fmt.Errorf("auditability: call %d record is missing ended_at", n)
	case c.Format == "":
		return fmt.Errorf("auditability: call %d record is missing format", n)
	case c.ModelAsked == "":
		return fmt.Errorf("auditability: call %d record is missing model_asked", n)
	case c.ModelSent == "":
		return fmt.Errorf("auditability: call %d record is missing model_sent", n)
	case c.ModelAnswered == "":
		return fmt.Errorf("auditability: call %d record is missing model_answered", n)
	case c.Backend == "":
		return fmt.Errorf("auditability: call %d record is missing backend", n)
	case c.Program == "":
		return fmt.Errorf("auditability: call %d record is missing program", n)
	case c.Status != 200:
		return fmt.Errorf("auditability: call %d record has status %d", n, c.Status)
	case c.Tokens <= 0 || c.Tokens != c.Input+c.CacheRead+c.CacheWrite+c.Output:
		return fmt.Errorf("auditability: call %d record has inconsistent token total", n)
	case !contains([]string{costReported, costSet, costListed, costBackend}, c.CostSource):
		return fmt.Errorf("auditability: call %d record has cost_source %q", n, c.CostSource)
	case c.Cost < 0:
		return fmt.Errorf("auditability: call %d record has negative cost_usd", n)
	}
	return nil
}

var (
	checkAnthropicTools = json.RawMessage(`[{"name":"read_packet","description":"Read the packet.","input_schema":{"type":"object","properties":{}}},{"name":"confirm","description":"Confirm the code from the packet.","input_schema":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}]`)
	checkResponsesTools = json.RawMessage(`[{"type":"function","name":"read_packet","description":"Read the packet.","parameters":{"type":"object","properties":{}}},{"type":"function","name":"confirm","description":"Confirm the code from the packet.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}]`)
	checkChatTools      = json.RawMessage(`[{"type":"function","function":{"name":"read_packet","description":"Read the packet.","parameters":{"type":"object","properties":{}}}},{"type":"function","function":{"name":"confirm","description":"Confirm the code from the packet.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}]`)
)

// checkPrefix returns the first three conversation items as pre-marshaled JSON so call 2 shares the exact prefix bytes.
func checkPrefix(format string, p checkPrompt) []json.RawMessage {
	switch format {
	case formatAnthropic:
		type cacheControl struct {
			Type string `json:"type"`
		}
		type block struct {
			Type         string          `json:"type"`
			ID           string          `json:"id,omitempty"`
			ToolUseID    string          `json:"tool_use_id,omitempty"`
			Name         string          `json:"name,omitempty"`
			Input        json.RawMessage `json:"input,omitempty"`
			Content      string          `json:"content,omitempty"`
			CacheControl *cacheControl   `json:"cache_control,omitempty"`
		}
		type msg struct {
			Role    string `json:"role"`
			Content any    `json:"content"`
		}
		return []json.RawMessage{
			mustMarshal(msg{Role: "user", Content: p.user}),
			mustMarshal(msg{Role: "assistant", Content: []block{{Type: "tool_use", ID: "toolu_check_1", Name: "read_packet", Input: json.RawMessage(`{}`)}}}),
			// Place cache_control only on the tool_result block so a backend that drops it there fails this check.
			mustMarshal(msg{Role: "user", Content: []block{{Type: "tool_result", ToolUseID: "toolu_check_1", Content: p.packet, CacheControl: &cacheControl{Type: "ephemeral"}}}}),
		}
	case formatResponses:
		type userMsg struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}
		type fnCall struct {
			Type      string `json:"type"`
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		type fnOutput struct {
			Type   string `json:"type"`
			CallID string `json:"call_id"`
			Output string `json:"output"`
		}
		return []json.RawMessage{
			mustMarshal(userMsg{Role: "user", Content: p.user}),
			mustMarshal(fnCall{Type: "function_call", CallID: "call_check_1", Name: "read_packet", Arguments: "{}"}),
			mustMarshal(fnOutput{Type: "function_call_output", CallID: "call_check_1", Output: p.packet}),
		}
	case formatChat:
		type fnBody struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		type toolCall struct {
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function fnBody `json:"function"`
		}
		type userMsg struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}
		type assistantMsg struct {
			Role      string     `json:"role"`
			ToolCalls []toolCall `json:"tool_calls"`
		}
		type toolMsg struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
			Content    string `json:"content"`
		}
		return []json.RawMessage{
			mustMarshal(userMsg{Role: "user", Content: p.user}),
			mustMarshal(assistantMsg{Role: "assistant", ToolCalls: []toolCall{{ID: "call_check_1", Type: "function", Function: fnBody{Name: "read_packet", Arguments: "{}"}}}}),
			mustMarshal(toolMsg{Role: "tool", ToolCallID: "call_check_1", Content: p.packet}),
		}
	default:
		panic("unsupported format " + format)
	}
}

func checkFollowUp(format, callID string, args json.RawMessage, receipt string) []json.RawMessage {
	switch format {
	case formatAnthropic:
		type block struct {
			Type      string          `json:"type"`
			ID        string          `json:"id,omitempty"`
			ToolUseID string          `json:"tool_use_id,omitempty"`
			Name      string          `json:"name,omitempty"`
			Input     json.RawMessage `json:"input,omitempty"`
			Content   string          `json:"content,omitempty"`
		}
		type msg struct {
			Role    string  `json:"role"`
			Content []block `json:"content"`
		}
		return []json.RawMessage{
			mustMarshal(msg{Role: "assistant", Content: []block{{Type: "tool_use", ID: callID, Name: "confirm", Input: args}}}),
			mustMarshal(msg{Role: "user", Content: []block{{Type: "tool_result", ToolUseID: callID, Content: receipt}}}),
		}
	case formatResponses:
		type fnCall struct {
			Type      string `json:"type"`
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		type fnOutput struct {
			Type   string `json:"type"`
			CallID string `json:"call_id"`
			Output string `json:"output"`
		}
		return []json.RawMessage{
			mustMarshal(fnCall{Type: "function_call", CallID: callID, Name: "confirm", Arguments: string(args)}),
			mustMarshal(fnOutput{Type: "function_call_output", CallID: callID, Output: receipt}),
		}
	case formatChat:
		type fnBody struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		}
		type toolCall struct {
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function fnBody `json:"function"`
		}
		type assistantMsg struct {
			Role      string     `json:"role"`
			ToolCalls []toolCall `json:"tool_calls"`
		}
		type toolMsg struct {
			Role       string `json:"role"`
			ToolCallID string `json:"tool_call_id"`
			Content    string `json:"content"`
		}
		return []json.RawMessage{
			mustMarshal(assistantMsg{Role: "assistant", ToolCalls: []toolCall{{ID: callID, Type: "function", Function: fnBody{Name: "confirm", Arguments: string(args)}}}}),
			mustMarshal(toolMsg{Role: "tool", ToolCallID: callID, Content: receipt}),
		}
	default:
		panic("unsupported format " + format)
	}
}

func marshalCheckBody(format, model string, items []json.RawMessage) []byte {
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
			Tools           json.RawMessage   `json:"tools"`
			Input           []json.RawMessage `json:"input"`
		}{Model: model, MaxOutputTokens: checkMaxOutput, Stream: true, Tools: checkResponsesTools, Input: items})
	case formatChat:
		return mustMarshal(struct {
			Model               string            `json:"model"`
			MaxCompletionTokens int               `json:"max_completion_tokens"`
			Stream              bool              `json:"stream"`
			Tools               json.RawMessage   `json:"tools"`
			Messages            []json.RawMessage `json:"messages"`
		}{Model: model, MaxCompletionTokens: checkMaxOutput, Stream: true, Tools: checkChatTools, Messages: items})
	default:
		panic("unsupported format " + format)
	}
}

func (s *server) sendCheck(ctx context.Context, format string, body []byte, to route, n int) (checkResult, error) {
	q, err := readRequest(format, body)
	if err != nil {
		return checkResult{}, fmt.Errorf("proper inference: call %d request could not be read: %w", n, err)
	}
	send := q.body
	if to.model != q.model {
		send = q.modelAt.replace(send, to.model)
	}
	c := call{
		KeyID:      1,
		StartedAt:  s.now(),
		Format:     format,
		ModelAsked: q.model,
		ModelSent:  to.model,
		Backend:    to.backend.Name,
		Program:    checkProgram,
	}
	cctx, cancel := context.WithTimeout(ctx, checkTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, "POST", to.backend.BaseURL+formatPaths[format], bytes.NewReader(send))
	if err != nil {
		return checkResult{}, fmt.Errorf("proper inference: call %d could not build request", n)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("User-Agent", checkProgram)
	if err := s.authorize(req.Header, to.backend); err != nil {
		return checkResult{}, fmt.Errorf("proper inference: call %d %v", n, err)
	}
	resp, err := s.client.Do(req)
	if err != nil {
		if cctx.Err() != nil {
			return checkResult{}, fmt.Errorf("proper inference: call %d timed out", n)
		}
		return checkResult{}, fmt.Errorf("proper inference: call %d failed to reach the backend", n)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return checkResult{}, fmt.Errorf("proper inference: call %d answered HTTP %d", n, resp.StatusCode)
	}
	ct := resp.Header.Get("Content-Type")
	if !strings.HasPrefix(ct, "text/event-stream") {
		return checkResult{}, fmt.Errorf("proper inference: call %d answered Content-Type %q, want text/event-stream", n, ct)
	}

	read := &reader{format: format, stream: true}
	sc := &streamCheck{format: format}
	limited := io.LimitReader(resp.Body, checkMaxBytes)
	buf := make([]byte, 32<<10)
	broke := false
	for {
		nr, rerr := limited.Read(buf)
		if nr > 0 {
			read.Write(buf[:nr])
			sc.Write(buf[:nr])
		}
		if rerr != nil {
			broke = rerr != io.EOF
			break
		}
	}
	sc.flush()
	o := outcome{status: resp.StatusCode, reported: read.done()}
	o.finished = o.finished && !broke
	if sc.failed != "" {
		return checkResult{}, fmt.Errorf("proper inference: call %d %s", n, sc.failed)
	}
	if broke || !sc.done {
		return checkResult{}, fmt.Errorf("proper inference: call %d stream ended before its completion event", n)
	}
	c = s.settled(c, to, o)
	return checkResult{call: c, outcome: o, stream: *sc}, nil
}

type streamedToolCall struct {
	id        string
	name      string
	args      string
	hasDeltas bool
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

package main

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"
	"unicode/utf8"
)

func FuzzReplacingTheModelChangesNothingElse(f *testing.F) {
	f.Add([]byte(`{"model":"claude-sonnet-5-6","max_tokens":10,"messages":[]}`), "claude-opus-5-5")
	f.Add([]byte("{\"input\":\"hi\" ,\n \"model\" : \"gpt-6.1-terra\"}"), "openrouter/x")
	f.Add([]byte(`{"model":"a","tools":[{"type":"web_search"}]}`), "<b>&\u2028")
	f.Fuzz(func(t *testing.T, body []byte, name string) {
		if !utf8.ValidString(name) {
			return // json.Marshal replaces invalid UTF-8, so the name would not be the one given
		}
		before := bytes.Clone(body)
		fields, err := topFields(body)
		if err != nil {
			return
		}
		m, ok := fields["model"]
		if !ok {
			return
		}
		out := bytes.Join(m.replace(body, name), nil)
		if !bytes.HasPrefix(out, body[:m.start]) || !bytes.HasSuffix(out, body[m.end:]) {
			t.Fatalf("bytes outside the model changed:\nbody %q\nout  %q", body, out)
		}
		var got string
		if err := json.Unmarshal(out[m.start:len(out)-(len(body)-m.end)], &got); err != nil || got != name {
			t.Fatalf("the model is %q (%v), want %q", got, err, name)
		}
		if !bytes.Equal(body, before) {
			t.Fatalf("replace changed the body")
		}
	})
}

// answerForms are the reader settings that can occur: a streamed answer is only read as one for a format
// that streams, and embeddings never does.
var answerForms = []struct {
	format string
	stream bool
}{
	{formatAnthropic, false}, {formatAnthropic, true},
	{formatResponses, false}, {formatResponses, true},
	{formatChat, false}, {formatChat, true},
	{formatGemini, false}, {formatGemini, true},
	{formatEmbeddings, false},
}

func FuzzAnAnswerReadsTheSameHoweverItIsSplit(f *testing.F) {
	f.Add([]byte(`{"id":"msg_1","type":"message","model":"claude-sonnet-5-6","content":[{"type":"text","text":"hi"}],"usage":{"input_tokens":10,"output_tokens":5}}`), 0, uint8(3))
	f.Add([]byte("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-sonnet-5-6\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n"+
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":5}}\n\n"+
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"), 1, uint8(0))
	f.Add([]byte(`{"model":"gpt-6.1-terra","output":[],"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":2},"output_tokens":5}}`), 2, uint8(7))
	f.Add([]byte("data: {\"type\":\"response.completed\",\"response\":{\"model\":\"gpt-6.1-terra\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5}}}\n\n"), 3, uint8(15))
	f.Add([]byte(`{"model":"gpt-6.1-terra","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5}}`), 4, uint8(2))
	f.Add([]byte("data: {\"model\":\"gpt-6.1-terra\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"+
		"data: {\"model\":\"gpt-6.1-terra\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"+
		"data: [DONE]\n\n"), 5, uint8(9))
	f.Add([]byte(`[{"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-3-pro"}]`), 6, uint8(4))
	f.Add([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":5,\"totalTokenCount\":15}}\n\n"), 7, uint8(31))
	f.Add([]byte(`{"object":"list","model":"text-embedding-3","usage":{"prompt_tokens":8,"total_tokens":8}}`), 8, uint8(1))
	f.Fuzz(func(t *testing.T, answer []byte, which int, size uint8) {
		form := answerForms[((which%len(answerForms))+len(answerForms))%len(answerForms)]
		newReader := func() *reader {
			return &reader{format: form.format, stream: form.stream, status: 200}
		}
		whole := newReader()
		whole.Write(answer)
		split := newReader()
		for chunk := int(size) + 1; len(answer) > 0; {
			n := min(chunk, len(answer))
			split.Write(answer[:n])
			answer = answer[n:]
		}
		if a, b := whole.done(), split.done(); !reflect.DeepEqual(a, b) {
			t.Fatalf("%s stream=%v: one write read\n%+v\nin chunks of %d read\n%+v", form.format, form.stream, a, int(size)+1, b)
		}
	})
}

func FuzzRulesNeverPanic(f *testing.F) {
	f.Add(someRules)
	f.Add("fallback default { try claude-sonnet-5-5 }")
	f.Add("rules interviews {\n  max-output-tokens 16_000\n  max-in-flight 8\n}")
	f.Fuzz(func(t *testing.T, text string) {
		parseRules(text, []backend{{Name: "fake"}})
		parseRules(text, []backend{{Name: "fake"}, {Name: "openrouter"}})
	})
}

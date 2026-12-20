package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// field is a top-level value of a request, and where it sits in the body.
type field struct {
	raw        json.RawMessage
	start, end int
}

// watched are the fields this program acts on. Some JSON readers ignore case, so a backend could take
// "Model" for the model while this program reads "model".
var watched = []string{"model", "models", "background", "n", "max_tokens", "max_output_tokens", "max_completion_tokens",
	"previous_response_id", "previous_message_id", "conversation", "prompt", "thread",
	"messages", "input", "tools", "tool", "definition", "context_management", "edits",
	"preset", "plugins", "route", "fallbacks",
	"type", "content", "output", "source", "url", "image_url", "video_url", "file", "file_id", "file_url", "file_data", "id",
	"speed", "inference_geo", "container", "mcp_servers", "max_uses"}

// topFields finds the top-level values of a JSON object without changing a byte of it. A name that
// appears twice is refused: this program and the backend could each read a different one, and a caller
// could ask for one model and get another.
func topFields(body []byte) (map[string]field, error) {
	dec := json.NewDecoder(bytes.NewReader(body))
	if t, err := dec.Token(); err != nil || t != json.Delim('{') {
		return nil, fmt.Errorf("the body is not a JSON object")
	}
	fields := map[string]field{}
	for dec.More() {
		t, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("the body is not valid JSON: %w", err)
		}
		name := t.(string)
		if _, twice := fields[name]; twice {
			return nil, fmt.Errorf("the body has %q twice", name)
		}
		for _, w := range watched {
			if name != w && strings.EqualFold(name, w) {
				return nil, fmt.Errorf("the body has %q; spell it %q", name, w)
			}
		}
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return nil, fmt.Errorf("the body is not valid JSON: %w", err)
		}
		end := int(dec.InputOffset())
		fields[name] = field{raw, end - len(raw), end}
	}
	if _, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("the body is not valid JSON: %w", err)
	}
	if dec.More() {
		return nil, fmt.Errorf("the body has more than one JSON value")
	}
	return fields, nil
}

// replace puts v in place of the field's value and leaves every other byte as it is.
func (f field) replace(body []byte, v any) []byte {
	b, _ := json.Marshal(v)
	return bytes.Join([][]byte{body[:f.start], b, body[f.end:]}, nil)
}

// count reads a whole number of at least zero, however JSON spells it.
func (f field) count() (int64, bool) {
	var n float64
	if json.Unmarshal(f.raw, &n) != nil || n < 0 || n > 1e12 || n != math.Trunc(n) {
		return 0, false
	}
	return int64(n), true
}

// request is what the program reads of a call before it passes the call on.
type request struct {
	body           []byte
	model          string
	bodyModel      string
	modelAt        field
	maxOutput      int64
	hasMaxOutput   bool
	candidateCount int64
	thinkingBudget int64
	images         int64 // tokens to hold for images/media the body links or embeds
	webSearches    int64 // maximum billed web searches held for the request
	fast           bool  // speed: "fast" or Gemini serviceTier "priority" (up to 2x token pricing)
	flex           bool  // Gemini serviceTier "flex"
	usGeo          bool  // inference_geo: "us" (1.1x token pricing)
	speed          string
	inferenceGeo   string
	geminiSearch   bool
	wantsImageOut  bool
	wantsAudioOut  bool
	hasFallbacks   bool   // request asked for server-side fallback models
	picks          string // what can bring in another model, if anything
	strictErr      error  // violation of the strict Anthropic allowlist (enforced when backend does not report costs)
}

// defaultMaxOutput is held back for a call that does not say how long its answer may be.
const defaultMaxOutput = 32_000

// outputFields are the fields that bound the answer in each format. A bound in another format's field is
// one the backend ignores, so it does not lower what is held back.
var outputFields = map[string][]string{
	formatAnthropic: {"max_tokens"},
	formatResponses: {"max_output_tokens"},
	formatChat:      {"max_tokens", "max_completion_tokens"},
}

func readRequest(format string, body []byte) (request, error) {
	if format == formatGemini {
		return readGeminiRequest(body)
	}
	fields, err := topFields(body)
	if err != nil {
		return request{}, err
	}
	maxOut := int64(defaultMaxOutput)
	if format == formatEmbeddings {
		maxOut = 0
	}
	r := request{body: body, modelAt: fields["model"], maxOutput: maxOut, candidateCount: 1}
	if json.Unmarshal(r.modelAt.raw, &r.model) != nil || r.model == "" {
		return request{}, fmt.Errorf("the body names no model")
	}
	// A backend would pick another model from this list by itself, outside the key's models.
	if _, ok := fields["models"]; ok {
		return request{}, fmt.Errorf("the body has a list of models; name one in \"model\"")
	}
	// The answer to a background call arrives after the call has ended, so its tokens would go uncounted.
	if string(fields["background"].raw) == "true" {
		return request{}, fmt.Errorf("background calls are not supported, because their use cannot be counted")
	}
	// These name text the backend has kept. Its length is not known here, so no limit could hold it.
	for _, name := range []string{"previous_response_id", "previous_message_id", "conversation", "prompt", "thread"} {
		if f, ok := fields[name]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
			return request{}, fmt.Errorf("%s is not supported, because what it adds cannot be counted; send the whole conversation", name)
		}
	}
	for _, name := range []string{"messages", "input"} {
		n, err := linked(fields[name].raw)
		if err != nil {
			return request{}, err
		}
		r.images += n
	}
	r.picks = picksModel(fields)
	if f, ok := fields["fallbacks"]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
		r.hasFallbacks = true
	}
	if format == formatAnthropic {
		if f, ok := fields["speed"]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
			switch s := text(f.raw); s {
			case "standard":
				r.speed = s
			case "fast":
				r.speed = s
				r.fast = true
			default:
				return request{}, fmt.Errorf("speed %q is not supported; use standard or fast", s)
			}
		}
		if f, ok := fields["inference_geo"]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
			switch g := text(f.raw); g {
			case "global":
				r.inferenceGeo = g
			case "us":
				r.inferenceGeo = g
				r.usGeo = true
			default:
				return request{}, fmt.Errorf("inference_geo %q is not supported; use global or us", g)
			}
		}
		r.webSearches, r.strictErr = anthropicValidate(fields)
	}
	var bound int64
	for _, name := range outputFields[format] {
		if f, ok := fields[name]; ok && string(f.raw) != "null" {
			n, ok := f.count()
			if !ok {
				return request{}, fmt.Errorf("%s is not a whole number", name)
			}
			bound = max(bound, n)
		}
	}
	if bound > 0 {
		r.maxOutput = bound
		r.hasMaxOutput = true
	}
	if f, ok := fields["n"]; ok && string(f.raw) != "null" {
		n, ok := f.count()
		if !ok || n < 1 || n > 128 {
			return request{}, fmt.Errorf("n is not a whole number from 1 to 128")
		}
		r.candidateCount = n
		r.maxOutput *= n
	}
	return r, nil
}

// expected is what is held for the call while it runs. Ordinary text has three bytes or more to a token.
// Dense text can use up to three times more. The calls running at that moment can then take a key past
// its limit, and they are counted in full for what the backend reports.
func (r request) expected() usage {
	out := r.maxOutput
	if !r.geminiSearch {
		// On Anthropic, max_tokens bounds each sampling iteration; web_search can run up to 1+max_uses iterations.
		out *= 1 + r.webSearches
	}
	return usage{Input: int64(len(r.body))/3 + 1 + r.images, Output: out, WebSearches: r.webSearches, Fast: r.fast, Flex: r.flex, USGeo: r.usGeo, Speed: r.speed, InferenceGeo: r.inferenceGeo, GeminiSearch: r.geminiSearch}
}

// most is counted when the backend does not say what the call used. No text has more tokens than bytes.
func (r request) most() usage {
	out := r.maxOutput
	if !r.geminiSearch {
		out *= 1 + r.webSearches
	}
	return usage{Input: int64(len(r.body)) + r.images, Output: out, WebSearches: r.webSearches, Fast: r.fast, Flex: r.flex, USGeo: r.usGeo, Speed: r.speed, InferenceGeo: r.inferenceGeo, GeminiSearch: r.geminiSearch}
}

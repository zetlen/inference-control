package main

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"slices"
	"strings"
)

// field is a top-level value of a request, and where it sits in the body.
type field struct {
	raw        json.RawMessage
	start, end int
}

// maxDepth is the most arrays and objects that a body may have inside each other. The schema or the
// arguments of a tool come to about 30.
const maxDepth = 64

// maxParts is the most commas, arrays and objects that a body may have, which bounds its values. Reading a value
// takes about a microsecond, and far more memory than the two bytes that it can have in the body. The longest
// calls are embeddings of 300,000 tokens, each a number.
const maxParts = 500_000

// maxReading is the most bytes that a body may take to read, where each level reads what it holds again. An
// image in the result of a tool is 8 levels deep, so a body of nothing but images fits.
const maxReading = 10 * maxBody

// readable refuses a body that would take too long to read. It runs before anything parses the body, and
// allocates nothing.
func readable(body []byte) error {
	depth, parts, reading, quoted := 0, 0, 0, false
	for i := 0; i < len(body); i++ {
		reading += depth
		switch c := body[i]; {
		case quoted && c == '\\':
			i++
			reading += depth
		case c == '"':
			quoted = !quoted
		case quoted:
		case c == '[' || c == '{':
			depth++
			parts++
		case c == ',':
			parts++
		case c == ']' || c == '}':
			depth--
		}
		switch {
		case depth > maxDepth:
			return bad("The body has arrays and objects more than %d deep.", maxDepth)
		case parts > maxParts:
			return bad("The body has more than %d commas, arrays and objects.", maxParts)
		case reading > maxReading:
			return bad("The body has too much text inside too many arrays and objects.")
		}
	}
	return nil
}

// jsonIn reads the JSON in data where it is, by the rules of json.Unmarshal. A json.Decoder would copy the data, which
// can have 64 MiB, and again for each level that is read.
func jsonIn(data []byte) *jsontext.Decoder {
	return jsontext.NewDecoder(bytes.NewBuffer(data), json.DefaultOptionsV1())
}

// notJSON leaves out the decoder's own error, which can quote the request.
func notJSON(dec *jsontext.Decoder) error {
	return fmt.Errorf("the body is not valid JSON after byte %d", dec.InputOffset())
}

// next reads a value with dec, which reads data, and returns the part of data that holds it. The capacity ends with
// the value, so an append cannot write into the body.
func next(dec *jsontext.Decoder, data []byte) (field, error) {
	v, err := dec.ReadValue()
	if err != nil {
		return field{}, notJSON(dec)
	}
	end := int(dec.InputOffset())
	start := end - len(v)
	return field{data[start:end:end], start, end}, nil
}

// items is the values of a JSON array, each a part of raw and not a copy.
func items(raw json.RawMessage) ([]json.RawMessage, error) {
	dec := jsonIn(raw)
	if t, err := dec.ReadToken(); err != nil || t.Kind() != '[' {
		return nil, fmt.Errorf("not a JSON array")
	}
	var out []json.RawMessage
	for dec.PeekKind() != ']' {
		f, err := next(dec, raw)
		if err != nil {
			return nil, err
		}
		out = append(out, f.raw)
	}
	return out, nil
}

// watched are the fields this program acts on. Some JSON readers ignore case, so a backend could take
// "Model" for the model while this program reads "model".
var watched = []string{"model", "models", "background", "n", "max_tokens", "max_output_tokens", "max_completion_tokens",
	"previous_response_id", "previous_message_id", "conversation", "prompt", "thread",
	"messages", "input", "tools", "tool", "definition", "parameters", "input_schema", "context_management", "edits",
	"preset", "plugins", "route", "fallbacks",
	"type", "content", "output", "source", "url", "image_url", "video_url", "file", "file_id", "file_url", "file_data", "id",
	"speed", "inference_geo", "container", "mcp_servers", "max_uses", "stream", "service_tier", "max_tool_calls", "web_search_options", "n_predict", "provider", "options"}

// object finds the values of a JSON object without changing a byte of it. A name that appears twice is
// refused: this program and the backend could each read a different one, and a caller could ask for one
// model and get another. known gives the name that the program uses for one in the object, or refuses it.
func object(raw json.RawMessage, known func(string) (string, error)) (map[string]field, error) {
	dec := jsonIn(raw)
	if t, err := dec.ReadToken(); err != nil || t.Kind() != '{' {
		return nil, fmt.Errorf("the body is not a JSON object")
	}
	fields := map[string]field{}
	for dec.PeekKind() != '}' {
		t, err := dec.ReadToken()
		if err != nil {
			return nil, notJSON(dec)
		}
		asked := t.String()
		name, err := known(asked)
		if err != nil {
			return nil, err
		}
		if _, twice := fields[name]; twice {
			return nil, fmt.Errorf("the body has %q twice", asked)
		}
		f, err := next(dec, raw)
		if err != nil {
			return nil, err
		}
		fields[name] = f
	}
	dec.ReadToken() // the end of the object, which PeekKind found
	if _, err := dec.ReadToken(); err != io.EOF {
		return nil, fmt.Errorf("the body has more than one JSON value")
	}
	return fields, nil
}

// topFields reads an object in the formats of Anthropic and OpenAI.
func topFields(raw json.RawMessage) (map[string]field, error) {
	return object(raw, func(name string) (string, error) {
		for _, w := range watched {
			if name != w && strings.EqualFold(name, w) {
				return "", fmt.Errorf("the body has %q; spell it %q", name, w)
			}
		}
		return name, nil
	})
}

// replace puts v in place of the field's value and leaves every other byte as it is. It returns the new body in
// parts that share the memory of the old one, because a body can have 64 MiB.
func (f field) replace(body []byte, v any) [][]byte {
	b, _ := json.Marshal(v)
	return [][]byte{body[:f.start], b, body[f.end:]}
}

// post makes a request whose body is the parts one after the other, and does not copy them.
func post(ctx context.Context, url string, parts [][]byte) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", url, nil)
	if err != nil {
		return nil, err
	}
	// Without a length the body would be sent in chunks, and without GetBody net/http could not send it again after
	// a connection that the backend had closed.
	for _, p := range parts {
		req.ContentLength += int64(len(p))
	}
	req.GetBody = func() (io.ReadCloser, error) {
		unread := net.Buffers(slices.Clone(parts))
		return io.NopCloser(&unread), nil
	}
	req.Body, err = req.GetBody()
	return req, err
}

// count reads a whole number of at least zero, however JSON spells it. One above 10^12 counts as that, which
// no limit has room for. If it counted as unreadable, a caller could take it for the lower default.
func (f field) count() (int64, bool) {
	var n float64
	if json.Unmarshal(f.raw, &n) != nil {
		// A number fails only when it is too large for a float64.
		if c := first(f.raw); c < '0' || c > '9' {
			return 0, false
		}
		n = math.Inf(1)
	}
	n = min(n, 1e12)
	if n < 0 || n != math.Trunc(n) {
		return 0, false
	}
	return int64(n), true
}

// request is what the program reads of a call before it passes the call on.
type request struct {
	body           []byte
	fields         map[string]field // the values at the top of the body
	uses           uses
	model          string
	bodyModel      string
	stream         bool // "stream": true; a Gemini call says it in its path instead
	modelAt        field
	maxOutput      int64
	hasMaxOutput   bool
	elsewhereMax   int64
	candidateCount int64
	thinkingBudget int64
	media          media // images and audio the body links or embeds
	webSearches    int64 // maximum billed web searches held for the request
	searchTurns    int64 // searches that each allow another answer
	fast           bool  // speed: "fast", or a service tier of "priority" or "fast" (up to 2x token pricing)
	flex           bool  // Gemini serviceTier "flex"
	usGeo          bool  // inference_geo: "us" (1.1x token pricing)
	speed          string
	inferenceGeo   string
	geminiSearch   bool
	wantsImageOut  bool
	hasFallbacks   bool              // request asked for server-side fallback models
	fallbacks      []requestFallback // each fallback, which is billed on top of the answer it replaces
	compacts       bool              // Claude can sum up the conversation first, which is an answer of its own
	fallbackFast   bool              // a fallback runs at the fast speed and price
	picks          string            // what can bring in another model, if anything
	strictErr      error             // violation of the strict Anthropic allowlist (enforced when backend does not report costs)
}

// requestFallback is one model in a request's fallbacks list.
type requestFallback struct {
	model     string
	maxOutput int64
	elsewhere int64
	hasBound  bool
}

// defaultMaxOutput is held back for a call that does not say how long its answer may be when the
// backend's list of models gives no output limit for the model.
const defaultMaxOutput = 128_000

// outputFields are the fields that bound the answer in each format. A bound in another format's field is
// one the backend ignores, so it does not lower what is held back.
var outputFields = map[string][]string{
	formatAnthropic: {"max_tokens"},
	formatResponses: {"max_output_tokens"},
	formatChat:      {"max_tokens", "max_completion_tokens"},
}

// knownFields are the fields at the top of a body that a call may have, by format: those that the makers, OpenRouter
// and Codex document and that add nothing to the cost, and those whose cost is held. Any other is refused, because
// it could make the call cost more than is held for it. OpenRouter's stop_server_tools_when, for one, overrides
// max_tool_calls. Messages also has anthropicTopFields, and Gemini has geminiTopFields.
var knownFields = map[string]map[string]bool{
	formatAnthropic: {"container": true, "mcp_servers": true},
	formatChat: {
		"audio": true, "cache_control": true, "frequency_penalty": true, "function_call": true, "functions": true,
		"image_config": true, "include_reasoning": true, "logit_bias": true, "logprobs": true,
		"max_completion_tokens": true, "max_tokens": true, "messages": true, "min_p": true, "modalities": true,
		"parallel_tool_calls": true, "prediction": true, "presence_penalty": true, "prompt_cache_key": true,
		"prompt_cache_options": true, "prompt_cache_retention": true, "reasoning": true, "reasoning_effort": true,
		"repetition_penalty": true, "response_format": true, "safety_identifier": true, "seed": true, "stop": true,
		"store": true, "stream_options": true, "temperature": true, "tool_choice": true, "tools": true,
		"top_a": true, "top_k": true, "top_logprobs": true, "top_p": true, "usage": true, "verbosity": true,
	},
	formatResponses: {
		"access_programs": true, "background": true, "cache_control": true, "client_metadata": true,
		"frequency_penalty": true, "image_config": true, "include": true, "input": true, "instructions": true,
		"max_output_tokens": true, "modalities": true, "parallel_tool_calls": true, "presence_penalty": true,
		"prompt_cache_key": true, "prompt_cache_options": true, "prompt_cache_retention": true, "reasoning": true,
		"request_country": true, "safety_identifier": true, "stop": true, "store": true, "stream_options": true,
		"temperature": true, "text": true, "tool_choice": true, "tools": true, "top_k": true, "top_logprobs": true,
		"top_p": true, "truncation": true,
	},
	formatEmbeddings: {
		"dimensions": true, "encoding_format": true, "input": true, "input_type": true,
	},
}

// fieldsEverywhere are known in every format but Gemini's, because OpenRouter takes them in each or because
// readRequest reads them in each.
var fieldsEverywhere = map[string]bool{
	"fallbacks": true, "max_tool_calls": true, "metadata": true, "model": true, "n": true, "n_predict": true,
	"plugins": true, "preset": true, "provider": true, "route": true, "service_tier": true, "session_id": true,
	"stream": true, "trace": true, "user": true, "web_search_options": true,
}

func isKnownField(format, name string) bool {
	return fieldsEverywhere[name] || knownFields[format][name] || (format == formatAnthropic && anthropicTopFields[name])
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
	r := request{body: body, fields: fields, modelAt: fields["model"], maxOutput: maxOut, candidateCount: 1, stream: string(fields["stream"].raw) == "true"}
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
	for name, f := range fields {
		if !isNullRaw(f.raw) && !isKnownField(format, name) {
			return request{}, fmt.Errorf("field %q is not supported, because the gateway does not know what it costs", name)
		}
	}
	if r.uses, err = usesOf(format, fields); err != nil {
		return request{}, err
	}
	r.media = r.uses.media
	r.picks = picksModel(fields, r.uses.tools)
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
		r.webSearches, r.strictErr = anthropicValidate(fields, r.uses)
		// On Anthropic, max_tokens bounds each sampling iteration; web_search can run up to 1+max_uses iterations.
		r.searchTurns = r.webSearches
		r.compacts = compacts(fields["context_management"].raw)
	} else {
		r.webSearches = openAISearches(format, fields, r.uses.tools)
	}
	// OpenRouter takes a service tier in every format, and OpenAI in its own.
	dearer, err := dearerTier("service_tier", fields["service_tier"].raw)
	if err != nil {
		return request{}, err
	}
	if dearer {
		r.fast, r.speed = true, text(fields["service_tier"].raw)
	}
	r.webSearches += searchesFirst(fields)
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
	longest, dearer, err := boundsElsewhere(fields)
	if err != nil {
		return request{}, err
	}
	if dearer && !r.fast {
		r.fast, r.speed = true, "fast"
	}
	r.elsewhereMax = longest
	r.maxOutput = max(r.maxOutput, longest)
	if f, ok := fields["n"]; ok && string(f.raw) != "null" {
		n, ok := f.count()
		if !ok || n < 1 || n > 128 {
			return request{}, fmt.Errorf("n is not a whole number from 1 to 128")
		}
		r.candidateCount = n
		r.maxOutput = satMul(r.maxOutput, n)
	}
	if r.hasFallbacks {
		if err := r.readFallbacks(fields["fallbacks"].raw); err != nil {
			return request{}, err
		}
	}
	return r, nil
}

// dearerTier reports whether a service tier costs more than the standard price, at most twice as much. It
// refuses a tier whose price nobody lists, such as ultrafast, because no limit could hold it.
func dearerTier(name string, raw json.RawMessage) (bool, error) {
	if isNullRaw(raw) {
		return false, nil
	}
	switch text(raw) {
	case "auto", "default", "standard", "standard_only", "flex":
		return false, nil
	case "priority", "fast":
		return true, nil
	}
	return false, fmt.Errorf("%s %.40s is not supported, because its price is not known; use default, flex, priority or fast", name, raw)
}

// boundsElsewhere is the highest limit on the answer outside the format's own fields, and whether a service
// tier or speed in provider.options makes the call dearer. A backend that knows such a limit can let it win,
// and one that does not ignores it, so it raises what is held and never lowers it. llama.cpp has n_predict,
// and OpenRouter passes provider.options on to the service it picks.
func boundsElsewhere(fields map[string]field) (longest int64, dearer bool, err error) {
	take := func(name string, f field) error {
		n, ok := f.count()
		if !ok && !isNullRaw(f.raw) {
			return fmt.Errorf("%s is not a whole number", name)
		}
		longest = max(longest, n)
		return nil
	}
	if err := take("n_predict", fields["n_predict"]); err != nil {
		return 0, false, err
	}
	if first(fields["provider"].raw) != '{' {
		return longest, false, nil
	}
	provider, err := topFields(fields["provider"].raw)
	if err != nil {
		return 0, false, fmt.Errorf("provider cannot be read: %w", err)
	}
	var search func(raw json.RawMessage) error
	search = func(raw json.RawMessage) error {
		if first(raw) != '{' {
			return nil
		}
		options, err := topFields(raw)
		if err != nil {
			return fmt.Errorf("provider.options cannot be read: %w", err)
		}
		for name, f := range options {
			switch strings.ToLower(strings.ReplaceAll(name, "_", "")) {
			case "maxtokens", "maxoutputtokens", "maxcompletiontokens", "maxnewtokens", "npredict", "numpredict":
				err = take("provider.options "+name, f)
			case "servicetier", "speed":
				var more bool
				more, err = dearerTier("provider.options "+name, f.raw)
				dearer = dearer || more
			default:
				err = search(f.raw)
			}
			if err != nil {
				return err
			}
		}
		return nil
	}
	err = search(provider["options"].raw)
	return longest, dearer, err
}

// readFallbacks reads the models that the backend tries when one declines the request. An entry can set a
// longer answer or a dearer speed than the request does.
func (r *request) readFallbacks(raw json.RawMessage) error {
	if text(raw) == "default" {
		r.fallbacks = []requestFallback{{maxOutput: r.maxOutput, elsewhere: r.elsewhereMax, hasBound: r.hasMaxOutput}}
		return nil
	}
	entries, err := items(raw)
	if err != nil {
		return fmt.Errorf("fallbacks is not \"default\" or a list")
	}
	// Anthropic and OpenRouter allow no more. The hold grows with the square of the number, so a long list
	// could make it overflow.
	if len(entries) > 3 {
		return fmt.Errorf("fallbacks has %d models, and it can have 3", len(entries))
	}
	for _, e := range entries {
		entry, err := topFields(e)
		if err != nil {
			return fmt.Errorf("a fallback cannot be read: %w", err)
		}
		fb := requestFallback{model: text(entry["model"].raw), maxOutput: r.maxOutput, hasBound: r.hasMaxOutput}
		if f := entry["max_tokens"]; !isNullRaw(f.raw) {
			n, ok := f.count()
			if !ok {
				return fmt.Errorf("max_tokens of a fallback is not a whole number")
			}
			if n > 0 {
				fb.maxOutput = n
				fb.hasBound = true
			}
		}
		longest, dearer, err := boundsElsewhere(entry)
		if err != nil {
			return fmt.Errorf("a fallback cannot be read: %w", err)
		}
		fb.elsewhere = longest
		fb.maxOutput = max(fb.maxOutput, longest)
		r.fallbacks = append(r.fallbacks, fb)
		r.fallbackFast = r.fallbackFast || dearer
		for _, name := range []string{"service_tier", "speed"} {
			dearer, err := dearerTier(name+" of a fallback", entry[name].raw)
			if err != nil {
				return err
			}
			r.fallbackFast = r.fallbackFast || dearer
		}
	}
	return nil
}

// searchOutput is held for what Claude writes around each web search. The call allows a whole answer there, but
// Claude writes a query and a few lines, and nine whole answers of Claude Code are more than most keys have.
const searchOutput = 4_000

// most is held for the call to a model while it runs, and counted when the backend does not say what the
// call used. No text has more tokens than bytes. A flex call is held at the full price, because the answer
// may not say that the lower one applied.
func (r request) most(model string) usage { return r.upTo(model, searchOutput) }

// upTo is the most that a call to a model uses when what Claude writes around each search has at most
// perSearch tokens.
func (r request) upTo(model string, perSearch int64) usage {
	prompt := int64(len(r.body)) + r.media.bytes + r.media.images*imageTokens(model)
	// What bounds the answer comes from the caller, and the products can pass an int64.
	turns := int64(1)
	if r.compacts {
		// The answer reads the summary and what came after it, which can be nearly everything.
		turns = 2
		prompt = satAdd(satMul(prompt, 2), r.maxOutput)
	}
	written := func(longest int64) int64 {
		return satAdd(satMul(longest, turns), satMul(min(longest, perSearch), r.searchTurns))
	}
	in, out := prompt, written(r.maxOutput)
	for _, fb := range r.fallbacks {
		// A fallback also reads what the models before it wrote.
		in = satAdd(in, satAdd(prompt, out))
		out = satAdd(out, written(fb.maxOutput))
	}
	return usage{Input: in, Output: out, WebSearches: satMul(r.webSearches, int64(1+len(r.fallbacks))), Fast: r.fast || r.fallbackFast, USGeo: r.usGeo, Speed: r.speed, InferenceGeo: r.inferenceGeo, GeminiSearch: r.geminiSearch}
}

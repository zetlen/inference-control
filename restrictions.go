package main

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"unicode/utf8"
)

// The features a key can be refused.
const (
	featureWebSearch = "web_search"
	featureImages    = "images"
	featureAudio     = "audio"
	featurePDFs      = "pdfs"
)

var features = []string{featureWebSearch, featureImages, featureAudio, featurePDFs}

// restrictions are what a key's calls may not ask for, and how many may run at once. A call that breaks one
// is refused and never changed. The zero value restricts nothing.
type restrictions struct {
	Block           []string `json:"block,omitempty"`
	MaxRequestBytes *int64   `json:"max_request_bytes,omitempty"`
	MaxOutputTokens *int64   `json:"max_output_tokens,omitempty"`
	MaxInFlight     *int64   `json:"max_in_flight,omitempty"` // the calls that run at the same time; store.hold checks it
}

func (r restrictions) valid() error {
	for _, f := range r.Block {
		if !contains(features, f) {
			return bad("%q is not a feature that can be blocked. Use %s.", f, strings.Join(features, ", "))
		}
	}
	if r.MaxRequestBytes != nil && *r.MaxRequestBytes < 1 {
		return bad("max_request_bytes must be at least 1.")
	}
	if r.MaxOutputTokens != nil && *r.MaxOutputTokens < 1 {
		return bad("max_output_tokens must be at least 1.")
	}
	if r.MaxInFlight != nil && *r.MaxInFlight < 1 {
		return bad("max_in_flight must be at least 1.")
	}
	return nil
}

func forbidden(format string, a ...any) error {
	return refusal{403, "permission_error", fmt.Sprintf(format, a...)}
}

// allowBody checks everything but the length of the answer.
func (r restrictions) allowBody(format string, body []byte) error {
	if r.MaxRequestBytes != nil && int64(len(body)) > *r.MaxRequestBytes {
		return forbidden("This request has %d bytes, and this key's max_request_bytes is %d.", len(body), *r.MaxRequestBytes)
	}
	if len(r.Block) == 0 {
		return nil
	}
	u, err := usesOf(format, body)
	if err != nil {
		return err
	}
	return r.allowUses(u)
}

func (r restrictions) allowUses(u uses) error {
	for _, f := range r.Block {
		if what, ok := u.found[f]; ok {
			return forbidden("This key may not use %s, and this call has %s.", f, what)
		}
	}
	if u.unknown != "" && len(r.Block) > 0 {
		return forbidden("This key may not use %s, and the gateway cannot tell whether %s would.", strings.Join(r.Block, ", "), u.unknown)
	}
	return nil
}

// allowOutput checks the longest answer that a call allows, with everything that adds another answer to it.
func (r restrictions) allowOutput(format string, q request) error {
	if r.MaxOutputTokens == nil || format == formatEmbeddings {
		return nil
	}
	u, err := usesOf(format, q.body)
	if err != nil {
		return err
	}
	if what := cmp.Or(u.unknown, u.runs); what != "" {
		return forbidden("This key's max_output_tokens is %d, and the gateway cannot tell how much %s would write.", *r.MaxOutputTokens, what)
	}
	if !q.hasMaxOutput {
		name := "maxOutputTokens"
		if format != formatGemini {
			name = strings.Join(outputFields[format], " or ")
		}
		return forbidden("This key's max_output_tokens is %d, so a call must set %s.", *r.MaxOutputTokens, name)
	}
	most := q.most("").Output
	if q.wantsImageOut {
		most = max(most, geminiImageTokens*q.candidateCount)
	}
	if most > *r.MaxOutputTokens {
		return forbidden("This call allows %d output tokens in all of its answers, searches and fallbacks, and this key's max_output_tokens is %d.", most, *r.MaxOutputTokens)
	}
	return nil
}

func (k key) allowsRequest(format string, q request) error {
	if err := k.Restrictions.allowBody(format, q.body); err != nil {
		return err
	}
	return k.Restrictions.allowOutput(format, q)
}

// allowModel refuses a model that uses a blocked feature without being asked to.
func (r restrictions) allowModel(m listed) error {
	id := m.ID
	u := uses{found: map[string]string{}}
	name := commonName(id)
	// No list of models says which ones always search. These are the names of Perplexity's and OpenAI's.
	for _, s := range []string{"sonar", "search", "deep-research"} {
		if strings.Contains(name, s) {
			u.note(featureWebSearch, id+", which may search by itself")
		}
	}
	if m.router || strings.HasPrefix(id, "openrouter/") {
		u.unknown = id + ", which picks another model,"
	}
	if len(m.outputs) > 0 {
		for _, o := range m.outputs {
			u.mention(o, id+", which answers with "+o)
		}
	} else {
		for part, kind := range map[string]string{"image": "image", "banana": "image", "audio": "audio", "tts": "audio", "lyria": "audio", "omni": "video"} {
			if strings.Contains(name, part) {
				u.mention(kind, id+", which may answer with "+kind)
			}
		}
	}
	return r.allowUses(u)
}

// uses is what a request asks for. It reads the places where the formats put content, tools and settings,
// and leaves out what a tool takes and returns, which may have any names.
type uses struct {
	format  string
	found   map[string]string // feature -> the part of the request that uses it
	unknown string            // a part that could use any feature
	runs    string            // a tool that the backend runs, after which the model can write another answer
}

func usesOf(format string, body []byte) (uses, error) {
	u := uses{format: format, found: map[string]string{}}
	if err := u.request(body); err != nil {
		return u, refusal{400, "invalid_request_error", err.Error()}
	}
	return u, nil
}

func (u *uses) note(feature, what string) {
	if _, ok := u.found[feature]; !ok {
		u.found[feature] = what
	}
}

// mention notes the media that a name speaks of, such as input_image. A video has pictures and sound.
func (u *uses) mention(name, what string) {
	name = strings.ToLower(name)
	video := strings.Contains(name, "video")
	if video || strings.Contains(name, "image") || name == "computer_screenshot" {
		u.note(featureImages, what)
	}
	if video || strings.Contains(name, "audio") {
		u.note(featureAudio, what)
	}
}

// fields reads an object with its names in lower case, because some backends ignore case. The upper case
// comes first for the few letters outside ASCII that such a backend takes for ASCII ones.
func (u *uses) fields(raw json.RawMessage) (map[string]field, error) {
	read := topFields
	if u.format == formatGemini {
		read = func(b []byte) (map[string]field, error) { return geminiFields(b) }
	}
	in, err := read(raw)
	if err != nil {
		return nil, err
	}
	out := make(map[string]field, len(in))
	for name, f := range in {
		if isNullRaw(f.raw) {
			continue
		}
		name = strings.ToLower(strings.ToUpper(name))
		if _, twice := out[name]; twice {
			return nil, fmt.Errorf("the body has %q twice", name)
		}
		out[name] = f
	}
	return out, nil
}

// each calls read with every item of an array, or with the value itself when it is an object.
func each(raw json.RawMessage, read func(json.RawMessage) error) error {
	switch first(raw) {
	case '{':
		return read(raw)
	case '[':
		var items []json.RawMessage
		if err := json.Unmarshal(raw, &items); err != nil {
			return err
		}
		for _, it := range items {
			if err := each(it, read); err != nil {
				return err
			}
		}
	}
	return nil
}

func (u *uses) request(body json.RawMessage) error {
	top, err := u.fields(body)
	if err != nil {
		return err
	}
	for name, f := range top {
		switch name {
		case "messages", "input", "system", "instructions", "contents", "systeminstruction", "prediction":
			err = each(f.raw, u.content)
		case "tools":
			err = each(f.raw, u.tool)
		case "tool_choice":
			err = each(f.raw, u.toolChoice)
		case "plugins":
			err = each(f.raw, u.plugin)
		case "fallbacks":
			err = each(f.raw, u.fallback)
		case "modalities":
			u.words(f.raw, name)
		case "audio", "image_config":
			u.mention(name, name)
		case "preset", "mcp_servers":
			u.unknown = name
		case "provider":
			var provider map[string]field
			if first(f.raw) == '{' {
				provider, err = u.fields(f.raw)
			}
			// OpenRouter passes these on to the service it picks, which can have any setting.
			if o, ok := provider["options"]; ok && !isEmpty(o.raw) {
				u.unknown = "provider.options"
			}
		case "generationconfig":
			err = each(f.raw, u.geminiOutput)
		case "generatecontentrequest", "generate_content_request": // what countTokens can take in place of contents
			err = u.request(f.raw)
		default:
			// OpenRouter has web_search_options and x_search_filter, and makers have their own, such as
			// search_parameters and enable_search.
			if strings.Contains(name, "search") {
				u.note(featureWebSearch, name)
			}
		}
		if err != nil {
			return fmt.Errorf("%s cannot be read: %w", name, err)
		}
	}
	return nil
}

// words notes the media in a list of names.
func (u *uses) words(raw json.RawMessage, field string) {
	var names []string
	if json.Unmarshal(raw, &names) != nil {
		u.unknown = field
	}
	for _, n := range names {
		u.mention(n, n+" in "+field)
	}
}

func (u *uses) geminiOutput(raw json.RawMessage) error {
	config, err := u.fields(raw)
	if err != nil {
		return err
	}
	for name, f := range config {
		switch name {
		case "responsemodalities":
			u.words(f.raw, name)
		case "imageconfig":
			u.note(featureImages, name)
		case "speechconfig":
			u.note(featureAudio, name)
		}
	}
	return nil
}

func (u *uses) content(raw json.RawMessage) error {
	part, err := u.fields(raw)
	if err != nil {
		return err
	}
	kind := text(part["type"].raw)
	u.mention(kind, "a piece of content of type "+kind)
	for name, f := range part {
		if isEmpty(f.raw) {
			continue
		}
		switch name {
		case "input", "args", "arguments", "env", "response", "metadata", "cache_control": // what a tool took and returned, and labels
			continue
		case "tools", "tool", "definition":
			err = each(f.raw, u.tool)
		case "image_url", "audio_url", "video_url", "file_data", "url":
			u.address(name, text(f.raw))
			err = each(f.raw, u.content)
		case "input_file": // the form that embeddings take
			var inner map[string]field
			if first(f.raw) == '{' {
				inner, err = u.fields(f.raw)
			}
			u.file("", text(inner["data"].raw))
		default:
			err = each(f.raw, u.content)
		}
		if err != nil {
			return err
		}
		if name != "type" {
			u.mention(name, "a piece of content with "+name)
		}
	}
	label := text(part["media_type"].raw) + text(part["mimetype"].raw)
	_, linked := part["fileuri"] // countTokens can take one
	// Encrypted reasoning also has data, and no label.
	if data := text(part["data"].raw); linked || (data != "" && kind != "text" && (kind == "base64" || label != "")) {
		u.file(label, data)
	}
	return nil
}

// address reads a file written as an address. One that links to a file elsewhere is noted by the name of
// its field, or refused for every key by linked.
func (u *uses) address(name, address string) {
	if len(address) >= 5 && strings.EqualFold(address[:5], "data:") {
		label, data, _ := strings.Cut(address[5:], ",")
		u.file(label, data)
	} else if name == "file_data" {
		u.file("", address)
	}
}

// file notes what a file is, by its label and by its bytes, because a caller can label a PDF as anything.
// No maker says how it recognises a PDF, so a file of a kind that is not known counts as one.
func (u *uses) file(label, data string) {
	if head, after, ok := strings.Cut(data, ";base64,"); ok { // a whole address where only the data belongs
		label, data = label+" "+head, after
	}
	// Some decoders skip what is not base64, so a stray space must not hide the bytes.
	data = strings.Map(func(c rune) rune {
		switch {
		case c == '-':
			return '+'
		case c == '_':
			return '/'
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9', c == '+', c == '/':
			return c
		}
		return -1
	}, data)
	// What comes before an error is still decoded.
	b, _ := base64.RawStdEncoding.DecodeString(data)
	known := len(b) > 0 && utf8.Valid(b)
	label = strings.ToLower(label)
	for _, kind := range []string{label, http.DetectContentType(b)} {
		kind, _, _ = strings.Cut(kind, ";")
		if kind == "application/ogg" {
			kind = "audio/ogg"
		}
		if major, _, _ := strings.Cut(kind, "/"); major == "image" || major == "audio" || major == "video" {
			u.mention(major, "a file of type "+kind)
			known = true
		}
	}
	if !known || strings.Contains(label, "pdf") || bytes.Contains(b, []byte("%PDF-")) {
		u.note(featurePDFs, "a file that is or could be a PDF")
	}
}

// isEmpty reports whether a value holds nothing.
func isEmpty(raw json.RawMessage) bool {
	if len(raw) > 100 {
		return false
	}
	s := strings.Join(strings.Fields(string(raw)), "")
	return s == `""` || s == "[]" || s == "{}"
}

// harmlessTools are the tools that use no feature by themselves. The caller runs them, or they only find
// or group other tools in the same request. A tool that is not listed could use any feature: one that
// fetches a page can read search results and PDFs, and code in a sandbox can draw.
var harmlessTools = []string{"", "function", "custom", "namespace", "tool_definition", "tool_reference", "tool_search", "apply_patch", "local_shell",
	"computer", "computer_use", "computer_use_preview", "clock",
	"openrouter:tool_search", "openrouter:apply_patch", "openrouter:datetime", "openrouter:experimental__search_models"}

var harmlessToolPrefixes = []string{"bash_", "text_editor_", "computer_", "browser_toolset_", "memory_", "tool_search_tool_", "wait_"}

// toolKind notes the feature that a type of tool uses, and reports whether the type is known.
func (u *uses) toolKind(kind string) bool {
	// The hold already counts the answers that Claude's own search allows.
	claudes := u.format == formatAnthropic && kind != openRouterSearch
	if strings.HasPrefix(kind, "openrouter:") || kind == "image_generation" || (strings.HasPrefix(kind, "web_search") && !claudes) {
		u.runs = "the model after the tool " + kind
	}
	switch {
	case kind == openRouterSearch || kind == "web_search" || strings.HasPrefix(kind, "web_search_"):
		u.note(featureWebSearch, "the tool "+kind)
	case kind == "image_generation" || kind == "openrouter:image_generation":
		u.note(featureImages, "the tool "+kind)
	default:
		return contains(harmlessTools, kind) || slices.ContainsFunc(harmlessToolPrefixes, func(p string) bool { return strings.HasPrefix(kind, p) })
	}
	return true
}

func (u *uses) tool(raw json.RawMessage) error {
	tool, err := u.fields(raw)
	if err != nil {
		return err
	}
	if u.format == formatGemini {
		for name := range tool {
			switch name {
			case "functiondeclarations":
			case "googlesearch", "googlesearchretrieval":
				u.note(featureWebSearch, "the tool "+name)
			default:
				u.unknown = "the tool " + name
			}
		}
		return nil
	}
	kind := text(tool["type"].raw)
	if f, ok := tool["type"]; !u.toolKind(kind) || (ok && first(f.raw) != '"') {
		u.unknown = fmt.Sprintf("the tool %q", kind)
	}
	if f, ok := tool["search_content_types"]; ok {
		u.words(f.raw, "search_content_types")
	}
	// A group of tools, or a tool that is added in the middle of a conversation.
	for _, name := range []string{"tools", "definition", "add"} {
		if err := each(tool[name].raw, u.tool); err != nil {
			return err
		}
	}
	return nil
}

// choices are the ways to choose a tool that do not name one that runs at the backend.
var choices = []string{"auto", "any", "none", "required", "tool", "allowed_tools", "programmatic_tool_calling"}

// toolChoice notes a tool that is only named there, because a backend could take it from there.
func (u *uses) toolChoice(raw json.RawMessage) error {
	choice, err := u.fields(raw)
	if err != nil {
		return err
	}
	if kind := text(choice["type"].raw); !contains(choices, kind) && !u.toolKind(kind) {
		u.unknown = fmt.Sprintf("the choice of the tool %q", kind)
	}
	return each(choice["tools"].raw, u.toolChoice)
}

// harmlessPlugins are OpenRouter's plugins that use no feature by themselves.
var harmlessPlugins = []string{"auto-router", "auto-beta-router", "pareto-router", "switchyard-router", "jev-router", "decisions-router",
	"moderation", "file-parser", "response-healing", "context-compression", "alignment", "armor"}

func (u *uses) plugin(raw json.RawMessage) error {
	plugin, err := u.fields(raw)
	if err != nil {
		return err
	}
	id := text(plugin["id"].raw)
	switch {
	case contains(harmlessPlugins, id):
	case id == "web":
		if string(plugin["enabled"].raw) != "false" {
			u.note(featureWebSearch, "the plugin web")
		}
	default:
		u.unknown = fmt.Sprintf("the plugin %q", id)
	}
	return nil
}

// fallback reads a model that the backend may use instead. A Claude model neither searches nor draws
// unless the request asks for it, and OpenRouter reads a request for more after a colon or an at sign.
func (u *uses) fallback(raw json.RawMessage) error {
	f, err := u.fields(raw)
	if err != nil {
		return err
	}
	if m := text(f["model"].raw); !strings.HasPrefix(commonName(m), "claude-") || strings.ContainsAny(m, ":@") {
		u.unknown = fmt.Sprintf("the fallback %q", m)
	}
	return nil
}

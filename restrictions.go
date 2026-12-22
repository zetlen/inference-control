package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// featureWebSearch is the one feature that a key can be refused.
const featureWebSearch = "web_search"

// restrictions are what a key's calls may not ask for, and how many may run at once. A call that breaks one
// is refused and never changed. The zero value restricts nothing. A named set of them is written in the
// rules, and a key refers to it.
type restrictions struct {
	Block           []string `json:"block,omitempty"`
	MaxRequestBytes *int64   `json:"max-request-bytes,omitempty"`
	MaxOutputTokens *int64   `json:"max-output-tokens,omitempty"`
	MaxInFlight     *int64   `json:"max-in-flight,omitempty"` // the calls that run at the same time; store.hold checks it
}

func forbidden(format string, a ...any) error {
	return refusal{403, "permission_error", fmt.Sprintf(format, a...)}
}

// allowBytes checks a body before anything parses it, because what parsing costs grows with its size and
// its depth.
func (r restrictions) allowBytes(body []byte) error {
	if r.MaxRequestBytes != nil && int64(len(body)) > *r.MaxRequestBytes {
		return forbidden("This request has %d bytes, and this key's max-request-bytes is %d.", len(body), *r.MaxRequestBytes)
	}
	if tooDeep(body) {
		return refusal{400, "invalid_request_error", fmt.Sprintf("The body has arrays and objects more than %d deep.", maxDepth)}
	}
	return nil
}

// allowBody checks what the body asks for.
func (r restrictions) allowBody(u uses) error {
	if len(r.Block) == 0 {
		return nil
	}
	if u.unread != nil {
		return refusal{400, "invalid_request_error", u.unread.Error()}
	}
	if u.search != "" {
		return forbidden("This key may not use %s, and this call has %s.", featureWebSearch, u.search)
	}
	if u.unknown != "" {
		return forbidden("This key may not use %s, and the gateway cannot tell whether %s would.", featureWebSearch, u.unknown)
	}
	return nil
}

// allowOutput checks the longest answer that a call allows, with everything that adds another answer to it.
func (r restrictions) allowOutput(format string, q request) error {
	if r.MaxOutputTokens == nil || format == formatEmbeddings {
		return nil
	}
	if q.uses.unread != nil {
		return refusal{400, "invalid_request_error", q.uses.unread.Error()}
	}
	if what := cmp.Or(q.uses.unknown, q.uses.runs); what != "" {
		return forbidden("This key's max-output-tokens is %d, and the gateway cannot tell how much %s would write.", *r.MaxOutputTokens, what)
	}
	if !q.hasMaxOutput {
		name := "maxOutputTokens"
		if format != formatGemini {
			name = strings.Join(outputFields[format], " or ")
		}
		return forbidden("This key's max-output-tokens is %d, so a call must set %s.", *r.MaxOutputTokens, name)
	}
	most := q.upTo("", math.MaxInt64).Output // the hold counts less for each search, and this is a promise
	if q.wantsImageOut {
		most = max(most, geminiImageTokens*q.candidateCount)
	}
	if most > *r.MaxOutputTokens {
		return forbidden("This call allows %d output tokens in all of its answers, searches and fallbacks, and this key's max-output-tokens is %d.", most, *r.MaxOutputTokens)
	}
	return nil
}

func (k key) allowsRequest(format string, q request) error {
	if err := k.Restrictions.allowBody(q.uses); err != nil {
		return err
	}
	return k.Restrictions.allowOutput(format, q)
}

// allowModel refuses a model that searches without being asked to, when the key may not search.
func (r restrictions) allowModel(m listed) error {
	id := m.ID
	var u uses
	name := commonName(id)
	// No list of models says which ones always search. These are the names of Perplexity's and OpenAI's.
	for _, s := range []string{"sonar", "search", "deep-research"} {
		if strings.Contains(name, s) {
			u.search = id + ", which may search by itself"
		}
	}
	if m.router || strings.HasPrefix(id, "openrouter/") {
		u.unknown = id + ", which picks another model,"
	}
	return r.allowBody(u)
}

// uses is what a request asks for. One walk finds it, so that a place where a format puts tools or content
// is known to the hold, the check of the model and the restrictions alike. It leaves out what a tool takes
// and returns, which may have any names.
type uses struct {
	format  string
	search  string // a part that searches the web
	unknown string // a part that could do anything
	runs    string // a tool that the backend runs, after which the model can write another answer
	tools   []tool
	media   media   // counted for every format but Gemini, which readGeminiRequest counts
	block   *string // a type of block in Claude's messages that is not known
	tooMany bool    // a part has more values than are read
	unread  error   // why a part could not be read, which matters only to a key with restrictions
}

// usesOf reads the values at the top of a body. It fails when a part whose length is counted cannot be read
// or links to something that is not in the body.
func usesOf(format string, top map[string]field) (uses, error) {
	u := uses{format: format}
	top, err := lowered(top)
	if err != nil {
		return u, err
	}
	if err := u.request(top); err != nil {
		return u, err
	}
	// The rest of the values were not read, and could be anything.
	if u.tooMany {
		return u, errTooMany
	}
	return u, nil
}

// skip notes a part that cannot be read and goes on.
func (u *uses) skip(err error) {
	u.tooMany = u.tooMany || errors.Is(err, errTooMany)
	if u.unread == nil {
		u.unread = err
	}
}

// fields reads an object with its names in lower case.
func (u *uses) fields(raw json.RawMessage) (map[string]field, error) {
	read := topFields
	if u.format == formatGemini {
		read = geminiFields
	}
	in, err := read(raw)
	if err != nil {
		return nil, err
	}
	return lowered(in)
}

// lowered puts the names of an object in lower case, because some backends ignore case, and leaves out the
// values that are null. The upper case comes first for the few letters outside ASCII that such a backend
// takes for ASCII ones.
func lowered(in map[string]field) (map[string]field, error) {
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
		values, err := items(raw)
		if err != nil {
			return err
		}
		for _, it := range values {
			if err := each(it, read); err != nil {
				return err
			}
		}
	}
	return nil
}

func (u *uses) request(top map[string]field) error {
	for name, f := range top {
		var err error
		switch name {
		case "messages", "input", "contents":
			if err := each(f.raw, u.in(aMessage)); err != nil {
				return err
			}
		case "system":
			if err := each(f.raw, u.in(aBlock)); err != nil {
				return err
			}
		case "instructions", "systeminstruction", "prediction":
			err = each(f.raw, u.in(elsewhere))
		case "tools":
			err = each(f.raw, u.tool)
		case "tool_choice":
			err = each(f.raw, u.toolChoice)
		case "plugins":
			err = each(f.raw, u.plugin)
		case "fallbacks":
			err = each(f.raw, u.fallback)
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
		case "generatecontentrequest", "generate_content_request": // what countTokens can take in place of contents
			var inner map[string]field
			if inner, err = u.fields(f.raw); err == nil {
				err = u.request(inner)
			}
		case "web_search_options":
			u.search = name
		}
		if err != nil {
			u.skip(fmt.Errorf("%s cannot be read: %w", name, err))
		}
	}
	return nil
}

// place is where a piece of content is.
type place int

const (
	elsewhere place = iota // anywhere else, such as in a label or a citation, where a name may mean anything
	counted                // where a format puts content, whose length the hold counts
	aSource                // where the source of a counted piece is, which mediaOf reads with the piece
	aBlock                 // counted, and a block in Claude's messages
	aMessage               // counted, and a message or an item of the input
)

func (u *uses) in(where place) func(json.RawMessage) error {
	return func(raw json.RawMessage) error { return u.content(raw, where) }
}

// content reads a piece of content and everything in it. Only a counted one can fail.
func (u *uses) content(raw json.RawMessage, where place) error {
	part, err := u.fields(raw)
	if err != nil {
		if where == elsewhere {
			u.skip(err)
			return nil
		}
		return fmt.Errorf("a piece of the content cannot be read: %w", err)
	}
	kind := text(part["type"].raw)
	if where == aBlock {
		if !anthropicBlockTypes[kind] {
			u.block = &kind
		}
		if tool := part["tool"].raw; kind == "tool_addition" && (first(tool) != '{' || isEmpty(tool)) {
			u.unreadTool(fmt.Errorf("a tool_addition has no tool that can be read"))
		}
	}
	if where != elsewhere && where != aSource && u.format != formatGemini {
		m, err := mediaOf(part)
		if err != nil {
			return err
		}
		u.media.add(m)
	}
	for name, f := range part {
		if isEmpty(f.raw) {
			continue
		}
		inner := elsewhere
		switch name {
		case "input", "args", "arguments", "env", "response", "metadata", "cache_control": // what a tool took and returned, and labels
			continue
		case "tools", "tool", "definition":
			if err := each(f.raw, u.tool); err != nil {
				return err
			}
			continue
		case "content":
			switch {
			case where == aMessage, where == aBlock && kind == "tool_result":
				inner = aBlock
			case where != elsewhere:
				inner = counted
			}
		case "output":
			if where != elsewhere {
				inner = counted
			}
		case "source":
			if where != elsewhere {
				inner = aSource
			}
		}
		if err := each(f.raw, u.in(inner)); err != nil {
			return err
		}
	}
	return nil
}

// isEmpty reports whether a value holds nothing.
func isEmpty(raw json.RawMessage) bool {
	if len(raw) > 100 {
		return false
	}
	s := strings.Join(strings.Fields(string(raw)), "")
	return s == `""` || s == "[]" || s == "{}"
}

// harmlessTools are the tools that do not search. The caller runs them, or they draw, or they only find or
// group other tools in the same request. A tool that is not listed could search: one that fetches a page can
// read search results.
var harmlessTools = []string{"", "function", "custom", "namespace", "tool_definition", "tool_reference", "tool_search", "apply_patch", "local_shell",
	"computer", "computer_use", "computer_use_preview", "clock", "image_generation", "openrouter:image_generation",
	"openrouter:tool_search", "openrouter:apply_patch", "openrouter:datetime", "openrouter:experimental__search_models"}

var harmlessToolPrefixes = []string{"bash_", "text_editor_", "computer_", "browser_toolset_", "memory_", "tool_search_tool_", "wait_"}

// toolKind notes a type of tool that searches, and reports whether the type is known.
func (u *uses) toolKind(kind string) bool {
	// The hold already counts the answers that Claude's own search allows.
	claudes := u.format == formatAnthropic && kind != openRouterSearch
	if strings.HasPrefix(kind, "openrouter:") || kind == "image_generation" || (strings.HasPrefix(kind, "web_search") && !claudes) {
		u.runs = "the model after the tool " + kind
	}
	if kind == openRouterSearch || kind == "web_search" || strings.HasPrefix(kind, "web_search_") {
		u.search = "the tool " + kind
		return true
	}
	return contains(harmlessTools, kind) || slices.ContainsFunc(harmlessToolPrefixes, func(p string) bool { return strings.HasPrefix(kind, p) })
}

// unreadTool keeps a tool that cannot be read, which could be any tool.
func (u *uses) unreadTool(err error) {
	u.skip(err)
	if len(u.tools) == maxItems {
		u.tooMany = true
		return
	}
	u.tools = append(u.tools, tool{err: err})
}

// tool reads a tool and the tools inside it. One that cannot be read is kept as such.
func (u *uses) tool(raw json.RawMessage) error {
	fields, err := u.fields(raw)
	if err != nil {
		u.unreadTool(err)
		return nil
	}
	if u.format == formatGemini {
		for name := range fields {
			switch name {
			case "functiondeclarations":
			case "googlesearch", "googlesearchretrieval":
				u.search = "the tool " + name
			default:
				u.unknown = "the tool " + name
			}
		}
		return nil
	}
	if len(u.tools) == maxItems {
		return errTooMany
	}
	kind := text(fields["type"].raw)
	u.tools = append(u.tools, tool{kind: kind, fields: fields})
	if f, ok := fields["type"]; !u.toolKind(kind) || (ok && first(f.raw) != '"') {
		u.unknown = fmt.Sprintf("the tool %q", kind)
	}
	if _, ok := fields["definition"]; kind == "tool_definition" && !ok {
		u.unreadTool(fmt.Errorf("a tool_definition has no definition that can be read"))
	}
	// A group of tools, or a tool that is added in the middle of a conversation.
	for _, name := range toolGroups {
		if f, ok := fields[name]; ok && first(f.raw) != '{' && first(f.raw) != '[' {
			u.unreadTool(fmt.Errorf("the %s of a tool cannot be read", name))
		}
		if err := each(fields[name].raw, u.tool); err != nil {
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

// harmlessPlugins are OpenRouter's plugins that do not search.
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
			u.search = "the plugin web"
		}
	default:
		u.unknown = fmt.Sprintf("the plugin %q", id)
	}
	return nil
}

// fallback reads a model that the backend may use instead. A Claude model does not search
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

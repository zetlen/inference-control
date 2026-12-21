package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
)

// media is what the images and audio of a request add to the tokens its body can be.
type media struct {
	images int64
	// bytes corrects the count of one token for each byte of the body. An image's data is left out of it,
	// because an image counts by its size on screen. Audio adds to it.
	bytes int64
}

func (m *media) add(n media) { m.images += n.images; m.bytes += n.bytes }

// imageTokens is above what the makers count for one image of the largest size: 4,784 for Claude, 2,240 for
// Gemini, 36,000 for OpenAI's current models and about 48,000 for gpt-4o-mini. Another maker's model gets
// the highest.
func imageTokens(model string) int64 {
	model = strings.ToLower(model)
	if strings.Contains(model, "claude") || strings.Contains(model, "gemini") {
		return 5_000
	}
	return 50_000
}

// isPicture reports whether a media type is one that the makers count as an image. Anything else, such as
// an SVG, which is text, also counts by its bytes.
func isPicture(mime string) bool {
	switch strings.ToLower(mime) {
	case "image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif", "image/heic", "image/heif":
		return true
	}
	return false
}

func text(raw json.RawMessage) string {
	var s string
	json.Unmarshal(raw, &s)
	return s
}

func first(raw json.RawMessage) byte {
	if raw = bytes.TrimSpace(raw); len(raw) > 0 {
		return raw[0]
	}
	return 0
}

// linked returns the images of the content, in the body or linked to. It refuses anything else that the
// body names and does not hold, such as a file or an earlier answer, because nothing here says how long
// it is. It looks only where the formats put content, so the arguments of a tool may have any names.
func linked(raw json.RawMessage) (media, error) {
	switch first(raw) {
	case '[':
		var parts []json.RawMessage
		if err := json.Unmarshal(raw, &parts); err != nil {
			return media{}, err
		}
		var sum media
		for _, p := range parts {
			n, err := linked(p)
			if err != nil {
				return media{}, err
			}
			sum.add(n)
		}
		return sum, nil
	case '{':
		return linkedPart(raw)
	}
	return media{}, nil // text
}

func linkedPart(raw json.RawMessage) (media, error) {
	b, err := topFields(raw)
	if err != nil {
		return media{}, fmt.Errorf("a piece of the content cannot be read: %w", err)
	}
	has := func(name string) bool { f, ok := b[name]; return ok && first(f.raw) != 'n' && string(f.raw) != `""` }
	kind := text(b["type"].raw)
	image := kind == "image" || kind == "input_image" || kind == "image_url"
	link := has("file_id") || has("file_url") || has("video_url")

	var data int64
	if has("image_url") {
		u := b["image_url"].raw
		if first(u) == '{' {
			inner, err := topFields(u)
			if err != nil {
				return media{}, err
			}
			u = inner["url"].raw
		}
		address := text(u)
		link = link || !strings.HasPrefix(address, "data:")
		if mime, _, ok := strings.Cut(strings.TrimPrefix(address, "data:"), ";base64,"); image && !link && ok && isPicture(mime) {
			data -= int64(len(u))
		}
	}
	var sum media
	if has("source") && first(b["source"].raw) == '{' {
		src, err := topFields(b["source"].raw)
		if err != nil {
			return media{}, err
		}
		switch text(src["type"].raw) {
		case "base64":
			if image && isPicture(text(src["media_type"].raw)) {
				data -= int64(len(src["data"].raw))
			}
		case "text":
		case "content":
			if sum, err = linked(src["content"].raw); err != nil {
				return media{}, err
			}
		default:
			link = true
		}
	}
	files := []map[string]field{b}
	if has("file") && first(b["file"].raw) == '{' {
		inner, err := topFields(b["file"].raw)
		if err != nil {
			return media{}, err
		}
		_, stored := inner["file_id"]
		link = link || stored
		files = append(files, inner)
	}
	for _, f := range files {
		// The data of a file can be given as an address. Base64 has no colon.
		if d := text(f["file_data"].raw); strings.Contains(d, ":") && !strings.HasPrefix(d, "data:") {
			link = true
		}
	}
	_, named := b["id"]
	if kind == "item_reference" || (named && kind == "" && !has("content")) {
		link = true
	}

	if link && !image {
		return media{}, fmt.Errorf("the content links to something whose length cannot be counted; put it in the body")
	}
	if image {
		sum.add(media{images: 1, bytes: data})
	}
	for _, name := range []string{"content", "output"} {
		n, err := linked(b[name].raw)
		if err != nil {
			return media{}, err
		}
		sum.add(n)
	}
	return sum, nil
}

// picksModel names a part of the body that can bring in a model other than the one in "model", or "".
func picksModel(fields map[string]field) string {
	for _, name := range []string{"preset", "plugins", "route", "fallbacks"} {
		if f, ok := fields[name]; ok && string(f.raw) != "null" {
			return name
		}
	}
	if toolsPickModel(fields["tools"].raw) || messagesPickModel(fields["messages"].raw) || slices.ContainsFunc(inputTools(fields), toolsPickModel) {
		return "a tool with its own model"
	}
	return ""
}

// inputTools returns the lists of tools in the input of a Responses request. Codex can send its tools
// there, and a tool search can add the tools it found.
func inputTools(fields map[string]field) []json.RawMessage {
	var items, lists []json.RawMessage
	if first(fields["input"].raw) == '[' {
		json.Unmarshal(fields["input"].raw, &items)
	}
	for _, it := range items {
		if item, err := topFields(it); err == nil {
			lists = append(lists, item["tools"].raw)
		}
	}
	return lists
}

func toolsPickModel(raw json.RawMessage) bool {
	var tools []json.RawMessage
	if first(raw) != '[' {
		return false
	}
	if json.Unmarshal(raw, &tools) != nil {
		return true
	}
	return slices.ContainsFunc(tools, toolPicksModel)
}

// toolPicksModel reports whether a tool has a setting for a model. What a caller's own function takes as
// arguments may have any names, so the description of those is left out, and nothing else is.
func toolPicksModel(raw json.RawMessage) bool {
	tool, err := topFields(raw)
	if err != nil {
		return true
	}
	kind := text(tool["type"].raw)
	for name, f := range tool {
		switch {
		case (kind == "" || kind == "custom") && name == "input_schema",
			kind == "function" && (name == "parameters" || name == "function"),
			kind == "custom" && name == "format":
		case kind == "namespace" && name == "tools": // a group of functions
			if toolsPickModel(f.raw) {
				return true
			}
		default:
			if aboutModel(name) || settingPicksModel(f.raw) {
				return true
			}
		}
	}
	return false
}

func aboutModel(name string) bool { return strings.Contains(strings.ToLower(name), "model") }

func settingPicksModel(raw json.RawMessage) bool {
	switch first(raw) {
	case '[':
		var items []json.RawMessage
		return json.Unmarshal(raw, &items) != nil || slices.ContainsFunc(items, settingPicksModel)
	case '{':
		fields, err := topFields(raw)
		if err != nil {
			return true
		}
		for name, f := range fields {
			if aboutModel(name) || settingPicksModel(f.raw) {
				return true
			}
		}
	}
	return false
}

// messagesPickModel checks mid-conversation tool_addition blocks for tools that configure their own model.
func messagesPickModel(raw json.RawMessage) bool {
	if first(raw) != '[' {
		return false
	}
	var msgs []json.RawMessage
	if json.Unmarshal(raw, &msgs) != nil {
		return true
	}
	for _, m := range msgs {
		fields, err := topFields(m)
		if err != nil {
			return true
		}
		if blocksPickModel(fields["content"].raw) {
			return true
		}
	}
	return false
}

func blocksPickModel(raw json.RawMessage) bool {
	if first(raw) != '[' {
		return false
	}
	var blocks []json.RawMessage
	if json.Unmarshal(raw, &blocks) != nil {
		return true
	}
	for _, b := range blocks {
		fields, err := topFields(b)
		if err != nil {
			return true
		}
		switch text(fields["type"].raw) {
		case "tool_addition":
			t, err := topFields(fields["tool"].raw)
			if err != nil {
				return true
			}
			if text(t["type"].raw) == "tool_definition" && toolPicksModel(t["definition"].raw) {
				return true
			}
		case "tool_result":
			if blocksPickModel(fields["content"].raw) {
				return true
			}
		}
	}
	return false
}

// anthropicTopFields are the top-level Messages API fields allowed when routing to a backend that does
// not report costs. Unknown fields (including container and mcp_servers) are refused so new billable
// features cannot bypass accounting silently.
var anthropicTopFields = map[string]bool{
	"model": true, "messages": true, "max_tokens": true, "system": true, "stream": true,
	"tools": true, "tool_choice": true, "stop_sequences": true, "metadata": true,
	"temperature": true, "top_p": true, "top_k": true,
	"cache_control": true, "thinking": true, "output_config": true, "safeguards": true,
	"context_management": true, "diagnostics": true, "speed": true, "inference_geo": true,
	"service_tier": true, "fallbacks": true,
}

var anthropicContextEdits = map[string]bool{
	"clear_thinking_20251015":  true,
	"clear_tool_uses_20250919": true,
	"compact_20260112":         true,
}

var anthropicBlockTypes = map[string]bool{
	"text": true, "image": true, "document": true, "thinking": true, "redacted_thinking": true,
	"tool_use": true, "tool_result": true, "compaction": true, "search_result": true,
	"fallback": true, "connector_text": true, "server_tool_use": true, "web_search_tool_result": true,
	"tool_reference": true, "tool_removal": true, "tool_addition": true,
}

// anthropicValidate checks an Anthropic Messages request against the allowlists of top-level fields,
// context_management edits, message content block types, and tools (both in tools[] and in
// mid-conversation tool_addition blocks). It returns the total bounded web_search max_uses across
// valid tools even if a strict allowlist check fails, so OpenRouter callers still get accurate holds.
func anthropicValidate(fields map[string]field) (int64, error) {
	var firstErr error
	note := func(err error) {
		if firstErr == nil && err != nil {
			firstErr = err
		}
	}
	for name, f := range fields {
		if string(bytes.TrimSpace(f.raw)) == "null" {
			continue
		}
		if !anthropicTopFields[name] {
			note(fmt.Errorf("field %q is not supported on this backend because its cost cannot be counted", name))
		}
	}
	if f, ok := fields["context_management"]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
		note(anthropicContextManagement(f.raw))
	}
	searches, err := anthropicTools(fields["tools"].raw)
	note(err)
	if f, ok := fields["system"]; ok && first(f.raw) == '[' {
		n, err := anthropicBlocks(f.raw)
		searches += n
		note(err)
	}
	if f, ok := fields["messages"]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
		n, err := anthropicMessages(f.raw)
		searches += n
		note(err)
	}
	return searches, firstErr
}

func anthropicContextManagement(raw json.RawMessage) error {
	cm, err := topFields(raw)
	if err != nil {
		return fmt.Errorf("context_management cannot be read: %w", err)
	}
	f, ok := cm["edits"]
	if !ok || string(bytes.TrimSpace(f.raw)) == "null" {
		return nil
	}
	var edits []json.RawMessage
	if first(f.raw) != '[' || json.Unmarshal(f.raw, &edits) != nil {
		return fmt.Errorf("context_management.edits must be a JSON array")
	}
	for _, ed := range edits {
		ef, err := topFields(ed)
		if err != nil {
			return fmt.Errorf("a context_management edit cannot be read: %w", err)
		}
		var kind string
		if tf, ok := ef["type"]; !ok || json.Unmarshal(tf.raw, &kind) != nil || !anthropicContextEdits[kind] {
			return fmt.Errorf("context_management edit %q is not supported on this backend", kind)
		}
	}
	return nil
}

func anthropicMessages(raw json.RawMessage) (int64, error) {
	var msgs []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &msgs) != nil {
		return 0, fmt.Errorf("messages must be a JSON array")
	}
	var searches int64
	var firstErr error
	for _, m := range msgs {
		fields, err := topFields(m)
		if err != nil {
			return searches, fmt.Errorf("a message cannot be read: %w", err)
		}
		if c, ok := fields["content"]; ok && first(c.raw) == '[' {
			n, err := anthropicBlocks(c.raw)
			searches += n
			if firstErr == nil && err != nil {
				firstErr = err
			}
		}
	}
	return searches, firstErr
}

func anthropicBlocks(raw json.RawMessage) (int64, error) {
	var blocks []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &blocks) != nil {
		return 0, fmt.Errorf("content must be a JSON array")
	}
	var searches int64
	var firstErr error
	note := func(err error) {
		if firstErr == nil && err != nil {
			firstErr = err
		}
	}
	for _, b := range blocks {
		fields, err := topFields(b)
		if err != nil {
			note(fmt.Errorf("a content block cannot be read: %w", err))
			continue
		}
		var kind string
		if tf, ok := fields["type"]; !ok || json.Unmarshal(tf.raw, &kind) != nil || !anthropicBlockTypes[kind] {
			note(fmt.Errorf("content block type %q is not supported on this backend", kind))
			continue
		}
		switch kind {
		case "tool_addition":
			tf, ok := fields["tool"]
			if !ok {
				note(fmt.Errorf("tool_addition requires a tool object"))
				continue
			}
			toolObj, err := topFields(tf.raw)
			if err != nil {
				note(fmt.Errorf("tool_addition.tool cannot be read: %w", err))
				continue
			}
			var toolKind string
			if k, ok := toolObj["type"]; !ok || json.Unmarshal(k.raw, &toolKind) != nil {
				note(fmt.Errorf("tool_addition.tool.type must be a string"))
				continue
			}
			switch toolKind {
			case "tool_reference":
			case "tool_definition":
				def, ok := toolObj["definition"]
				if !ok {
					note(fmt.Errorf("tool_definition requires a definition object"))
					continue
				}
				n, err := anthropicTool(def.raw)
				searches += n
				note(err)
			default:
				note(fmt.Errorf("tool_addition type %q is not supported on this backend", toolKind))
			}
		case "tool_result":
			if c, ok := fields["content"]; ok && first(c.raw) == '[' {
				n, err := anthropicBlocks(c.raw)
				searches += n
				note(err)
			}
		}
	}
	return searches, firstErr
}

// anthropicTools checks every tool in an Anthropic request against the tools whose costs are bounded:
// zero-fee client and server tools are allowed, web_search requires max_uses so its fee and turn count
// can be held before the call, and any other tool type (such as web_fetch or code_execution) is refused.
func anthropicTools(raw json.RawMessage) (int64, error) {
	if len(raw) == 0 || string(bytes.TrimSpace(raw)) == "null" {
		return 0, nil
	}
	var tools []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &tools) != nil {
		return 0, fmt.Errorf("tools must be a JSON array")
	}
	var searches int64
	var firstErr error
	for _, t := range tools {
		n, err := anthropicTool(t)
		searches += n
		if firstErr == nil && err != nil {
			firstErr = err
		}
	}
	return searches, firstErr
}

func anthropicTool(raw json.RawMessage) (int64, error) {
	fields, err := topFields(raw)
	if err != nil {
		return 0, fmt.Errorf("a tool cannot be read: %w", err)
	}
	var kind string
	if f, ok := fields["type"]; ok && string(bytes.TrimSpace(f.raw)) != "null" {
		if err := json.Unmarshal(f.raw, &kind); err != nil {
			return 0, fmt.Errorf("tool type must be a string")
		}
	}
	switch {
	case kind == "", kind == "custom", kind == "function":
		return 0, nil
	case kind == "namespace":
		return anthropicTools(fields["tools"].raw)
	case strings.HasPrefix(kind, "bash_"),
		strings.HasPrefix(kind, "text_editor_"),
		strings.HasPrefix(kind, "computer_"),
		strings.HasPrefix(kind, "browser_toolset_"),
		strings.HasPrefix(kind, "memory_"),
		strings.HasPrefix(kind, "tool_search_tool_"),
		strings.HasPrefix(kind, "wait_"):
		return 0, nil
	case kind == openRouterSearch:
		return openRouterSearches(fields), fmt.Errorf("tool type %q works only on OpenRouter", kind)
	case kind == "web_search" || strings.HasPrefix(kind, "web_search_"):
		f, ok := fields["max_uses"]
		if !ok || string(bytes.TrimSpace(f.raw)) == "null" {
			return uncappedSearches, fmt.Errorf("tool %q requires max_uses so its fee can be held before the call", kind)
		}
		n, ok := f.count()
		if !ok || n < 1 || n > 1000 {
			if n < 1 {
				n = uncappedSearches
			}
			return min(n, 1000), fmt.Errorf("tool %q max_uses must be a whole number from 1 to 1000", kind)
		}
		return n, nil
	default:
		return 0, fmt.Errorf("tool type %q is not supported on this backend because its cost cannot be bounded", kind)
	}
}

// uncappedSearches is the number of web searches held for a call that does not limit them. OpenRouter stops
// its own tools after this many steps.
const uncappedSearches = 30

// openAISearches returns the most web searches that the tools of a Responses or Chat Completions request
// allow. All of the backend's tools share the limit in max_tool_calls.
func openAISearches(fields map[string]field) int64 {
	most := int64(uncappedSearches)
	if f := fields["max_tool_calls"]; !isNullRaw(f.raw) {
		if n, ok := f.count(); ok {
			most = n
		}
	}
	searches := toolSearches(fields["tools"].raw, most)
	for _, tools := range inputTools(fields) {
		searches += toolSearches(tools, most)
	}
	return min(searches, most)
}

// toolSearches adds up the web searches that a list of tools allows, at most `most` for each tool.
func toolSearches(raw json.RawMessage, most int64) int64 {
	var tools []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &tools) != nil {
		return 0
	}
	var searches int64
	for _, t := range tools {
		tool, err := topFields(t)
		if err != nil {
			continue
		}
		switch kind := text(tool["type"].raw); {
		case kind == openRouterSearch:
			searches += min(openRouterSearches(tool), most)
		case kind == "web_search" || strings.HasPrefix(kind, "web_search_"):
			searches += most
		}
	}
	return searches
}

// openRouterSearch is OpenRouter's own search tool, which it takes in every format.
const openRouterSearch = "openrouter:web_search"

func openRouterSearches(tool map[string]field) int64 {
	if settings, err := topFields(tool["parameters"].raw); err == nil {
		if n, ok := settings["max_uses"].count(); ok && n > 0 {
			return min(n, uncappedSearches)
		}
	}
	return uncappedSearches
}

// searchesFirst counts the searches that OpenRouter runs once before the model answers.
func searchesFirst(fields map[string]field) int64 {
	var plugins []json.RawMessage
	if first(fields["plugins"].raw) == '[' {
		json.Unmarshal(fields["plugins"].raw, &plugins)
	}
	for _, p := range plugins {
		if plugin, err := topFields(p); err == nil && text(plugin["id"].raw) == "web" {
			return 1
		}
	}
	if !isNullRaw(fields["web_search_options"].raw) {
		return 1
	}
	return 0
}

// geminiSearchHold is the number of Google Search grounding queries held per call when googleSearch
// is enabled, because Gemini's request has no max_uses cap.
const geminiSearchHold = 5

// geminiImageTokens is the token count of an 8K generated image (the largest documented Gemini image output).
const geminiImageTokens = 11_340

// geminiKeyMap maps snake_case Gemini REST JSON keys to their canonical camelCase names so both
// spellings are validated identically and duplicate mixed-case keys are refused.
var geminiKeyMap = map[string]string{
	"system_instruction":                   "systemInstruction",
	"tool_config":                          "toolConfig",
	"safety_settings":                      "safetySettings",
	"generation_config":                    "generationConfig",
	"cached_content":                       "cachedContent",
	"service_tier":                         "serviceTier",
	"continuation_token":                   "continuationToken",
	"cache_control":                        "cacheControl",
	"include_server_side_tool_invocations": "includeServerSideToolInvocations",
	"max_output_tokens":                    "maxOutputTokens",
	"candidate_count":                      "candidateCount",
	"stop_sequences":                       "stopSequences",
	"top_p":                                "topP",
	"top_k":                                "topK",
	"response_mime_type":                   "responseMimeType",
	"response_schema":                      "responseSchema",
	"response_json_schema":                 "responseJsonSchema",
	"presence_penalty":                     "presencePenalty",
	"frequency_penalty":                    "frequencyPenalty",
	"response_logprobs":                    "responseLogprobs",
	"enable_enhanced_civic_answers":        "enableEnhancedCivicAnswers",
	"response_modalities":                  "responseModalities",
	"speech_config":                        "speechConfig",
	"thinking_config":                      "thinkingConfig",
	"image_config":                         "imageConfig",
	"media_resolution":                     "mediaResolution",
	"enable_affective_dialog":              "enableAffectiveDialog",
	"response_format":                      "responseFormat",
	"translation_config":                   "translationConfig",
	"audio_transcription_config":           "audioTranscriptionConfig",
	"property_ordering":                    "propertyOrdering",
	"include_thoughts":                     "includeThoughts",
	"thinking_budget":                      "thinkingBudget",
	"thinking_level":                       "thinkingLevel",
	"function_declarations":                "functionDeclarations",
	"google_search":                        "googleSearch",
	"google_search_retrieval":              "googleSearchRetrieval",
	"code_execution":                       "codeExecution",
	"computer_use":                         "computerUse",
	"url_context":                          "urlContext",
	"file_search":                          "fileSearch",
	"mcp_servers":                          "mcpServers",
	"google_maps":                          "googleMaps",
	"inline_data":                          "inlineData",
	"file_data":                            "fileData",
	"function_call":                        "functionCall",
	"function_response":                    "functionResponse",
	"executable_code":                      "executableCode",
	"code_execution_result":                "codeExecutionResult",
	"thought_signature":                    "thoughtSignature",
	"mime_type":                            "mimeType",
	"file_uri":                             "fileUri",
	"parameters_json_schema":               "parametersJsonSchema",
	"response_json_schema_ref":             "responseJsonSchemaRef",
}

// geminiFields parses a JSON object without modifying any byte, canonicalizing snake_case keys and
// rejecting duplicate keys (including camelCase/snake_case or case-variant collisions).
func geminiFields(raw json.RawMessage) (map[string]field, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	if t, err := dec.Token(); err != nil || t != json.Delim('{') {
		return nil, fmt.Errorf("the body is not a JSON object")
	}
	fields := map[string]field{}
	lower := map[string]string{}
	for dec.More() {
		t, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("the body is not valid JSON: %w", err)
		}
		name := t.(string)
		canon := name
		if mapped, ok := geminiKeyMap[name]; ok {
			canon = mapped
		}
		if _, twice := fields[canon]; twice {
			return nil, fmt.Errorf("the body has %q twice", name)
		}
		lk := strings.ToLower(canon)
		if prev, clash := lower[lk]; clash && prev != canon {
			return nil, fmt.Errorf("the body has %q; spell it %q", name, prev)
		}
		lower[lk] = canon
		var val json.RawMessage
		if err := dec.Decode(&val); err != nil {
			return nil, fmt.Errorf("the body is not valid JSON: %w", err)
		}
		end := int(dec.InputOffset())
		fields[canon] = field{val, end - len(val), end}
	}
	if _, err := dec.Token(); err != nil {
		return nil, fmt.Errorf("the body is not valid JSON: %w", err)
	}
	if dec.More() {
		return nil, fmt.Errorf("the body has more than one JSON value")
	}
	return fields, nil
}

var geminiTopFields = map[string]bool{
	"model":             true,
	"contents":          true,
	"systemInstruction": true,
	"tools":             true,
	"toolConfig":        true,
	"safetySettings":    true,
	"generationConfig":  true,
	"serviceTier":       true,
	"cacheControl":      true,
	"labels":            true,
	"store":             true,
}

var geminiGenConfigFields = map[string]bool{
	"stopSequences":              true,
	"maxOutputTokens":            true,
	"candidateCount":             true,
	"temperature":                true,
	"topP":                       true,
	"topK":                       true,
	"seed":                       true,
	"responseMimeType":           true,
	"responseSchema":             true,
	"responseJsonSchema":         true,
	"presencePenalty":            true,
	"frequencyPenalty":           true,
	"responseLogprobs":           true,
	"logprobs":                   true,
	"enableEnhancedCivicAnswers": true,
	"responseModalities":         true,
	"speechConfig":               true,
	"thinkingConfig":             true,
	"imageConfig":                true,
	"mediaResolution":            true,
	"propertyOrdering":           true,
}

func isNullRaw(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) == 0 || string(trimmed) == "null"
}

func readGeminiRequest(body []byte) (request, error) {
	fields, err := geminiFields(body)
	if err != nil {
		return request{}, err
	}
	r := request{body: body, candidateCount: 1, geminiSearch: true}
	if f, ok := fields["cachedContent"]; ok && !isNullRaw(f.raw) {
		return request{}, fmt.Errorf("cachedContent is not supported; send the full prompt so implicit caching can apply")
	}
	for name, f := range fields {
		if isNullRaw(f.raw) {
			continue
		}
		if !geminiTopFields[name] {
			return request{}, fmt.Errorf("field %q is not supported because its cost cannot be bounded", name)
		}
	}
	if f, ok := fields["model"]; ok && !isNullRaw(f.raw) {
		var m string
		if json.Unmarshal(f.raw, &m) != nil {
			return request{}, fmt.Errorf("model must be a string")
		}
		r.bodyModel = m
	}
	if f, ok := fields["serviceTier"]; ok && !isNullRaw(f.raw) {
		var tier string
		if json.Unmarshal(f.raw, &tier) != nil {
			return request{}, fmt.Errorf("serviceTier must be a string")
		}
		switch strings.ToLower(tier) {
		case "", "unspecified", "standard":
			r.speed = "standard"
		case "flex":
			r.speed = "flex"
			r.flex = true
		case "priority":
			r.speed = "priority"
			r.fast = true
		default:
			return request{}, fmt.Errorf("serviceTier %q is not supported; use standard, flex or priority", tier)
		}
	}
	if f, ok := fields["contents"]; ok && !isNullRaw(f.raw) {
		m, err := geminiContentsMedia(f.raw)
		if err != nil {
			return request{}, err
		}
		r.media.add(m)
	}
	if f, ok := fields["systemInstruction"]; ok && !isNullRaw(f.raw) {
		m, err := geminiContentMedia(f.raw)
		if err != nil {
			return request{}, err
		}
		r.media.add(m)
	}
	if f, ok := fields["tools"]; ok && !isNullRaw(f.raw) {
		searches, picks, err := geminiToolsCheck(f.raw)
		if err != nil {
			return request{}, err
		}
		r.webSearches = searches
		r.picks = picks
	}
	if f, ok := fields["generationConfig"]; ok && !isNullRaw(f.raw) {
		if err := parseGeminiGenConfig(f.raw, &r); err != nil {
			return request{}, err
		}
	}
	if r.picks == "" {
		for _, name := range []string{"toolConfig", "safetySettings", "cacheControl", "labels"} {
			if f, ok := fields[name]; ok && !isNullRaw(f.raw) && settingPicksModel(f.raw) {
				r.picks = name
				break
			}
		}
	}
	return r, nil
}

func parseGeminiGenConfig(raw json.RawMessage, r *request) error {
	gc, err := geminiFields(raw)
	if err != nil {
		return fmt.Errorf("generationConfig cannot be read: %w", err)
	}
	for name, f := range gc {
		if isNullRaw(f.raw) {
			continue
		}
		if !geminiGenConfigFields[name] {
			return fmt.Errorf("generationConfig.%s is not supported because its cost cannot be bounded", name)
		}
	}
	if f, ok := gc["maxOutputTokens"]; ok && !isNullRaw(f.raw) {
		n, ok := f.count()
		if !ok || n < 1 {
			return fmt.Errorf("maxOutputTokens must be a positive whole number")
		}
		r.maxOutput = n
		r.hasMaxOutput = true
	}
	if f, ok := gc["candidateCount"]; ok && !isNullRaw(f.raw) {
		n, ok := f.count()
		if !ok || n < 1 || n > 8 {
			return fmt.Errorf("candidateCount must be a whole number from 1 to 8")
		}
		r.candidateCount = n
	}
	if f, ok := gc["responseModalities"]; ok && !isNullRaw(f.raw) {
		var mods []string
		if first(f.raw) != '[' || json.Unmarshal(f.raw, &mods) != nil {
			return fmt.Errorf("responseModalities must be an array of strings")
		}
		for _, m := range mods {
			switch strings.ToUpper(m) {
			case "", "MODALITY_UNSPECIFIED", "TEXT":
			case "IMAGE":
				r.wantsImageOut = true
			case "AUDIO":
				r.wantsAudioOut = true
			default:
				return fmt.Errorf("responseModality %q is not supported because its cost cannot be bounded", m)
			}
		}
	}
	if f, ok := gc["imageConfig"]; ok && !isNullRaw(f.raw) {
		r.wantsImageOut = true
	}
	if f, ok := gc["speechConfig"]; ok && !isNullRaw(f.raw) {
		r.wantsAudioOut = true
	}
	if f, ok := gc["thinkingConfig"]; ok && !isNullRaw(f.raw) {
		tc, err := geminiFields(f.raw)
		if err != nil {
			return fmt.Errorf("thinkingConfig cannot be read: %w", err)
		}
		for name, tf := range tc {
			if isNullRaw(tf.raw) {
				continue
			}
			switch name {
			case "includeThoughts":
				var b bool
				if json.Unmarshal(tf.raw, &b) != nil {
					return fmt.Errorf("thinkingConfig.includeThoughts must be a boolean")
				}
			case "thinkingBudget":
				var n float64
				if json.Unmarshal(tf.raw, &n) != nil || n < -1 || n > 1e12 || n != math.Trunc(n) {
					return fmt.Errorf("thinkingConfig.thinkingBudget must be a whole number >= -1")
				}
				if n > 0 {
					r.thinkingBudget = int64(n)
				}
			case "thinkingLevel":
				var lvl string
				if json.Unmarshal(tf.raw, &lvl) != nil {
					return fmt.Errorf("thinkingConfig.thinkingLevel must be a string")
				}
				switch strings.ToUpper(lvl) {
				case "", "THINKING_LEVEL_UNSPECIFIED", "MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH":
				default:
					return fmt.Errorf("thinkingConfig.thinkingLevel %q is not supported", lvl)
				}
			default:
				return fmt.Errorf("thinkingConfig.%s is not supported", name)
			}
		}
	}
	if r.hasMaxOutput {
		r.maxOutput *= r.candidateCount
	}
	return nil
}

func geminiContentsMedia(raw json.RawMessage) (media, error) {
	var items []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &items) != nil {
		return media{}, fmt.Errorf("contents must be a JSON array")
	}
	var sum media
	for _, item := range items {
		n, err := geminiContentMedia(item)
		if err != nil {
			return media{}, err
		}
		sum.add(n)
	}
	return sum, nil
}

func geminiContentMedia(raw json.RawMessage) (media, error) {
	c, err := geminiFields(raw)
	if err != nil {
		return media{}, fmt.Errorf("content cannot be read: %w", err)
	}
	pf, ok := c["parts"]
	if !ok || isNullRaw(pf.raw) {
		return media{}, nil
	}
	var parts []json.RawMessage
	if first(pf.raw) != '[' || json.Unmarshal(pf.raw, &parts) != nil {
		return media{}, fmt.Errorf("content.parts must be a JSON array")
	}
	var sum media
	for _, p := range parts {
		n, err := geminiPartMedia(p)
		if err != nil {
			return media{}, err
		}
		sum.add(n)
	}
	return sum, nil
}

func geminiPartMedia(raw json.RawMessage) (media, error) {
	pf, err := geminiFields(raw)
	if err != nil {
		return media{}, fmt.Errorf("a content part cannot be read: %w", err)
	}
	if f, ok := pf["fileData"]; ok && !isNullRaw(f.raw) {
		return media{}, fmt.Errorf("fileData references are not supported because their token count cannot be bounded; send inlineData instead")
	}
	var sum media
	if f, ok := pf["inlineData"]; ok && !isNullRaw(f.raw) {
		in, err := geminiFields(f.raw)
		if err != nil {
			return media{}, fmt.Errorf("inlineData cannot be read: %w", err)
		}
		mime := strings.ToLower(text(in["mimeType"].raw))
		switch {
		case strings.HasPrefix(mime, "video/"):
			return media{}, fmt.Errorf("inline video (%s) is not supported because video token count cannot be bounded from byte size", mime)
		case strings.HasPrefix(mime, "audio/"):
			// Audio tokenizes by duration, not compressed bytes; hold at least 1 token per base64 byte.
			sum.bytes += int64(len(in["data"].raw))
		case strings.HasPrefix(mime, "text/"):
		case isPicture(mime):
			sum.add(media{images: 1, bytes: -int64(len(in["data"].raw))})
		default:
			sum.images++
		}
	}
	if f, ok := pf["functionResponse"]; ok && !isNullRaw(f.raw) {
		fr, err := geminiFields(f.raw)
		if err != nil {
			return media{}, fmt.Errorf("functionResponse cannot be read: %w", err)
		}
		if rp, ok := fr["parts"]; ok && !isNullRaw(rp.raw) {
			var sub []json.RawMessage
			if first(rp.raw) != '[' || json.Unmarshal(rp.raw, &sub) != nil {
				return media{}, fmt.Errorf("functionResponse.parts must be a JSON array")
			}
			for _, sp := range sub {
				n, err := geminiPartMedia(sp)
				if err != nil {
					return media{}, err
				}
				sum.add(n)
			}
		}
	}
	return sum, nil
}

func geminiToolsCheck(raw json.RawMessage) (int64, string, error) {
	var tools []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &tools) != nil {
		return 0, "", fmt.Errorf("tools must be a JSON array")
	}
	var searches int64
	var picks string
	for _, t := range tools {
		tf, err := geminiFields(t)
		if err != nil {
			return 0, "", fmt.Errorf("a tool cannot be read: %w", err)
		}
		for name, f := range tf {
			if isNullRaw(f.raw) {
				continue
			}
			switch name {
			case "functionDeclarations":
				var decls []json.RawMessage
				if first(f.raw) != '[' || json.Unmarshal(f.raw, &decls) != nil {
					return 0, "", fmt.Errorf("functionDeclarations must be a JSON array")
				}
				for _, d := range decls {
					df, err := geminiFields(d)
					if err != nil {
						return 0, "", fmt.Errorf("a function declaration cannot be read: %w", err)
					}
					for k, v := range df {
						switch k {
						case "parameters", "parametersJsonSchema", "response", "responseJsonSchema":
						default:
							if aboutModel(k) || settingPicksModel(v.raw) {
								picks = "a tool with its own model"
							}
						}
					}
				}
			case "googleSearch", "googleSearchRetrieval":
				if searches == 0 {
					searches = geminiSearchHold
				}
				if settingPicksModel(f.raw) {
					picks = "a tool with its own model"
				}
			default:
				return 0, "", fmt.Errorf("tool %q is not supported because its cost cannot be bounded", name)
			}
		}
	}
	return searches, picks, nil
}

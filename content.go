package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// imageTokens is held for an image the body only links to. It is above what the makers count for their
// largest images.
const imageTokens = 5_000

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

// linked returns the tokens to hold for images the content links to. It refuses anything else that the
// body names and does not hold, such as a file or an earlier answer, because nothing here says how long
// it is. It looks only where the formats put content, so the arguments of a tool may have any names.
func linked(raw json.RawMessage) (int64, error) {
	switch first(raw) {
	case '[':
		var parts []json.RawMessage
		if err := json.Unmarshal(raw, &parts); err != nil {
			return 0, err
		}
		var sum int64
		for _, p := range parts {
			n, err := linked(p)
			if err != nil {
				return 0, err
			}
			sum += n
		}
		return sum, nil
	case '{':
		return linkedPart(raw)
	}
	return 0, nil // text
}

func linkedPart(raw json.RawMessage) (int64, error) {
	b, err := topFields(raw)
	if err != nil {
		return 0, fmt.Errorf("a piece of the content cannot be read: %w", err)
	}
	has := func(name string) bool { f, ok := b[name]; return ok && first(f.raw) != 'n' && string(f.raw) != `""` }
	kind := text(b["type"].raw)
	image := kind == "image" || kind == "input_image" || kind == "image_url"
	link := has("file_id") || has("file_url") || has("video_url")

	if has("image_url") {
		u := b["image_url"].raw
		if first(u) == '{' {
			inner, err := topFields(u)
			if err != nil {
				return 0, err
			}
			u = inner["url"].raw
		}
		link = link || !strings.HasPrefix(text(u), "data:")
	}
	sum := int64(0)
	if has("source") && first(b["source"].raw) == '{' {
		src, err := topFields(b["source"].raw)
		if err != nil {
			return 0, err
		}
		switch text(src["type"].raw) {
		case "base64", "text":
		case "content":
			if sum, err = linked(src["content"].raw); err != nil {
				return 0, err
			}
		default:
			link = true
		}
	}
	files := []map[string]field{b}
	if has("file") && first(b["file"].raw) == '{' {
		inner, err := topFields(b["file"].raw)
		if err != nil {
			return 0, err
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
		return 0, fmt.Errorf("the content links to something whose length cannot be counted; put it in the body")
	}
	if link {
		sum += imageTokens
	}
	for _, name := range []string{"content", "output"} {
		n, err := linked(b[name].raw)
		if err != nil {
			return 0, err
		}
		sum += n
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
	if toolsPickModel(fields["tools"].raw) || messagesPickModel(fields["messages"].raw) {
		return "a tool with its own model"
	}
	return ""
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
	case kind == "web_search" || strings.HasPrefix(kind, "web_search_"):
		f, ok := fields["max_uses"]
		if !ok || string(bytes.TrimSpace(f.raw)) == "null" {
			return 0, fmt.Errorf("tool %q requires max_uses so its fee can be held before the call", kind)
		}
		n, ok := f.count()
		if !ok || n < 1 || n > 1000 {
			return 0, fmt.Errorf("tool %q max_uses must be a whole number from 1 to 1000", kind)
		}
		return n, nil
	default:
		return 0, fmt.Errorf("tool type %q is not supported on this backend because its cost cannot be bounded", kind)
	}
}

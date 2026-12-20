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
	if toolsPickModel(fields["tools"].raw) {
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

// anthropicTools checks every tool in an Anthropic request against the tools whose fees are known:
// zero-fee client and server tools are allowed, web_search requires max_uses so its fee can be held
// before the call, and any other tool type (such as code_execution) is refused.
func anthropicTools(raw json.RawMessage) (int64, error) {
	if len(raw) == 0 || string(bytes.TrimSpace(raw)) == "null" {
		return 0, nil
	}
	var tools []json.RawMessage
	if first(raw) != '[' || json.Unmarshal(raw, &tools) != nil {
		return 0, fmt.Errorf("tools must be a JSON array")
	}
	var searches int64
	for _, t := range tools {
		fields, err := topFields(t)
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
		case kind == "namespace":
			n, err := anthropicTools(fields["tools"].raw)
			if err != nil {
				return 0, err
			}
			searches += n
		case strings.HasPrefix(kind, "bash_"),
			strings.HasPrefix(kind, "text_editor_"),
			strings.HasPrefix(kind, "computer_"),
			strings.HasPrefix(kind, "browser_toolset_"),
			strings.HasPrefix(kind, "memory_"),
			strings.HasPrefix(kind, "tool_search_tool_"),
			strings.HasPrefix(kind, "web_fetch_"),
			strings.HasPrefix(kind, "wait_"):
		case kind == "web_search" || strings.HasPrefix(kind, "web_search_"):
			f, ok := fields["max_uses"]
			if !ok || string(f.raw) == "null" {
				return 0, fmt.Errorf("tool %q requires max_uses so its fee can be held before the call", kind)
			}
			n, ok := f.count()
			if !ok || n < 1 || n > 1000 {
				return 0, fmt.Errorf("tool %q max_uses must be a whole number from 1 to 1000", kind)
			}
			searches += n
		default:
			return 0, fmt.Errorf("tool type %q is not supported because its fee cannot be counted", kind)
		}
	}
	return searches, nil
}

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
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
	file := b
	if has("file") && first(b["file"].raw) == '{' {
		if file, err = topFields(b["file"].raw); err != nil {
			return 0, err
		}
		_, stored := file["file_id"]
		link = link || stored
	}
	// The data of a file can be given as an address. Base64 has no colon.
	if d := text(file["file_data"].raw); strings.Contains(d, ":") && !strings.HasPrefix(d, "data:") {
		link = true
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
	var tools any
	json.Unmarshal(fields["tools"].raw, &tools)
	if namesModel(tools) {
		return "a tool with its own model"
	}
	return ""
}

// namesModel looks for a setting called model at any depth. The caller's own functions are left out:
// what they describe is arguments, which may have any names.
func namesModel(v any) bool {
	switch v := v.(type) {
	case []any:
		for _, x := range v {
			if namesModel(x) {
				return true
			}
		}
	case map[string]any:
		kind, _ := v["type"].(string)
		if kind == "" || kind == "function" || kind == "custom" {
			// Anthropic's functions have no type. Nothing else without one is a tool.
			if _, ok := v["name"]; ok {
				return false
			}
			if _, ok := v["function"]; ok {
				return false
			}
		}
		for name, x := range v {
			if strings.EqualFold(name, "model") || strings.EqualFold(name, "models") || namesModel(x) {
				return true
			}
		}
	}
	return false
}

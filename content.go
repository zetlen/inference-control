package main

import (
	"encoding/json"
	"fmt"
	"strings"
)

// imageTokens is held for an image the body only links to. It is above what the makers count for their
// largest images.
const imageTokens = 5_000

// block is the part of a message, or of a piece of its content, that says what else it brings in.
type block struct {
	Type     string          `json:"type"`
	Content  json.RawMessage `json:"content"`
	Output   json.RawMessage `json:"output"`
	FileID   string          `json:"file_id"`
	FileURL  string          `json:"file_url"`
	ImageURL json.RawMessage `json:"image_url"`
	File     *block          `json:"file"`
	Source   *struct {
		Type string `json:"type"`
	} `json:"source"`
}

// linked returns the tokens to hold for images the content links to. It refuses a linked file: it can
// be hundreds of pages, and nothing here says how many. It looks only where the formats put content, so
// the arguments of a tool may have any names.
func linked(raw json.RawMessage) (int64, error) {
	var blocks []json.RawMessage
	if json.Unmarshal(raw, &blocks) != nil {
		return 0, nil // plain text
	}
	var sum int64
	for _, r := range blocks {
		var b block
		if err := json.Unmarshal(r, &b); err != nil {
			var text string
			if json.Unmarshal(r, &text) == nil {
				continue
			}
			return 0, fmt.Errorf("a piece of the content is not in a known form: %w", err)
		}
		bySource := b.Source != nil && b.Source.Type != "base64" && b.Source.Type != "text" && b.Source.Type != "content"
		image := b.Type == "image" || b.Type == "input_image" || b.Type == "image_url"
		file := b.FileID != "" || b.FileURL != "" || bySource || (b.File != nil && b.File.FileID != "")
		switch {
		case image && (file || strings.Contains(string(b.ImageURL), "http")):
			sum += imageTokens
		case file:
			return 0, fmt.Errorf("linked files are not supported, because their length cannot be counted; put the file in the body")
		}
		for _, inner := range []json.RawMessage{b.Content, b.Output} {
			n, err := linked(inner)
			if err != nil {
				return 0, err
			}
			sum += n
		}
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
	var tools []map[string]json.RawMessage
	json.Unmarshal(fields["tools"].raw, &tools)
	for _, t := range tools {
		for name := range t {
			if strings.EqualFold(name, "model") {
				return "a tool with its own model"
			}
		}
	}
	return ""
}

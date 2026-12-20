package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
)

// field is a top-level value of a request, and where it sits in the body.
type field struct {
	raw        json.RawMessage
	start, end int
}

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
	body      []byte
	model     string
	modelAt   field
	maxOutput int64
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
	fields, err := topFields(body)
	if err != nil {
		return request{}, err
	}
	r := request{body: body, modelAt: fields["model"], maxOutput: defaultMaxOutput}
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
	}
	if f, ok := fields["n"]; ok && string(f.raw) != "null" {
		n, ok := f.count()
		if !ok || n < 1 || n > 128 {
			return request{}, fmt.Errorf("n is not a whole number from 1 to 128")
		}
		r.maxOutput *= n
	}
	return r, nil
}

// most is the most the call can use. A token is at least about three bytes of JSON in ordinary text.
// ponytail: bytes/3 over-counts images and under-counts dense scripts; use each maker's counter if that matters.
func (r request) most() usage {
	return usage{Input: int64(len(r.body))/3 + 1, Output: r.maxOutput}
}

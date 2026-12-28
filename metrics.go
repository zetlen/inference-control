package main

import (
	"bytes"
	"cmp"
	"net/http"
	"slices"
	"strconv"
	"strings"
)

const prometheusContentType = "text/plain; version=0.0.4; charset=utf-8"

var promLabelEscaper = strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)

type refusalKey struct {
	key    string
	reason string
}

func refusalReason(kind string) string {
	switch kind {
	case "billing_error":
		return "budget"
	case "rate_limit_error":
		return "rate_limit"
	case "authentication_error":
		return "auth"
	case "permission_error":
		return "permission"
	case "invalid_request_error":
		return "invalid_request"
	case "not_found_error":
		return "not_found"
	case "overloaded_error":
		return "overloaded"
	default:
		return "backend_error"
	}
}

func (s *server) recordRefusal(keyName, kind string) {
	rk := refusalKey{key: keyName, reason: refusalReason(kind)}
	s.mu.Lock()
	s.refusals[rk]++
	s.mu.Unlock()
}

func writePromHeader(b *bytes.Buffer, name, kind, help string) {
	b.WriteString("# HELP ")
	b.WriteString(name)
	b.WriteByte(' ')
	b.WriteString(help)
	b.WriteByte('\n')
	b.WriteString("# TYPE ")
	b.WriteString(name)
	b.WriteByte(' ')
	b.WriteString(kind)
	b.WriteByte('\n')
}

func writePromSample(b *bytes.Buffer, name, value string, labels ...string) {
	b.WriteString(name)
	if len(labels) > 0 {
		b.WriteByte('{')
		for i := 0; i < len(labels); i += 2 {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(labels[i])
			b.WriteString(`="`)
			b.WriteString(promLabelEscaper.Replace(labels[i+1]))
			b.WriteByte('"')
		}
		b.WriteByte('}')
	}
	b.WriteByte(' ')
	b.WriteString(value)
	b.WriteByte('\n')
}

func (s *server) serveMetrics(w http.ResponseWriter, r *http.Request) {
	if !s.isAdmin(r) {
		s.writeRefusal(w, refusal{401, "authentication_error", "Send the administrator's token as \"Authorization: Bearer TOKEN\"."})
		return
	}
	callRows, err := s.store.callMetrics(r.Context())
	if err != nil {
		s.writeRefusal(w, err)
		return
	}
	backends, err := s.store.backends(r.Context())
	if err != nil {
		s.writeRefusal(w, err)
		return
	}

	type callCountKey struct{ backend, format, key, status string }
	type tokenKey struct{ backend, format, key string }
	type tokenSums struct{ input, cacheRead, cacheWrite, cacheWrite1h, output int64 }
	type costKey struct{ backend, format, key, estimated string }

	callCounts := make(map[callCountKey]int64, len(callRows))
	tokens := make(map[tokenKey]tokenSums)
	costs := make(map[costKey]int64)
	for _, row := range callRows {
		callCounts[callCountKey{row.Backend, row.Format, row.Key, strconv.Itoa(row.Status)}] += row.Calls

		tk := tokenKey{row.Backend, row.Format, row.Key}
		ts := tokens[tk]
		ts.input += row.Input
		ts.cacheRead += row.CacheRead
		ts.cacheWrite += row.CacheWrite
		ts.cacheWrite1h += row.CacheWrite1h
		ts.output += row.Output
		tokens[tk] = ts

		ck := costKey{row.Backend, row.Format, row.Key, strconv.FormatBool(isEstimate(row.CostSource))}
		costs[ck] += row.CostNano
	}

	s.mu.Lock()
	refusalList := make([]struct {
		refusalKey
		count int64
	}, 0, len(s.refusals))
	for k, n := range s.refusals {
		refusalList = append(refusalList, struct {
			refusalKey
			count int64
		}{k, n})
	}
	s.mu.Unlock()

	callKeys := make([]callCountKey, 0, len(callCounts))
	for k := range callCounts {
		callKeys = append(callKeys, k)
	}
	slices.SortFunc(callKeys, func(a, b callCountKey) int {
		return cmp.Or(
			cmp.Compare(a.backend, b.backend),
			cmp.Compare(a.format, b.format),
			cmp.Compare(a.key, b.key),
			cmp.Compare(a.status, b.status),
		)
	})

	tokenKeys := make([]tokenKey, 0, len(tokens))
	for k := range tokens {
		tokenKeys = append(tokenKeys, k)
	}
	slices.SortFunc(tokenKeys, func(a, b tokenKey) int {
		return cmp.Or(
			cmp.Compare(a.backend, b.backend),
			cmp.Compare(a.format, b.format),
			cmp.Compare(a.key, b.key),
		)
	})

	costKeys := make([]costKey, 0, len(costs))
	for k := range costs {
		costKeys = append(costKeys, k)
	}
	slices.SortFunc(costKeys, func(a, b costKey) int {
		return cmp.Or(
			cmp.Compare(a.backend, b.backend),
			cmp.Compare(a.format, b.format),
			cmp.Compare(a.key, b.key),
			cmp.Compare(a.estimated, b.estimated),
		)
	})

	slices.SortFunc(refusalList, func(a, b struct {
		refusalKey
		count int64
	}) int {
		return cmp.Or(cmp.Compare(a.key, b.key), cmp.Compare(a.reason, b.reason))
	})

	slices.SortFunc(backends, func(a, b backend) int {
		return cmp.Compare(a.Name, b.Name)
	})

	var buf bytes.Buffer

	writePromHeader(&buf, "inference_control_calls_total", "counter", "Total recorded calls.")
	for _, k := range callKeys {
		writePromSample(&buf, "inference_control_calls_total", strconv.FormatInt(callCounts[k], 10),
			"backend", k.backend, "format", k.format, "key", k.key, "status", k.status)
	}

	writePromHeader(&buf, "inference_control_tokens_total", "counter", "Total tokens across recorded calls.")
	for _, k := range tokenKeys {
		ts := tokens[k]
		for _, kind := range []struct {
			name string
			val  int64
		}{
			{"cache_read", ts.cacheRead},
			{"cache_write", ts.cacheWrite},
			{"cache_write_1h", ts.cacheWrite1h},
			{"input", ts.input},
			{"output", ts.output},
		} {
			writePromSample(&buf, "inference_control_tokens_total", strconv.FormatInt(kind.val, 10),
				"backend", k.backend, "format", k.format, "key", k.key, "kind", kind.name)
		}
	}

	writePromHeader(&buf, "inference_control_cost_usd_total", "counter", "Total cost in USD across recorded calls.")
	for _, k := range costKeys {
		writePromSample(&buf, "inference_control_cost_usd_total", usd(costs[k]).String(),
			"backend", k.backend, "format", k.format, "key", k.key, "estimated", k.estimated)
	}

	writePromHeader(&buf, "inference_control_refusals_total", "counter", "Total gateway refusals.")
	for _, r := range refusalList {
		writePromSample(&buf, "inference_control_refusals_total", strconv.FormatInt(r.count, 10),
			"key", r.key, "reason", r.reason)
	}

	writePromHeader(&buf, "inference_control_backend_check_ok", "gauge", "Whether the latest backend check succeeded (1) or failed (0).")
	for _, b := range backends {
		ok := "1"
		if b.CheckError != "" {
			ok = "0"
		}
		writePromSample(&buf, "inference_control_backend_check_ok", ok, "backend", b.Name)
	}

	writePromHeader(&buf, "inference_control_backend_check_timestamp_seconds", "gauge", "Unix timestamp of the latest backend check in seconds.")
	for _, b := range backends {
		writePromSample(&buf, "inference_control_backend_check_timestamp_seconds", strconv.FormatInt(b.CheckedAt.Unix(), 10), "backend", b.Name)
	}

	w.Header().Set("Content-Type", prometheusContentType)
	w.Write(buf.Bytes())
}

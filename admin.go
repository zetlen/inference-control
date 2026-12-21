package main

import (
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

func contains(l []string, v string) bool { return slices.Contains(l, v) }

func bad(format string, a ...any) error {
	return refusal{400, "invalid_request_error", fmt.Sprintf(format, a...)}
}

var missing = refusal{404, "not_found_error", "There is no such thing here."}

func (s *server) isAdmin(r *http.Request) bool {
	got, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	return ok && subtle.ConstantTimeCompare(hashOf(got), hashOf(s.adminToken)) == 1
}

// adminRoutes are the calls that control the gateway. Each needs the administrator's token.
func (s *server) adminRoutes(mux *http.ServeMux) {
	route := func(pattern string, h func(r *http.Request) (int, any, error)) {
		mux.HandleFunc(pattern, func(w http.ResponseWriter, r *http.Request) {
			if !s.isAdmin(r) {
				s.writeRefusal(w, refusal{401, "authentication_error", "Send the administrator's token as \"Authorization: Bearer TOKEN\"."})
				return
			}
			r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
			status, v, err := h(r)
			if err != nil {
				s.writeRefusal(w, err)
				return
			}
			writeJSON(w, status, v)
		})
	}
	route("GET /api/backends", func(r *http.Request) (int, any, error) {
		b, err := s.store.backends(r.Context())
		return 200, map[string]any{"backends": b}, err
	})
	route("PUT /api/backends/{name}", s.putBackend)
	route("DELETE /api/backends/{name}", func(r *http.Request) (int, any, error) {
		name := r.PathValue("name")
		ok, err := s.store.deleteBackend(r.Context(), name)
		if err == nil && ok {
			s.mu.Lock()
			delete(s.lists, name)
			delete(s.cooldowns, name)
			s.mu.Unlock()
		}
		return found(ok, err)
	})
	route("GET /api/keys", func(r *http.Request) (int, any, error) {
		k, err := s.store.keys(r.Context())
		return 200, map[string]any{"keys": k}, err
	})
	route("POST /api/keys", s.postKey)
	route("PUT /api/keys/{id}/limits", func(r *http.Request) (int, any, error) {
		var l []limit
		if err := readJSON(r, &l); err != nil {
			return 0, nil, err
		}
		if err := checkLimits(l); err != nil {
			return 0, nil, err
		}
		id, _ := strconv.ParseInt(r.PathValue("id"), 10, 64)
		return found(s.store.setLimits(r.Context(), id, l))
	})
	route("PUT /api/keys/{id}/restrictions", func(r *http.Request) (int, any, error) {
		var in restrictions
		if err := readJSON(r, &in); err != nil {
			return 0, nil, err
		}
		if err := in.valid(); err != nil {
			return 0, nil, err
		}
		id, _ := strconv.ParseInt(r.PathValue("id"), 10, 64)
		return found(s.store.setRestrictions(r.Context(), id, in))
	})
	// A revoked key stays, because its calls name it.
	route("DELETE /api/keys/{id}", func(r *http.Request) (int, any, error) {
		id, _ := strconv.ParseInt(r.PathValue("id"), 10, 64)
		return found(s.store.revoke(r.Context(), id, s.now()))
	})
	route("GET /api/calls", func(r *http.Request) (int, any, error) {
		num := func(name string) int64 { n, _ := strconv.ParseInt(r.URL.Query().Get(name), 10, 64); return n }
		before, n := parseCallsPagination(r)
		c, err := s.store.calls(r.Context(), num("key_id"), before, n)
		return 200, map[string]any{"calls": c}, err
	})
	route("GET /api/fallbacks", func(r *http.Request) (int, any, error) {
		chains, err := s.store.fallbacks(r.Context())
		return 200, map[string]any{"fallbacks": chains}, err
	})
	route("PUT /api/fallbacks", s.putFallbacks)
}

func found(ok bool, err error) (int, any, error) {
	if err == nil && !ok {
		err = missing
	}
	return 200, map[string]bool{"ok": true}, err
}

func readJSON(r *http.Request, v any) error {
	d := json.NewDecoder(r.Body)
	// A misspelt limit must not mint a key without it.
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return bad("Cannot read the body: %v", err)
	}
	return nil
}

func checkLimits(limits []limit) error {
	if !slices.ContainsFunc(limits, limit.isBudget) {
		return bad("A key needs a limit in usd or tokens for an hour, day, month or total. A limit on calls or for a minute does not bound what it spends.")
	}
	for _, l := range limits {
		if !contains([]string{"minute", "hour", "day", "month", "total"}, l.Period) {
			return bad("%q is not a period. Use minute, hour, day, month or total.", l.Period)
		}
		if l.USD == nil && l.Tokens == nil && l.Calls == nil {
			return bad("The %s limit has no amount. Set usd, tokens or calls.", l.Period)
		}
		if (l.Tokens != nil && *l.Tokens < 0) || (l.Calls != nil && *l.Calls < 0) {
			return bad("A limit cannot be below zero.")
		}
	}
	return nil
}

func (s *server) postKey(r *http.Request) (int, any, error) {
	var in struct {
		Name               string       `json:"name"`
		Limits             []limit      `json:"limits"`
		Backends           []string     `json:"backends"`
		Models             []string     `json:"models"`
		ExpiresAt          *time.Time   `json:"expires_at"`
		AllowModelFallback *bool        `json:"allow_model_fallback"`
		AllowPaidFallback  bool         `json:"allow_paid_fallback"`
		Restrictions       restrictions `json:"restrictions"`
	}
	if err := readJSON(r, &in); err != nil {
		return 0, nil, err
	}
	if in.Name == "" {
		return 0, nil, bad("A key needs a name.")
	}
	if err := checkLimits(in.Limits); err != nil {
		return 0, nil, err
	}
	if err := in.Restrictions.valid(); err != nil {
		return 0, nil, err
	}
	if in.ExpiresAt != nil && !in.ExpiresAt.After(s.now()) {
		return 0, nil, bad("The key would already have expired.")
	}
	have, err := s.store.backends(r.Context())
	if err != nil {
		return 0, nil, err
	}
	for _, n := range in.Backends {
		if !slices.ContainsFunc(have, func(b backend) bool { return b.Name == n }) {
			return 0, nil, bad("There is no backend %q.", n)
		}
	}
	for _, m := range in.Models {
		if _, err := path.Match(m, ""); err != nil || m == "" {
			return 0, nil, bad("%q is not a model or a pattern such as claude-*.", m)
		}
	}
	allowModel := true
	if in.AllowModelFallback != nil {
		allowModel = *in.AllowModelFallback
	}
	k, secret, err := s.store.mint(r.Context(), key{
		Name:               in.Name,
		Limits:             in.Limits,
		Backends:           append([]string{}, in.Backends...),
		Models:             append([]string{}, in.Models...),
		CreatedAt:          s.now(),
		ExpiresAt:          in.ExpiresAt,
		AllowModelFallback: allowModel,
		AllowPaidFallback:  in.AllowPaidFallback,
		Restrictions:       in.Restrictions,
	})
	return 201, struct {
		key
		Secret string `json:"secret"`
	}{k, secret}, err
}

func validFallbackModelOrRef(s string) bool {
	if s == "" || strings.ContainsAny(s, " \t\r\n*") {
		return false
	}
	if strings.Count(s, "/") > 1 {
		return false
	}
	if first, rest, ok := strings.Cut(s, "/"); ok {
		return first != "" && rest != ""
	}
	return true
}

func (s *server) putFallbacks(r *http.Request) (int, any, error) {
	var in struct {
		Fallbacks map[string][]string `json:"fallbacks"`
	}
	if err := readJSON(r, &in); err != nil {
		return 0, nil, err
	}
	if in.Fallbacks == nil {
		return 0, nil, bad("fallbacks must be a JSON object.")
	}
	have, err := s.store.backends(r.Context())
	if err != nil {
		return 0, nil, err
	}
	for match, targets := range in.Fallbacks {
		if match == "" || strings.TrimSpace(match) != match || strings.ContainsAny(match, " \t\r\n") {
			return 0, nil, bad("%q is not a valid fallback match pattern.", match)
		}
		switch {
		case match == "default":
		case strings.HasSuffix(match, "/*"):
			bname := strings.TrimSuffix(match, "/*")
			if !backendName.MatchString(bname) {
				return 0, nil, bad("%q is not a valid backend wildcard pattern.", match)
			}
			if !slices.ContainsFunc(have, func(b backend) bool { return b.Name == bname }) {
				return 0, nil, bad("There is no backend %q.", bname)
			}
		case validFallbackModelOrRef(match):
		default:
			return 0, nil, bad("%q is not a valid fallback match pattern.", match)
		}
		if len(targets) == 0 {
			return 0, nil, bad("Fallback chain %q needs at least one target.", match)
		}
		seen := make(map[string]bool, len(targets))
		for _, target := range targets {
			if !validFallbackModelOrRef(target) {
				return 0, nil, bad("%q is not a valid fallback target.", target)
			}
			if seen[target] {
				return 0, nil, bad("Fallback chain %q lists %q more than once.", match, target)
			}
			seen[target] = true
		}
	}
	if err := s.store.setFallbacks(r.Context(), in.Fallbacks); err != nil {
		return 0, nil, err
	}
	return 200, map[string]any{"fallbacks": in.Fallbacks}, nil
}

var backendName = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)

func (s *server) putBackend(r *http.Request) (int, any, error) {
	b := backend{Auth: "bearer", Prices: map[string]price{}, CheckModels: map[string]string{}}
	if err := readJSON(r, &b); err != nil {
		return 0, nil, err
	}
	b.Name = r.PathValue("name")
	b.BaseURL = strings.TrimRight(b.BaseURL, "/")
	u, err := url.Parse(b.BaseURL)
	switch {
	case !backendName.MatchString(b.Name):
		return 0, nil, bad("A backend's name has lowercase letters, digits and hyphens.")
	case err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil:
		return 0, nil, bad("base_url is not an http or https address.")
	case !contains([]string{"bearer", "x-api-key", "x-goog-api-key", "none"}, b.Auth):
		return 0, nil, bad("auth is bearer, x-api-key, x-goog-api-key or none.")
	case b.Estimate == nil:
		return 0, nil, bad("A backend needs an estimate, for models with no price of their own. It can be zero.")
	case len(b.Formats) == 0:
		return 0, nil, bad("A backend needs at least one format.")
	}
	for i, f := range b.Formats {
		if !contains([]string{formatAnthropic, formatResponses, formatChat, formatEmbeddings, formatGemini}, f) {
			return 0, nil, bad("%q is not a format. Use anthropic, responses, chat, embeddings or gemini.", f)
		}
		if slices.Index(b.Formats, f) != i {
			return 0, nil, bad("%q is listed twice in formats.", f)
		}
		if strings.TrimSpace(b.CheckModels[f]) == "" {
			return 0, nil, bad("check_models needs a model for %s.", f)
		}
	}
	for f := range b.CheckModels {
		if !contains(b.Formats, f) {
			return 0, nil, bad("check_models names %q, which is not in formats.", f)
		}
	}
	if err := s.authorize(http.Header{}, b); err != nil {
		return 0, nil, bad("%v.", err)
	}
	models, err := s.listModels(r.Context(), b)
	if err != nil {
		return 0, nil, bad("Cannot read the backend's models: %v", err)
	}
	if err := s.checkBackend(r.Context(), b, models); err != nil {
		return 0, nil, bad("Backend check failed: %s.", strings.TrimSuffix(err.Error(), "."))
	}
	b.CheckedAt = s.now()
	b.CheckError = ""
	if err := s.store.putBackend(r.Context(), b); err != nil {
		return 0, nil, err
	}
	s.mu.Lock()
	s.lists[b.Name] = modelList{models: models, at: s.now()}
	delete(s.cooldowns, b.Name)
	s.mu.Unlock()
	return 200, b, nil
}

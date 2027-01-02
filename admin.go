package main

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgconn"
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
			if text, ok := v.(kdlText); ok {
				w.Header().Set("Content-Type", "text/plain; charset=utf-8")
				io.WriteString(w, string(text))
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
	route("PUT /api/keys/{id}/rules", func(r *http.Request) (int, any, error) {
		var name *string
		if err := readJSON(r, &name); err != nil {
			return 0, nil, err
		}
		id, _ := strconv.ParseInt(r.PathValue("id"), 10, 64)
		ok, err := s.store.setKeyRules(r.Context(), id, name)
		return found(ok, noSuchRules(err, name))
	})
	route("GET /api/keys/{id}/usage", s.keyUsage)
	route("POST /api/keys/{id}/reset", func(r *http.Request) (int, any, error) {
		id, _ := strconv.ParseInt(r.PathValue("id"), 10, 64)
		ok, err := s.store.reset(r.Context(), id, s.now())
		if err != nil || !ok {
			return found(ok, err)
		}
		return s.keyUsage(r)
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
	route("GET /api/rules", func(r *http.Request) (int, any, error) {
		text, err := s.store.rulesText(r.Context())
		return 200, kdlText(text), err
	})
	route("PUT /api/rules", s.putRules)
	route("DELETE /api/rules", func(r *http.Request) (int, any, error) {
		return found(true, s.store.setRules(r.Context(), "", rules{Fallbacks: map[string][]string{}}))
	})
}

// keyUsage is what GET /v1/key tells the key's caller, for the administrator.
func (s *server) keyUsage(r *http.Request) (int, any, error) {
	id, _ := strconv.ParseInt(r.PathValue("id"), 10, 64)
	k, err := s.store.keyByID(r.Context(), id)
	if notFound(err) {
		return 0, nil, missing
	}
	if err != nil {
		return 0, nil, err
	}
	status, err := s.store.keyStatus(r.Context(), k, s.now())
	return 200, status, err
}

// kdlText is an answer that is sent as it is, and not as JSON.
type kdlText string

// noSuchRules explains why a key cannot refer to a set of rules that does not exist.
func noSuchRules(err error, name *string) error {
	var pg *pgconn.PgError
	if name != nil && errors.As(err, &pg) && pg.Code == "23503" { // a foreign key with nothing to refer to
		return bad("There are no rules %q.", *name)
	}
	return err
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

type createKeyRequest struct {
	Name               string     `json:"name"`
	Limits             []limit    `json:"limits"`
	Backends           []string   `json:"backends"`
	Models             []string   `json:"models"`
	ExpiresAt          *time.Time `json:"expires_at"`
	AllowModelFallback *bool      `json:"allow_model_fallback"`
	AllowPaidFallback  bool       `json:"allow_paid_fallback"`
	Rules              *string    `json:"rules"`
}

type createdKey struct {
	key
	Secret string `json:"secret"`
}

func (s *server) postKey(r *http.Request) (int, any, error) {
	var in createKeyRequest
	if err := readJSON(r, &in); err != nil {
		return 0, nil, err
	}
	if in.Name == "" {
		return 0, nil, bad("A key needs a name.")
	}
	if err := checkLimits(in.Limits); err != nil {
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
		Rules:              in.Rules,
	})
	return 201, createdKey{k, secret}, noSuchRules(err, in.Rules)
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

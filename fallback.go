package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"hash"
	"io"
	"slices"
	"strconv"
	"strings"
	"time"
)

const (
	backendCooldown    = 30 * time.Second
	maxRetryAfter      = 5 * time.Minute
	affinityTTL        = time.Hour
	maxAffinityEntries = 10_000
	maxErrorBody       = 1 << 20 // how much of an error is kept, to count its use and to pass it on
)

type affinityEntry struct {
	backend   string
	model     string
	expiresAt time.Time
}

func (s *server) markCooldown(backendName, retryAfterHeader string) {
	d := backendCooldown
	if secs, err := strconv.Atoi(strings.TrimSpace(retryAfterHeader)); err == nil && secs > 0 {
		d = min(max(time.Duration(secs)*time.Second, backendCooldown), maxRetryAfter)
	}
	until := s.now().Add(d)
	s.mu.Lock()
	s.cooldowns[backendName] = until
	s.mu.Unlock()
}

func (s *server) clearCooldown(backendName string) {
	s.mu.Lock()
	delete(s.cooldowns, backendName)
	s.mu.Unlock()
}

func (s *server) isCooledDown(backendName string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	until, ok := s.cooldowns[backendName]
	if !ok {
		return false
	}
	if !s.now().Before(until) {
		delete(s.cooldowns, backendName)
		return false
	}
	return true
}

func (s *server) getAffinity(convKey [32]byte) (affinityEntry, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.affinity[convKey]
	if !ok {
		return affinityEntry{}, false
	}
	if !s.now().Before(entry.expiresAt) {
		delete(s.affinity, convKey)
		return affinityEntry{}, false
	}
	return entry, true
}

func (s *server) setAffinity(convKey [32]byte, backendName, model string) {
	now := s.now()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.affinity[convKey] = affinityEntry{
		backend:   backendName,
		model:     model,
		expiresAt: now.Add(affinityTTL),
	}
	if len(s.affinity) <= maxAffinityEntries {
		return
	}
	for k, e := range s.affinity {
		if !now.Before(e.expiresAt) {
			delete(s.affinity, k)
		}
	}
	for len(s.affinity) > maxAffinityEntries {
		var oldestKey [32]byte
		var oldestTime time.Time
		first := true
		for k, e := range s.affinity {
			if first || e.expiresAt.Before(oldestTime) {
				oldestKey, oldestTime, first = k, e.expiresAt, false
			}
		}
		delete(s.affinity, oldestKey)
	}
}

func writeHashPart(h hash.Hash, b []byte) {
	var lenBuf [8]byte
	binary.BigEndian.PutUint64(lenBuf[:], uint64(len(b)))
	h.Write(lenBuf[:])
	h.Write(b)
}

// hashPart hashes a part of a conversation without its spaces and without every cache_control. A caller moves its
// marker to the newest message on each turn, and the turns must still hash the same. It reads the part one token at
// a time, because a part can be most of a body of 64 MiB.
func hashPart(part []byte) [32]byte {
	h := sha256.New()
	dec := jsonIn(part)
	for {
		switch k := dec.PeekKind(); k {
		case '{', '}', '[', ']':
			dec.ReadToken()
			h.Write([]byte{byte(k)})
		case jsontext.KindInvalid:
			if _, err := dec.ReadToken(); err != io.EOF {
				return sha256.Sum256(part) // it is not JSON, such as a prompt_cache_key
			}
			return [32]byte(h.Sum(nil))
		default:
			v, err := dec.ReadValue()
			if err != nil {
				return sha256.Sum256(part)
			}
			in, read := dec.StackIndex(dec.StackDepth())
			if isName := in == '{' && read%2 == 1; isName && string(v) == `"cache_control"` {
				dec.SkipValue()
				continue
			}
			h.Write(v)
			h.Write([]byte{'\n'}) // JSON has no bare newline inside a value, so this ends one
		}
	}
}

func isSystemOrDeveloper(raw json.RawMessage) bool {
	var m struct {
		Role string `json:"role"`
	}
	if json.Unmarshal(raw, &m) != nil {
		return false
	}
	return m.Role == "system" || m.Role == "developer"
}

func leadingPrefixMessages(raw json.RawMessage, skipLeadingSystem bool) (prefix [][]byte, ok bool, isContinuation bool) {
	turns, err := items(raw)
	if err != nil || len(turns) == 0 {
		return nil, false, false
	}
	if !skipLeadingSystem {
		return [][]byte{turns[0]}, true, len(turns) > 1
	}
	var out [][]byte
	collected := false
	nonSys := 0
	for _, item := range turns {
		if !collected {
			out = append(out, item)
		}
		if !isSystemOrDeveloper(item) {
			nonSys++
			collected = true
		}
	}
	if !collected {
		return [][]byte{turns[0]}, true, false
	}
	return out, true, nonSys > 1
}

// conversationKey computes a privacy-preserving SHA-256 hash of a conversation's stable prefix so
// multi-turn calls stay on the backend that answered earlier turns without storing prompt text.
// hasConv reports whether a prefix could be extracted (for recording affinity), and isContinuation
// reports whether this call should consult existing affinity (multi-turn calls or explicit
// prompt_cache_key).
func conversationKey(keyID int64, format, asked string, fields map[string]field) (sum [32]byte, hasConv bool, isContinuation bool) {
	if format == formatEmbeddings {
		return [32]byte{}, false, false
	}
	var parts [][]byte
	switch format {
	case formatAnthropic:
		if f, ok := fields["system"]; ok && !isNullRaw(f.raw) {
			parts = append(parts, f.raw)
		}
		msgs, ok, cont := leadingPrefixMessages(fields["messages"].raw, false)
		if !ok {
			return [32]byte{}, false, false
		}
		parts = append(parts, msgs...)
		isContinuation = cont
	case formatChat:
		msgs, ok, cont := leadingPrefixMessages(fields["messages"].raw, true)
		if !ok {
			return [32]byte{}, false, false
		}
		parts = append(parts, msgs...)
		isContinuation = cont
	case formatResponses:
		if f, ok := fields["prompt_cache_key"]; ok && !isNullRaw(f.raw) {
			if pk := text(f.raw); pk != "" {
				parts = append(parts, []byte("pck:"+pk))
				isContinuation = true
				break
			}
		}
		if f, ok := fields["instructions"]; ok && !isNullRaw(f.raw) {
			parts = append(parts, f.raw)
		}
		in, ok := fields["input"]
		if !ok || isNullRaw(in.raw) {
			return [32]byte{}, false, false
		}
		if first(in.raw) == '[' {
			msgs, ok, cont := leadingPrefixMessages(in.raw, true)
			if !ok {
				return [32]byte{}, false, false
			}
			parts = append(parts, msgs...)
			isContinuation = cont
		} else {
			parts = append(parts, in.raw)
			isContinuation = false
		}
	case formatGemini:
		if f, ok := fields["systemInstruction"]; ok && !isNullRaw(f.raw) {
			parts = append(parts, f.raw)
		}
		msgs, ok, cont := leadingPrefixMessages(fields["contents"].raw, false)
		if !ok {
			return [32]byte{}, false, false
		}
		parts = append(parts, msgs...)
		isContinuation = cont
	default:
		return [32]byte{}, false, false
	}

	h := sha256.New()
	writeHashPart(h, []byte(strconv.FormatInt(keyID, 10)))
	writeHashPart(h, []byte(format))
	writeHashPart(h, []byte(asked))
	for _, p := range parts {
		part := hashPart(p)
		h.Write(part[:])
	}
	h.Sum(sum[:0])
	return sum, true, isContinuation
}

func isRetryableStatus(status int) bool {
	switch status {
	case 402, 408, 429, 500, 502, 503, 504, 529:
		return true
	default:
		return false
	}
}

// isOutOfCreditBody reports whether an error says that the backend's account has no credit left. An error can
// quote the request, so words in the middle of its message must not count: a caller could put the backend in a
// cooldown for every key with them.
func isOutOfCreditBody(body []byte) bool {
	var e struct {
		Error struct {
			Type    json.RawMessage `json:"type"`
			Code    json.RawMessage `json:"code"` // a number on some backends
			Message string          `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &e) != nil {
		return false
	}
	for _, kind := range []string{text(e.Error.Type), text(e.Error.Code)} {
		if kind == "insufficient_quota" || kind == "billing_hard_limit_reached" {
			return true
		}
	}
	// Anthropic gives this error the type of any other bad request.
	return strings.HasPrefix(strings.ToLower(e.Error.Message), "your credit balance is too low")
}

func splitBackendPrefix(all []backend, ref string) (backendName, model string, ok bool) {
	first, rest, hasSlash := strings.Cut(ref, "/")
	if !hasSlash {
		return "", ref, false
	}
	if slices.ContainsFunc(all, func(b backend) bool { return b.Name == first }) {
		return first, rest, true
	}
	return "", ref, false
}

func matchFallbackChain(chains map[string][]string, primaryBackend, primaryModel, askedModel string) []string {
	if len(chains) == 0 {
		return nil
	}
	// 1. Exact backend/model, then sameModel match on that backend.
	if primaryBackend != "" {
		exact := primaryBackend + "/" + primaryModel
		if targets, ok := chains[exact]; ok {
			return targets
		}
		if askedModel != "" {
			if targets, ok := chains[primaryBackend+"/"+askedModel]; ok {
				return targets
			}
		}
		var keys []string
		for k := range chains {
			if b, m, ok := strings.Cut(k, "/"); ok && b == primaryBackend && m != "*" {
				if sameModel(m, primaryModel) || (askedModel != "" && sameModel(m, askedModel)) {
					keys = append(keys, k)
				}
			}
		}
		if len(keys) > 0 {
			slices.Sort(keys)
			return chains[keys[0]]
		}
	}
	// 2. Unprefixed model key (exact then sameModel).
	if targets, ok := chains[primaryModel]; ok {
		return targets
	}
	if askedModel != "" {
		if targets, ok := chains[askedModel]; ok {
			return targets
		}
	}
	var modelKeys []string
	for k := range chains {
		if k == "default" || strings.Contains(k, "/") {
			continue
		}
		if sameModel(k, primaryModel) || (askedModel != "" && sameModel(k, askedModel)) {
			modelKeys = append(modelKeys, k)
		}
	}
	if len(modelKeys) > 0 {
		slices.Sort(modelKeys)
		return chains[modelKeys[0]]
	}
	// 3. backend/*
	if primaryBackend != "" {
		if targets, ok := chains[primaryBackend+"/*"]; ok {
			return targets
		}
	}
	// 4. default
	if targets, ok := chains["default"]; ok {
		return targets
	}
	return nil
}

func (s *server) resolveTarget(ctx context.Context, all []backend, k key, format, target, skipBackend string) (matches []route, unreachable []backend, permErr error, ambigErr error) {
	backends := all
	name := target
	if bname, rest, pinned := splitBackendPrefix(all, target); pinned {
		i := slices.IndexFunc(all, func(b backend) bool { return b.Name == bname })
		backends, name = all[i:i+1], rest
	}
	for _, age := range []time.Duration{time.Hour, time.Minute} {
		matches = nil
		unreachable = nil
		permErr = nil
		ambigErr = nil
		for _, b := range backends {
			if b.Name == skipBackend || !contains(b.Formats, format) || (len(k.Backends) > 0 && !contains(k.Backends, b.Name)) {
				continue
			}
			models, err := s.modelsOf(ctx, b, age)
			if err != nil {
				unreachable = append(unreachable, b)
				continue
			}
			m, ok, err := find(models, name)
			if err != nil {
				ambigErr = err
				return nil, unreachable, nil, ambigErr
			}
			if !ok {
				continue
			}
			if !k.allows(m.ID) {
				if permErr == nil {
					permErr = refusal{403, "permission_error", fmt.Sprintf("This key may not use %s. It may use %s.", target, strings.Join(k.Models, ", "))}
				}
				continue
			}
			matches = append(matches, s.resolveRoute(ctx, all, b, models, m))
		}
		if len(matches) > 0 || permErr != nil {
			return matches, unreachable, permErr, nil
		}
	}
	return nil, unreachable, permErr, nil
}

func namesOf(backends []backend) string {
	names := make([]string, len(backends))
	for i, b := range backends {
		names[i] = b.Name
	}
	return strings.Join(names, ", ")
}

// mayBeFree reports whether a backend whose model list cannot be read would serve the model for nothing,
// going by the prices the administrator set.
func (b backend) mayBeFree(model string) bool {
	for id, p := range b.Prices {
		if sameModel(id, model) {
			return p.free()
		}
	}
	return b.Estimate.free()
}

func stablePartitionCooldown(in []route, isCooledDown func(string) bool) []route {
	var warm, cool []route
	for _, r := range in {
		if isCooledDown(r.backend.Name) {
			cool = append(cool, r)
		} else {
			warm = append(warm, r)
		}
	}
	return append(warm, cool...)
}

// lookup finds the backends that have the model the caller asked for, in their order, and those whose
// lists could not be read. Finding none is a refusal.
func (s *server) lookup(ctx context.Context, all []backend, k key, format, asked string) ([]route, []backend, error) {
	matches, unreachable, permErr, ambigErr := s.resolveTarget(ctx, all, k, format, asked, "")
	switch {
	case ambigErr != nil:
		return nil, nil, ambigErr
	case len(matches) > 0:
		return matches, unreachable, nil
	case permErr != nil:
		return nil, nil, permErr
	case len(unreachable) > 0:
		return nil, nil, refusal{502, "api_error", "Cannot read the models of " + namesOf(unreachable) + "."}
	}
	return nil, nil, refusal{404, "not_found_error", fmt.Sprintf("No backend this key may use has %s in the %s format.", asked, format)}
}

// routes resolves the ordered list of candidate backends/models for a call:
// primary and same-model backends first, then configured fallback chain targets allowed by k,
// demoting cooled-down backends within each tier and promoting a live sticky affinity target.
func (s *server) routes(ctx context.Context, k key, format, asked string, convKey [32]byte, useAffinity bool) ([]route, error) {
	all, err := s.store.backends(ctx)
	if err != nil {
		return nil, err
	}
	chains, err := s.store.fallbacks(ctx)
	if err != nil {
		return nil, err
	}
	pinnedBackend, askedModel, pinned := splitBackendPrefix(all, asked)

	var (
		primary      route
		primaryFound bool
		sameModelAll []route
		unreachable  []backend
	)
	if pinned {
		idx := slices.IndexFunc(all, func(b backend) bool { return b.Name == pinnedBackend })
		pb := all[idx]
		if !contains(pb.Formats, format) {
			return nil, refusal{404, "not_found_error", fmt.Sprintf("No backend this key may use has %s in the %s format.", asked, format)}
		}
		if len(k.Backends) > 0 && !contains(k.Backends, pb.Name) {
			return nil, refusal{403, "permission_error", fmt.Sprintf("This key may not use backend %s.", pb.Name)}
		}
		matches, unreach, permErr, ambigErr := s.resolveTarget(ctx, all, k, format, asked, "")
		if ambigErr != nil {
			return nil, ambigErr
		}
		if permErr != nil {
			return nil, permErr
		}
		if len(matches) > 0 {
			primary, primaryFound = matches[0], true
			sameModelAll = append(sameModelAll, primary)
		} else if len(unreach) > 0 {
			unreachable = unreach
		} else {
			return nil, refusal{404, "not_found_error", fmt.Sprintf("No backend this key may use has %s in the %s format.", asked, format)}
		}
		// Other backends that serve the same model come before different-model fallbacks.
		otherSame, _, _, _ := s.resolveTarget(ctx, all, k, format, askedModel, pinnedBackend)
		sameModelAll = append(sameModelAll, otherSame...)
	} else {
		matches, unreach, err := s.lookup(ctx, all, k, format, asked)
		if err != nil {
			return nil, err
		}
		primary, primaryFound = matches[0], true
		sameModelAll = matches
		unreachable = unreach
	}

	primaryBackend := pinnedBackend
	primaryModel := askedModel
	if primaryFound {
		primaryBackend = primary.backend.Name
		primaryModel = primary.model
	}

	// A free backend that comes first and cannot be read counts as the start of the call. Otherwise its
	// outage would turn a free call into a paid one that the key does not allow.
	startsFree := primaryFound && primary.price.free()
	place := func(name string) int {
		return slices.IndexFunc(all, func(b backend) bool { return b.Name == name })
	}
	for _, b := range unreachable {
		if b.mayBeFree(askedModel) && (!primaryFound || place(b.Name) < place(primary.backend.Name)) {
			startsFree = true
		}
	}

	if format == formatEmbeddings {
		// Vectors from different models cannot be compared, so another model's answer is a wrong one.
		chains = nil
	}
	var chainRoutes []route
	for _, target := range matchFallbackChain(chains, primaryBackend, primaryModel, askedModel) {
		matches, _, _, _ := s.resolveTarget(ctx, all, k, format, target, "")
		chainRoutes = append(chainRoutes, matches...)
	}

	type candKey struct{ backend, model string }
	seen := map[candKey]bool{}
	var sameTier, diffTier []route
	appendCandidate := func(r route, isPrimary bool) {
		ck := candKey{r.backend.Name, r.model}
		if seen[ck] {
			return
		}
		isSame := sameModel(r.model, primaryModel) || sameModel(r.model, askedModel)
		if !isPrimary && !k.AllowModelFallback && !isSame {
			return
		}
		if startsFree && !r.price.free() && !k.AllowPaidFallback {
			return
		}
		seen[ck] = true
		r.primary = isPrimary
		if isSame {
			sameTier = append(sameTier, r)
		} else {
			diffTier = append(diffTier, r)
		}
	}
	for i, r := range sameModelAll {
		appendCandidate(r, primaryFound && i == 0)
	}
	for _, r := range chainRoutes {
		appendCandidate(r, false)
	}

	if len(sameTier) == 0 && len(diffTier) == 0 {
		if len(unreachable) > 0 {
			msg := "Cannot read the models of " + namesOf(unreachable) + "."
			if startsFree && !k.AllowPaidFallback {
				msg += " This key may not move from a free backend to a paid one."
			}
			return nil, refusal{502, "api_error", msg}
		}
		return nil, refusal{404, "not_found_error", fmt.Sprintf("No backend this key may use has %s in the %s format.", asked, format)}
	}

	sameTier = stablePartitionCooldown(sameTier, s.isCooledDown)
	diffTier = stablePartitionCooldown(diffTier, s.isCooledDown)
	ordered := append(sameTier, diffTier...)

	if useAffinity {
		if aff, ok := s.getAffinity(convKey); ok && !s.isCooledDown(aff.backend) {
			if idx := slices.IndexFunc(ordered, func(r route) bool {
				return r.backend.Name == aff.backend && sameModel(r.model, aff.model)
			}); idx > 0 {
				sticky := ordered[idx]
				copy(ordered[1:idx+1], ordered[:idx])
				ordered[0] = sticky
			}
		}
	}
	return ordered, nil
}

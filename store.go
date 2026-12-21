package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"errors"
	"fmt"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

//go:embed schema.sql
var schema string

type store struct{ db *pgxpool.Pool }

func openStore(ctx context.Context, url string) (*store, error) {
	db, err := pgxpool.New(ctx, url)
	if err != nil {
		return nil, err
	}
	if _, err := db.Exec(ctx, schema); err != nil {
		db.Close()
		return nil, err
	}
	return &store{db}, nil
}

// limit is the most a key may use in a period. A nil amount is not limited.
type limit struct {
	Period string `json:"period"` // hour (the last 60 minutes), or day, month or total in UTC
	USD    *usd   `json:"usd,omitempty"`
	Tokens *int64 `json:"tokens,omitempty"`
}

// window is when the limit's current period began and when it ends. A total never ends, and an hour has
// no end because it moves with the clock.
func (l limit) window(now time.Time) (from, to time.Time) {
	y, m, d := now.UTC().Date()
	switch l.Period {
	case "hour":
		return now.Add(-time.Hour), time.Time{}
	case "day":
		return time.Date(y, m, d, 0, 0, 0, 0, time.UTC), time.Date(y, m, d+1, 0, 0, 0, 0, time.UTC)
	case "month":
		return time.Date(y, m, 1, 0, 0, 0, 0, time.UTC), time.Date(y, m+1, 1, 0, 0, 0, 0, time.UTC)
	}
	return time.Time{}, time.Time{}
}

// used is what the key's calls count against the limit now, held amounts included. An hour also counts a
// call that began before it and ran into it, because the call may have spent its cost within the hour.
// For an hour, frees is when the first finished call stops counting, or nil when none has finished.
func (l limit) used(ctx context.Context, tx pgx.Tx, keyID int64, now time.Time) (tokens, cost int64, frees *time.Time, err error) {
	from, _ := l.window(now)
	began := from
	if l.Period == "hour" {
		// No call runs longer than maxCall, so an older one has ended or its end was never seen. Twice that
		// leaves room for the time it takes to record an end.
		began = from.Add(-2 * maxCall)
	}
	var ended *time.Time
	err = tx.QueryRow(ctx, `SELECT coalesce(sum(tokens), 0)::bigint, coalesce(sum(cost_nano), 0)::bigint, min(ended_at) FILTER (WHERE tokens > 0 OR cost_nano > 0)
		FROM calls WHERE key_id = $1 AND started_at >= $2 AND (ended_at IS NULL OR ended_at >= $3)`, keyID, began, from).Scan(&tokens, &cost, &ended)
	if l.Period == "hour" && ended != nil {
		t := ended.Add(time.Hour).UTC()
		frees = &t
	}
	return
}

type key struct {
	ID                 int64        `json:"id"`
	Name               string       `json:"name"`
	Limits             []limit      `json:"limits"`
	Backends           []string     `json:"backends"` // none means every backend
	Models             []string     `json:"models"`   // none means every model
	CreatedAt          time.Time    `json:"created_at"`
	ExpiresAt          *time.Time   `json:"expires_at"`
	RevokedAt          *time.Time   `json:"revoked_at"`
	AllowModelFallback bool         `json:"allow_model_fallback"`
	AllowPaidFallback  bool         `json:"allow_paid_fallback"`
	Restrictions       restrictions `json:"restrictions"`
}

func (k key) limitsTokens() bool {
	for _, l := range k.Limits {
		if l.Tokens != nil {
			return true
		}
	}
	return false
}

const keyColumns = "id, name, limits, backends, models, created_at, expires_at, revoked_at, allow_model_fallback, allow_paid_fallback, restrictions"

func scanKey(row pgx.CollectableRow) (k key, err error) {
	err = row.Scan(&k.ID, &k.Name, &k.Limits, &k.Backends, &k.Models, &k.CreatedAt, &k.ExpiresAt, &k.RevokedAt, &k.AllowModelFallback, &k.AllowPaidFallback, &k.Restrictions)
	return
}

func hashOf(secret string) []byte { h := sha256.Sum256([]byte(secret)); return h[:] }

// mint makes a key and returns its secret, which is not stored and cannot be read again.
func (s *store) mint(ctx context.Context, k key) (key, string, error) {
	b := make([]byte, 32)
	rand.Read(b)
	secret := "ic-" + hex.EncodeToString(b)
	rows, _ := s.db.Query(ctx, `INSERT INTO keys (name, hash, limits, backends, models, created_at, expires_at, allow_model_fallback, allow_paid_fallback, restrictions)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) RETURNING `+keyColumns,
		k.Name, hashOf(secret), k.Limits, k.Backends, k.Models, k.CreatedAt, k.ExpiresAt, k.AllowModelFallback, k.AllowPaidFallback, k.Restrictions)
	made, err := pgx.CollectExactlyOneRow(rows, scanKey)
	return made, secret, err
}

func (s *store) keys(ctx context.Context) ([]key, error) {
	rows, _ := s.db.Query(ctx, "SELECT "+keyColumns+" FROM keys ORDER BY id")
	return pgx.CollectRows(rows, scanKey)
}

func (s *store) keyBySecret(ctx context.Context, secret string) (key, error) {
	rows, _ := s.db.Query(ctx, "SELECT "+keyColumns+" FROM keys WHERE hash = $1", hashOf(secret))
	return pgx.CollectExactlyOneRow(rows, scanKey)
}

// revoke reports whether there is such a key. Revoking twice keeps the first time.
func (s *store) revoke(ctx context.Context, id int64, now time.Time) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET revoked_at = coalesce(revoked_at, $2) WHERE id = $1", id, now)
	return t.RowsAffected() == 1, err
}

func (s *store) setLimits(ctx context.Context, id int64, l []limit) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET limits = $2 WHERE id = $1", id, l)
	return t.RowsAffected() == 1, err
}

func (s *store) setRestrictions(ctx context.Context, id int64, r restrictions) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET restrictions = $2 WHERE id = $1", id, r)
	return t.RowsAffected() == 1, err
}

// backend is a service that answers calls.
type backend struct {
	Name          string            `json:"name"`
	BaseURL       string            `json:"base_url"`
	CredentialEnv string            `json:"credential_env"` // the environment variable that holds the credential
	Auth          string            `json:"auth"`           // bearer, x-api-key or none
	Formats       []string          `json:"formats"`
	CheckModels   map[string]string `json:"check_models"` // format -> model to run the live checks with
	Estimate      *price            `json:"estimate"`     // for a model with no price of its own
	Prices        map[string]price  `json:"prices"`       // by the backend's name for the model
	Position      int               `json:"position"`     // the lowest is asked first
	CheckedAt     time.Time         `json:"checked_at"`
	CheckError    string            `json:"check_error,omitempty"`
}

func (s *store) putBackend(ctx context.Context, b backend) error {
	_, err := s.db.Exec(ctx, `INSERT INTO backends (name, base_url, credential_env, auth, formats, check_models, estimate, prices, position, checked_at, check_error)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
		ON CONFLICT (name) DO UPDATE SET base_url = $2, credential_env = $3, auth = $4, formats = $5, check_models = $6, estimate = $7, prices = $8, position = $9, checked_at = $10, check_error = $11`,
		b.Name, b.BaseURL, b.CredentialEnv, b.Auth, b.Formats, b.CheckModels, b.Estimate, b.Prices, b.Position, b.CheckedAt, b.CheckError)
	return err
}

func (s *store) backends(ctx context.Context) ([]backend, error) {
	rows, _ := s.db.Query(ctx, "SELECT name, base_url, credential_env, auth, formats, check_models, estimate, prices, position, checked_at, check_error FROM backends ORDER BY position, name")
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (b backend, err error) {
		err = row.Scan(&b.Name, &b.BaseURL, &b.CredentialEnv, &b.Auth, &b.Formats, &b.CheckModels, &b.Estimate, &b.Prices, &b.Position, &b.CheckedAt, &b.CheckError)
		return
	})
}

// recordCheck stores the outcome of a daily check unless the backend was replaced in the meantime.
func (s *store) recordCheck(ctx context.Context, name string, prevCheckedAt, checkedAt time.Time, checkErr string) error {
	_, err := s.db.Exec(ctx, `UPDATE backends SET checked_at = $2, check_error = $3 WHERE name = $1 AND checked_at = $4`,
		name, checkedAt, checkErr, prevCheckedAt)
	return err
}

func (s *store) deleteBackend(ctx context.Context, name string) (bool, error) {
	t, err := s.db.Exec(ctx, "DELETE FROM backends WHERE name = $1", name)
	return t.RowsAffected() == 1, err
}

func (s *store) fallbacks(ctx context.Context) (map[string][]string, error) {
	rows, err := s.db.Query(ctx, "SELECT match, targets FROM fallbacks")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	chains := map[string][]string{}
	for rows.Next() {
		var match string
		var targets []string
		if err := rows.Scan(&match, &targets); err != nil {
			return nil, err
		}
		chains[match] = targets
	}
	return chains, rows.Err()
}

func (s *store) setFallbacks(ctx context.Context, chains map[string][]string) error {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, "DELETE FROM fallbacks"); err != nil {
		return err
	}
	for match, targets := range chains {
		if _, err := tx.Exec(ctx, "INSERT INTO fallbacks (match, targets) VALUES ($1, $2)", match, targets); err != nil {
			return err
		}
	}
	return tx.Commit(ctx)
}

// call is the record of one call. It holds no text of the request or the answer.
type call struct {
	ID            int64      `json:"id"`
	KeyID         *int64     `json:"key_id"`
	StartedAt     time.Time  `json:"started_at"`
	EndedAt       *time.Time `json:"ended_at"`
	Format        string     `json:"format"`
	ModelAsked    string     `json:"model_asked"`
	ModelSent     string     `json:"model_sent"`
	ModelAnswered string     `json:"model_answered"`
	Backend       string     `json:"backend"`
	Program       string     `json:"program"`
	Status        int        `json:"status"`
	Input         int64      `json:"input_tokens"`
	CacheRead     int64      `json:"cache_read_tokens"`
	CacheWrite    int64      `json:"cache_write_tokens"`
	CacheWrite1h  int64      `json:"cache_write_1h_tokens"`
	Output        int64      `json:"output_tokens"`
	WebSearches   int64      `json:"web_searches"`
	Speed         string     `json:"speed,omitempty"`
	InferenceGeo  string     `json:"inference_geo,omitempty"`
	Tokens        int64      `json:"tokens"`
	Cost          usd        `json:"cost_usd"`
	CostSource    string     `json:"cost_source"`
	CostEstimated bool       `json:"cost_estimated"`
}

// The sources of a call's cost, from the most to the least certain.
const (
	costReported = "reported"      // the backend said what the call cost
	costSet      = "set"           // the price an administrator set for the model
	costListed   = "listed"        // the price in the backend's list of models
	costOther    = "other_backend" // the price in another backend's list of models (such as OpenRouter)
	costBackend  = "backend"       // the estimate for the whole backend
	costHeld     = "held"          // the most the call could cost: the backend did not say what it used
	costNone     = "none"          // the backend refused the call
)

func isEstimate(source string) bool { return source != costReported && source != costNone }

// costRank orders cost sources from most to least certain so a multi-iteration call records the
// least-certain source used across its iterations.
func costRank(source string) int {
	switch source {
	case costReported:
		return 0
	case costSet:
		return 1
	case costListed:
		return 2
	case costOther:
		return 3
	case costBackend:
		return 4
	default:
		return 5
	}
}

// refusal is a reason the caller is told.
type refusal struct {
	status int
	kind   string
	msg    string
}

func (r refusal) Error() string { return r.msg }

// hold checks the key and starts the call's record with the most the call can use. The key's row stays
// locked in between, so calls that start together cannot each see the same room under a limit. It also
// returns the key's minimum remaining dollars across its USD limits after taking the hold, or nil when
// the key has no USD limits.
func (s *store) hold(ctx context.Context, c call, now time.Time) (int64, *usd, error) {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return 0, nil, err
	}
	defer tx.Rollback(ctx)
	rows, _ := tx.Query(ctx, "SELECT "+keyColumns+" FROM keys WHERE id = $1 FOR UPDATE", *c.KeyID)
	k, err := pgx.CollectExactlyOneRow(rows, scanKey)
	if err != nil {
		return 0, nil, err
	}
	if err := k.usable(now); err != nil {
		return 0, nil, err
	}
	var remainingUSD *usd
	for _, l := range k.Limits {
		// ponytail: adds up the key's calls each time; keep running totals if a key makes millions in a period.
		tokens, cost, frees, err := l.used(ctx, tx, k.ID, now)
		if err != nil {
			return 0, nil, err
		}
		_, to := l.window(now)
		reset := "This limit does not reset."
		switch {
		case frees != nil:
			reset = "It counts the last 60 minutes, and room starts to come back at " + frees.Format(time.RFC3339) + "."
		case l.Period == "hour":
			reset = "It counts the last 60 minutes."
		case !to.IsZero():
			reset = "It resets at " + to.Format(time.RFC3339) + "."
		}
		if l.USD != nil {
			if int64(*l.USD)-cost < int64(c.Cost) {
				return 0, nil, refusal{402, "billing_error", fmt.Sprintf("This call could cost $%s, and the key has $%s left of its $%s limit (%s). %s A lower max output lowers what the call could cost.", c.Cost, max(*l.USD-usd(cost), 0), *l.USD, l.Period, reset)}
			}
			rem := usd(int64(*l.USD)-cost) - c.Cost
			if remainingUSD == nil || rem < *remainingUSD {
				remainingUSD = &rem
			}
		}
		if l.Tokens != nil && *l.Tokens-tokens < c.Tokens {
			return 0, nil, refusal{402, "billing_error", fmt.Sprintf("This call could use %d tokens, and the key has %d left of its %d token limit (%s). %s A lower max output lowers what the call could use.", c.Tokens, max(*l.Tokens-tokens, 0), *l.Tokens, l.Period, reset)}
		}
	}
	var id int64
	if err := tx.QueryRow(ctx, `INSERT INTO calls (key_id, started_at, format, model_asked, model_sent, backend, program, tokens, cost_nano, cost_source)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) RETURNING id`,
		*c.KeyID, now, c.Format, c.ModelAsked, c.ModelSent, c.Backend, c.Program, c.Tokens, int64(c.Cost), costHeld).Scan(&id); err != nil {
		return 0, nil, err
	}
	if err := tx.Commit(ctx); err != nil {
		return 0, nil, err
	}
	return id, remainingUSD, nil
}

// startCall begins the record of a call that has no caller key, such as a backend check.
func (s *store) startCall(ctx context.Context, c call, now time.Time) (int64, error) {
	var id int64
	err := s.db.QueryRow(ctx, `INSERT INTO calls (started_at, format, model_asked, model_sent, backend, program, tokens, cost_nano, cost_source)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING id`,
		now, c.Format, c.ModelAsked, c.ModelSent, c.Backend, c.Program, c.Tokens, int64(c.Cost), costHeld).Scan(&id)
	return id, err
}

func (k key) usable(now time.Time) error {
	if k.RevokedAt != nil {
		return refusal{401, "authentication_error", "This key is revoked."}
	}
	if k.ExpiresAt != nil && !now.Before(*k.ExpiresAt) {
		return refusal{401, "authentication_error", "This key expired at " + k.ExpiresAt.UTC().Format(time.RFC3339) + "."}
	}
	return nil
}

// settle replaces what was held with what the call used.
func (s *store) settle(ctx context.Context, c call) error {
	_, err := s.db.Exec(ctx, `UPDATE calls SET ended_at = $2, model_answered = $3, status = $4, input_tokens = $5, cache_read_tokens = $6,
		cache_write_tokens = $7, cache_write_1h_tokens = $8, output_tokens = $9, web_searches = $10, speed = $11, inference_geo = $12,
		tokens = $13, cost_nano = $14, cost_source = $15 WHERE id = $1`,
		c.ID, c.EndedAt, c.ModelAnswered, c.Status, c.Input, c.CacheRead, c.CacheWrite, c.CacheWrite1h, c.Output, c.WebSearches, c.Speed, c.InferenceGeo,
		c.Tokens, int64(c.Cost), c.CostSource)
	return err
}

const callColumns = `id, key_id, started_at, ended_at, format, model_asked, model_sent, model_answered, backend, program, status,
	input_tokens, cache_read_tokens, cache_write_tokens, cache_write_1h_tokens, output_tokens, web_searches, speed, inference_geo,
	tokens, cost_nano, cost_source`

func scanCall(row pgx.CollectableRow) (c call, err error) {
	var cost int64
	err = row.Scan(&c.ID, &c.KeyID, &c.StartedAt, &c.EndedAt, &c.Format, &c.ModelAsked, &c.ModelSent, &c.ModelAnswered, &c.Backend, &c.Program, &c.Status,
		&c.Input, &c.CacheRead, &c.CacheWrite, &c.CacheWrite1h, &c.Output, &c.WebSearches, &c.Speed, &c.InferenceGeo, &c.Tokens, &cost, &c.CostSource)
	c.Cost = usd(cost)
	c.CostEstimated = isEstimate(c.CostSource)
	return
}

// calls returns the newest calls, before the id given when it is above zero.
func (s *store) calls(ctx context.Context, keyID, before int64, n int) ([]call, error) {
	rows, _ := s.db.Query(ctx, `SELECT `+callColumns+` FROM calls
		WHERE ($1 = 0 OR key_id = $1) AND ($2 = 0 OR id < $2) ORDER BY id DESC LIMIT $3`, keyID, before, n)
	c, err := pgx.CollectRows(rows, scanCall)
	if err == nil && c == nil {
		c = []call{}
	}
	return c, err
}

// settledCall returns one settled call belonging to keyID.
func (s *store) settledCall(ctx context.Context, keyID, id int64) (call, error) {
	rows, _ := s.db.Query(ctx, `SELECT `+callColumns+` FROM calls
		WHERE id = $1 AND key_id = $2 AND ended_at IS NOT NULL`, id, keyID)
	return pgx.CollectExactlyOneRow(rows, scanCall)
}

type keyLimitStatus struct {
	Period          string     `json:"period"`
	USD             *usd       `json:"usd,omitempty"`
	SpentUSD        *usd       `json:"spent_usd,omitempty"`
	RemainingUSD    *usd       `json:"remaining_usd,omitempty"`
	Tokens          *int64     `json:"tokens,omitempty"`
	SpentTokens     *int64     `json:"spent_tokens,omitempty"`
	RemainingTokens *int64     `json:"remaining_tokens,omitempty"`
	ResetsAt        *time.Time `json:"resets_at,omitempty"`
}

type keyStatus struct {
	ID           int64            `json:"id"`
	Name         string           `json:"name"`
	Limits       []keyLimitStatus `json:"limits"`
	RemainingUSD *usd             `json:"remaining_usd"`
}

// keyStatus returns a key's limits with current spend (including in-flight holds) and remaining room.
func (s *store) keyStatus(ctx context.Context, k key, now time.Time) (keyStatus, error) {
	tx, err := s.db.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly})
	if err != nil {
		return keyStatus{}, err
	}
	defer tx.Rollback(ctx)
	out := keyStatus{
		ID:     k.ID,
		Name:   k.Name,
		Limits: make([]keyLimitStatus, 0, len(k.Limits)),
	}
	for _, l := range k.Limits {
		_, to := l.window(now)
		tokens, cost, _, err := l.used(ctx, tx, k.ID, now)
		if err != nil {
			return keyStatus{}, err
		}
		ls := keyLimitStatus{Period: l.Period}
		if !to.IsZero() {
			reset := to.UTC()
			ls.ResetsAt = &reset
		}
		if l.USD != nil {
			limitUSD := *l.USD
			spent := usd(cost)
			rem := max(limitUSD-spent, 0)
			ls.USD = &limitUSD
			ls.SpentUSD = &spent
			ls.RemainingUSD = &rem
			if out.RemainingUSD == nil || rem < *out.RemainingUSD {
				v := rem
				out.RemainingUSD = &v
			}
		}
		if l.Tokens != nil {
			limitTok := *l.Tokens
			spentTok := tokens
			remTok := max(limitTok-spentTok, 0)
			ls.Tokens = &limitTok
			ls.SpentTokens = &spentTok
			ls.RemainingTokens = &remTok
		}
		out.Limits = append(out.Limits, ls)
	}
	return out, tx.Commit(ctx)
}

type callMetricRow struct {
	Backend      string
	Format       string
	Key          string
	Status       int
	CostSource   string
	Calls        int64
	Input        int64
	CacheRead    int64
	CacheWrite   int64
	CacheWrite1h int64
	Output       int64
	CostNano     int64
}

func (s *store) callMetrics(ctx context.Context) ([]callMetricRow, error) {
	rows, err := s.db.Query(ctx, `SELECT c.backend, c.format, coalesce(k.name, ''), c.status, c.cost_source,
		count(*)::bigint,
		coalesce(sum(c.input_tokens), 0)::bigint,
		coalesce(sum(c.cache_read_tokens), 0)::bigint,
		coalesce(sum(c.cache_write_tokens), 0)::bigint,
		coalesce(sum(c.cache_write_1h_tokens), 0)::bigint,
		coalesce(sum(c.output_tokens), 0)::bigint,
		coalesce(sum(c.cost_nano), 0)::bigint
		FROM calls c LEFT JOIN keys k ON k.id = c.key_id
		WHERE c.ended_at IS NOT NULL
		GROUP BY c.backend, c.format, coalesce(k.name, ''), c.status, c.cost_source`)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (r callMetricRow, err error) {
		err = row.Scan(&r.Backend, &r.Format, &r.Key, &r.Status, &r.CostSource,
			&r.Calls, &r.Input, &r.CacheRead, &r.CacheWrite, &r.CacheWrite1h, &r.Output, &r.CostNano)
		return
	})
}

func notFound(err error) bool { return errors.Is(err, pgx.ErrNoRows) }

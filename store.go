package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// The files run in the order of their names, and a file's place in that order is its version. A released
// file never changes, because a database that has applied it does not run it again.
//
//go:embed migrations/*.sql
var migrations embed.FS

// migrationLock is the advisory lock that only one instance can hold while it migrates a database.
const migrationLock = 0x69632d6d696772 // "ic-migr"

type store struct{ db *pgxpool.Pool }

func openStore(ctx context.Context, url string) (*store, error) {
	db, err := pgxpool.New(ctx, url)
	if err != nil {
		return nil, err
	}
	if err := migrate(ctx, db); err != nil {
		db.Close()
		return nil, err
	}
	return &store{db}, nil
}

// migrate applies the migrations that the database has not recorded, all of them or none.
func migrate(ctx context.Context, db *pgxpool.Pool) error {
	files, err := fs.Glob(migrations, "migrations/*.sql")
	if err != nil {
		return err
	}
	// Read committed, so that what another instance committed while this one waited for the lock is seen.
	tx, err := db.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.ReadCommitted})
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, "SELECT pg_advisory_xact_lock($1)", int64(migrationLock)); err != nil {
		return err
	}
	if _, err := tx.Exec(ctx, "CREATE TABLE IF NOT EXISTS schema_versions (version int PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"); err != nil {
		return err
	}
	var have int
	if err := tx.QueryRow(ctx, "SELECT coalesce(max(version), 0) FROM schema_versions").Scan(&have); err != nil {
		return err
	}
	if have > len(files) {
		return ownError(fmt.Sprintf("the database is at version %d, and this program knows none above %d: run the newer program that migrated it", have, len(files)))
	}
	for i, file := range files[have:] {
		statements, err := migrations.ReadFile(file)
		if err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, string(statements)); err != nil {
			return fmt.Errorf("%s: %w", file, err)
		}
		if _, err := tx.Exec(ctx, "INSERT INTO schema_versions (version) VALUES ($1)", have+i+1); err != nil {
			return err
		}
	}
	return tx.Commit(ctx)
}

// limit is the most a key may use in a period. A nil amount is not limited.
type limit struct {
	Period string `json:"period"` // minute (the last 60 seconds), hour (the last 60 minutes), or day, month or total in UTC
	USD    *usd   `json:"usd,omitempty"`
	Tokens *int64 `json:"tokens,omitempty"`
	Calls  *int64 `json:"calls,omitempty"` // the calls that begin in the period
}

// moving is the length of a period that moves with the clock, and zero for any other.
func (l limit) moving() time.Duration {
	switch l.Period {
	case "minute":
		return time.Minute
	case "hour":
		return time.Hour
	}
	return 0
}

// isBudget reports whether the limit bounds what a key spends. A limit on calls does not, and a minute
// is too short: what it allows adds up to 1,440 times as much in a day.
func (l limit) isBudget() bool { return l.Period != "minute" && (l.USD != nil || l.Tokens != nil) }

// window is when the limit's current period began and when it ends. A total never ends, and a period that
// moves with the clock has no end.
func (l limit) window(now time.Time) (from, to time.Time) {
	if d := l.moving(); d > 0 {
		return now.Add(-d), time.Time{}
	}
	y, m, d := now.UTC().Date()
	switch l.Period {
	case "day":
		return time.Date(y, m, d, 0, 0, 0, 0, time.UTC), time.Date(y, m, d+1, 0, 0, 0, 0, time.UTC)
	case "month":
		return time.Date(y, m, 1, 0, 0, 0, 0, time.UTC), time.Date(y, m+1, 1, 0, 0, 0, 0, time.UTC)
	}
	return time.Time{}, time.Time{}
}

// amounts is what a key's calls count against a limit, held amounts included.
type amounts struct {
	tokens, cost, calls int64
	// For a period that moves with the clock, these are when the first finished call stops counting its use,
	// and when the first call stops counting as a call. Each is nil when there is none.
	useFrees, callFrees *time.Time
}

// used is what counts against the limit now. A period that moves with the clock also counts the use of a
// call that began before it and ran into it, because the call may have spent its cost within the period.
// A call that began before the key's reset does not count.
func (l limit) used(ctx context.Context, tx pgx.Tx, k key, now time.Time) (a amounts, err error) {
	from, _ := l.window(now)
	began := from
	if l.moving() > 0 {
		// No call runs longer than maxCall, so an older one has ended or its end was never seen. Twice that
		// leaves room for the time it takes to record an end.
		began = from.Add(-2 * maxCall)
	}
	if k.ResetAt != nil && k.ResetAt.After(began) {
		began = *k.ResetAt
	}
	var ended, started *time.Time
	err = tx.QueryRow(ctx, `SELECT coalesce(sum(tokens), 0)::bigint, coalesce(sum(cost_nano), 0)::bigint, count(*) FILTER (WHERE started_at >= $3),
		min(ended_at) FILTER (WHERE tokens > 0 OR cost_nano > 0), min(started_at) FILTER (WHERE started_at >= $3)
		FROM calls WHERE key_id = $1 AND started_at >= $2 AND (ended_at IS NULL OR ended_at >= $3)`, k.ID, began, from).Scan(&a.tokens, &a.cost, &a.calls, &ended, &started)
	if l.moving() > 0 {
		a.useFrees, a.callFrees = later(ended, l.moving()), later(started, l.moving())
	}
	return
}

func later(t *time.Time, d time.Duration) *time.Time {
	if t == nil {
		return nil
	}
	u := t.Add(d).UTC()
	return &u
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
	ResetAt            *time.Time   `json:"reset_at"` // calls that began before it do not count against the limits
	AllowModelFallback bool         `json:"allow_model_fallback"`
	AllowPaidFallback  bool         `json:"allow_paid_fallback"`
	Rules              *string      `json:"rules"` // the named set that Restrictions come from
	Restrictions       restrictions `json:"-"`
}

// limitsTokens reports whether a budget in tokens bounds the key's use of a model that costs nothing.
func (k key) limitsTokens() bool {
	for _, l := range k.Limits {
		if l.isBudget() && l.Tokens != nil {
			return true
		}
	}
	return false
}

const keyColumns = "id, name, limits, backends, models, created_at, expires_at, revoked_at, reset_at, allow_model_fallback, allow_paid_fallback, rules, coalesce((SELECT restrictions FROM rule_sets s WHERE s.name = rules), '{}')"

func scanKey(row pgx.CollectableRow) (k key, err error) {
	err = row.Scan(&k.ID, &k.Name, &k.Limits, &k.Backends, &k.Models, &k.CreatedAt, &k.ExpiresAt, &k.RevokedAt, &k.ResetAt, &k.AllowModelFallback, &k.AllowPaidFallback, &k.Rules, &k.Restrictions)
	return
}

func hashOf(secret string) []byte { h := sha256.Sum256([]byte(secret)); return h[:] }

// mint makes a key and returns its secret, which is not stored and cannot be read again.
func (s *store) mint(ctx context.Context, k key) (key, string, error) {
	b := make([]byte, 32)
	rand.Read(b)
	secret := "ic-" + hex.EncodeToString(b)
	rows, _ := s.db.Query(ctx, `INSERT INTO keys (name, hash, limits, backends, models, created_at, expires_at, allow_model_fallback, allow_paid_fallback, rules)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) RETURNING `+keyColumns,
		k.Name, hashOf(secret), k.Limits, k.Backends, k.Models, k.CreatedAt, k.ExpiresAt, k.AllowModelFallback, k.AllowPaidFallback, k.Rules)
	made, err := pgx.CollectExactlyOneRow(rows, scanKey)
	return made, secret, err
}

func (s *store) keys(ctx context.Context) ([]key, error) {
	rows, _ := s.db.Query(ctx, "SELECT "+keyColumns+" FROM keys ORDER BY id")
	return pgx.CollectRows(rows, scanKey)
}

func (s *store) keyByID(ctx context.Context, id int64) (key, error) {
	rows, _ := s.db.Query(ctx, "SELECT "+keyColumns+" FROM keys WHERE id = $1", id)
	return pgx.CollectExactlyOneRow(rows, scanKey)
}

// reset makes the calls that began before now stop counting against the key's limits. It locks the key as
// a hold does, so a call held at the same moment counts either before the reset or after it.
func (s *store) reset(ctx context.Context, id int64, now time.Time) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET reset_at = $2 WHERE id = $1", id, now)
	return t.RowsAffected() == 1, err
}

func (s *store) keyBySecret(ctx context.Context, secret string) (key, error) {
	rows, _ := s.db.Query(ctx, "SELECT "+keyColumns+" FROM keys WHERE hash = $1", hashOf(secret))
	return pgx.CollectExactlyOneRow(rows, scanKey)
}

// revoke reports whether there is such a key. Revoking twice keeps the first time. The key lets go of its
// rules, so that they can be removed.
func (s *store) revoke(ctx context.Context, id int64, now time.Time) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET revoked_at = coalesce(revoked_at, $2), rules = NULL WHERE id = $1", id, now)
	return t.RowsAffected() == 1, err
}

func (s *store) setLimits(ctx context.Context, id int64, l []limit) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET limits = $2 WHERE id = $1", id, l)
	return t.RowsAffected() == 1, err
}

func (s *store) setKeyRules(ctx context.Context, id int64, name *string) (bool, error) {
	t, err := s.db.Exec(ctx, "UPDATE keys SET rules = $2 WHERE id = $1", id, name)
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

// rulesText returns the rules as the administrator wrote them.
func (s *store) rulesText(ctx context.Context) (text string, err error) {
	err = s.db.QueryRow(ctx, "SELECT coalesce((SELECT kdl FROM rules), '')").Scan(&text)
	return
}

func (s *store) fallbacks(ctx context.Context) (chains map[string][]string, err error) {
	err = s.db.QueryRow(ctx, "SELECT coalesce((SELECT fallbacks FROM rules), '{}')").Scan(&chains)
	return
}

// setRules replaces all rules. It refuses to remove a set that a key refers to, because the key would then
// be restricted by nothing.
func (s *store) setRules(ctx context.Context, text string, r rules) error {
	tx, err := s.db.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	if _, err := tx.Exec(ctx, "INSERT INTO rules (kdl, fallbacks) VALUES ($1, $2) ON CONFLICT (one) DO UPDATE SET kdl = $1, fallbacks = $2", text, r.Fallbacks); err != nil {
		return err
	}
	names := []string{}
	for name, set := range r.Sets {
		names = append(names, name)
		if _, err := tx.Exec(ctx, "INSERT INTO rule_sets (name, restrictions) VALUES ($1, $2) ON CONFLICT (name) DO UPDATE SET restrictions = $2", name, set); err != nil {
			return err
		}
	}
	var used string
	if err := tx.QueryRow(ctx, "SELECT coalesce(string_agg(format('%s (key %s)', rules, id), ', ' ORDER BY id), '') FROM keys WHERE rules IS NOT NULL AND rules <> ALL ($1)", names).Scan(&used); err != nil {
		return err
	}
	if used != "" {
		return bad("Keys refer to rules that these do not have: %s. Give those keys other rules first.", used)
	}
	if _, err := tx.Exec(ctx, "DELETE FROM rule_sets WHERE name <> ALL ($1)", names); err != nil {
		return err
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

// tooFast is a refusal of a call that the key may make later.
type tooFast struct {
	refusal
	after time.Duration // when to try again
}

func (t tooFast) Unwrap() error { return t.refusal }

func slowDown(after time.Duration, format string, a ...any) error {
	return tooFast{refusal{429, "rate_limit_error", fmt.Sprintf(format, a...)}, after}
}

// hold checks the key and starts the call's record with the most the call can use. The key's row stays
// locked in between, so calls that start together cannot each see the same room under a limit. It also
// returns the key's minimum remaining dollars across its USD limits after taking the hold, or nil when
// the key has no USD limits.
func (s *store) hold(ctx context.Context, c call, now time.Time) (int64, *usd, error) {
	// A hold below zero would make room under a limit for other calls.
	if c.Tokens < 0 || c.Cost < 0 {
		return 0, nil, ownError(fmt.Sprintf("a call cannot hold %d tokens and $%s", c.Tokens, c.Cost))
	}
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
	if most := k.Restrictions.MaxInFlight; most != nil {
		var running int64
		// The time bounds the calls whose end was never recorded, which would take up room forever.
		if err := tx.QueryRow(ctx, "SELECT count(*) FROM calls WHERE key_id = $1 AND ended_at IS NULL AND started_at > $2", k.ID, now.Add(-maxCall-time.Minute)).Scan(&running); err != nil {
			return 0, nil, err
		}
		if running >= *most {
			return 0, nil, slowDown(retryInFlight, "This key has as many calls running as its max-in-flight of %d allows. Try again when one has ended.", *most)
		}
	}
	var remainingUSD *usd
	for _, l := range k.Limits {
		// ponytail: adds up the key's calls each time; keep running totals if a key makes millions in a period.
		used, err := l.used(ctx, tx, k, now)
		if err != nil {
			return 0, nil, err
		}
		if l.Calls != nil && used.calls >= *l.Calls {
			return 0, nil, l.over(now, used.callFrees, true, false, fmt.Sprintf("The key has made %d calls, and its limit is %d (%s).", used.calls, *l.Calls, l.Period))
		}
		const lower = "A lower max output lowers what the call could %s."
		if l.USD != nil {
			left := *l.USD - usd(used.cost)
			if left < c.Cost {
				return 0, nil, l.over(now, used.useFrees, l.Period == "minute", c.Cost > *l.USD, fmt.Sprintf("This call could cost $%s, and the key has $%s left of its $%s limit (%s). "+lower, c.Cost, max(left, 0), *l.USD, l.Period, "cost"))
			}
			rem := left - c.Cost
			if remainingUSD == nil || rem < *remainingUSD {
				remainingUSD = &rem
			}
		}
		if l.Tokens != nil && *l.Tokens-used.tokens < c.Tokens {
			return 0, nil, l.over(now, used.useFrees, l.Period == "minute", c.Tokens > *l.Tokens, fmt.Sprintf("This call could use %d tokens, and the key has %d left of its %d token limit (%s). "+lower, c.Tokens, max(*l.Tokens-used.tokens, 0), *l.Tokens, l.Period, "use"))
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

// retryInFlight is when to try again after too many calls at once, because nobody knows when one will end.
const retryInFlight = 5 * time.Second

// over is the refusal of a call that does not fit the limit. A limit for a minute or on calls is a rate, and
// the caller is told when to try again. A call that is larger than the whole limit never fits, and a total
// never comes back, so neither is told to.
func (l limit) over(now time.Time, frees *time.Time, rate, never bool, msg string) error {
	_, to := l.window(now)
	after := l.moving()
	length := map[string]string{"minute": "60 seconds", "hour": "60 minutes"}[l.Period]
	switch {
	case never:
		msg += " It is larger than the whole limit, so it can never fit."
	case frees != nil:
		msg += " The limit counts the last " + length + ", and room starts to come back at " + frees.Format(time.RFC3339) + "."
		after = frees.Sub(now)
	case l.moving() > 0:
		msg += " The limit counts the last " + length + "."
	case !to.IsZero():
		msg += " It resets at " + to.Format(time.RFC3339) + "."
		after = to.Sub(now)
	default:
		msg += " This limit does not reset."
	}
	if rate && !never && after > 0 {
		return slowDown(after, "%s", msg)
	}
	return refusal{402, "billing_error", msg}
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

// settle replaces what was held with what the call used, and adds it to the totals. A call is settled
// once: settling it again changes nothing, so that the totals count it once.
func (s *store) settle(ctx context.Context, c call) error {
	_, err := s.db.Exec(ctx, `WITH settled AS (
			UPDATE calls SET ended_at = $2, model_answered = $3, status = $4, input_tokens = $5, cache_read_tokens = $6,
				cache_write_tokens = $7, cache_write_1h_tokens = $8, output_tokens = $9, web_searches = $10, speed = $11, inference_geo = $12,
				tokens = $13, cost_nano = $14, cost_source = $15
			WHERE id = $1 AND ended_at IS NULL RETURNING *)
		INSERT INTO call_totals AS t
		SELECT backend, format, key_id, status, cost_source, 1, input_tokens, cache_read_tokens, cache_write_tokens,
			cache_write_1h_tokens, output_tokens, cost_nano FROM settled
		ON CONFLICT (backend, format, key_id, status, cost_source) DO UPDATE SET calls = t.calls + 1,
			input_tokens = t.input_tokens + excluded.input_tokens,
			cache_read_tokens = t.cache_read_tokens + excluded.cache_read_tokens,
			cache_write_tokens = t.cache_write_tokens + excluded.cache_write_tokens,
			cache_write_1h_tokens = t.cache_write_1h_tokens + excluded.cache_write_1h_tokens,
			output_tokens = t.output_tokens + excluded.output_tokens,
			cost_nano = t.cost_nano + excluded.cost_nano`,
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
	Calls           *int64     `json:"calls,omitempty"`
	SpentCalls      *int64     `json:"spent_calls,omitempty"`
	RemainingCalls  *int64     `json:"remaining_calls,omitempty"`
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
		used, err := l.used(ctx, tx, k, now)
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
			spent := usd(used.cost)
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
			spentTok := used.tokens
			remTok := max(limitTok-spentTok, 0)
			ls.Tokens = &limitTok
			ls.SpentTokens = &spentTok
			ls.RemainingTokens = &remTok
		}
		if l.Calls != nil {
			remCalls := max(*l.Calls-used.calls, 0)
			ls.Calls, ls.SpentCalls, ls.RemainingCalls = l.Calls, &used.calls, &remCalls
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
	rows, err := s.db.Query(ctx, `SELECT t.backend, t.format, coalesce(k.name, ''), t.status, t.cost_source,
		sum(t.calls)::bigint,
		sum(t.input_tokens)::bigint,
		sum(t.cache_read_tokens)::bigint,
		sum(t.cache_write_tokens)::bigint,
		sum(t.cache_write_1h_tokens)::bigint,
		sum(t.output_tokens)::bigint,
		sum(t.cost_nano)::bigint
		FROM call_totals t LEFT JOIN keys k ON k.id = t.key_id
		GROUP BY t.backend, t.format, coalesce(k.name, ''), t.status, t.cost_source`)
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

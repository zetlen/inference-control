package main

import (
	"context"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// What an upgrade reads of the tables of v0.4.1, and the column that main had for a time after it.
const (
	oldTables = `CREATE TABLE keys (id bigint PRIMARY KEY, name text NOT NULL);
		CREATE TABLE fallbacks (match text PRIMARY KEY, targets text[] NOT NULL);
		INSERT INTO keys VALUES (1, 'interviews')`
	oldRestrictions = `ALTER TABLE keys ADD COLUMN restrictions jsonb NOT NULL DEFAULT '{}'`
)

// emptyDatabase makes a database schema for one test, and returns the address that opens it and a
// connection to look into it.
func emptyDatabase(t *testing.T, statements ...string) (string, *pgxpool.Pool) {
	t.Helper()
	// Each test has a schema of its own.
	t.Parallel()
	base := os.Getenv("IC_TEST_DATABASE_URL")
	if base == "" {
		t.Fatal("IC_TEST_DATABASE_URL is not set. `make test` starts a Postgres and sets it.")
	}
	name := schemaName(t)
	u, err := url.Parse(base)
	if err != nil {
		t.Fatal(err)
	}
	q := u.Query()
	q.Set("search_path", name)
	u.RawQuery = q.Encode()
	ctx := context.Background()
	db, err := pgxpool.New(ctx, u.String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(db.Close)
	for _, s := range append([]string{fmt.Sprintf(`DROP SCHEMA IF EXISTS %q CASCADE; CREATE SCHEMA %q`, name, name)}, statements...) {
		if _, err := db.Exec(ctx, s); err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(func() { db.Exec(ctx, fmt.Sprintf(`DROP SCHEMA %q CASCADE`, name)) })
	return u.String(), db
}

// startStore starts and stops the store, as the program does.
func startStore(url string) error {
	st, err := openStore(context.Background(), url)
	if err == nil {
		st.db.Close()
	}
	return err
}

// read returns the one value of a query, as text.
func read(t *testing.T, db *pgxpool.Pool, query string) (out string) {
	t.Helper()
	if err := db.QueryRow(context.Background(), query, pgx.QueryExecModeSimpleProtocol).Scan(&out); err != nil {
		t.Fatal(err)
	}
	return out
}

const applied = "SELECT coalesce(string_agg(version || ' ' || applied_at, ', ' ORDER BY version), '') FROM schema_versions"

func TestSecondStartChangesNothing(t *testing.T) {
	url, db := emptyDatabase(t)
	if err := startStore(url); err != nil {
		t.Fatal(err)
	}
	first := read(t, db, applied)
	if err := startStore(url); err != nil {
		t.Fatal(err)
	}
	if again := read(t, db, applied); first == "" || again != first {
		t.Errorf("applied after the first start %q, after the second %q", first, again)
	}
}

func TestStartsAtOnceMigrateOnce(t *testing.T) {
	url, db := emptyDatabase(t)
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := startStore(url); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	files, _ := fs.Glob(migrations, "migrations/*.sql")
	if n, want := read(t, db, "SELECT count(*)::text FROM schema_versions"), fmt.Sprint(len(files)); n != want {
		t.Errorf("%s versions are recorded, want %s", n, want)
	}
}

func TestDatabaseOfANewerProgramIsRefused(t *testing.T) {
	url, db := emptyDatabase(t)
	if err := startStore(url); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(context.Background(), "INSERT INTO schema_versions (version) VALUES (1000)"); err != nil {
		t.Fatal(err)
	}
	if err := startStore(url); err == nil || !strings.Contains(err.Error(), "version 1000") {
		t.Errorf("got %v", err)
	}
}

func TestUpgradeKeepsWhatItCannotCarryOver(t *testing.T) {
	for _, c := range []struct {
		name, set, kept, byHand string
	}{
		{"chains", `INSERT INTO fallbacks VALUES ('default', '{claude-sonnet-5-5}')`,
			"SELECT count(*)::text FROM fallbacks", "DROP TABLE fallbacks"},
		{"restrictions", oldRestrictions + `; UPDATE keys SET restrictions = '{"block":["images"]}'`,
			"SELECT count(*)::text FROM keys WHERE restrictions <> '{}'", "ALTER TABLE keys DROP COLUMN restrictions"},
	} {
		t.Run(c.name, func(t *testing.T) {
			url, db := emptyDatabase(t, oldTables, c.set)
			err := startStore(url)
			if err == nil || !strings.Contains(err.Error(), c.byHand) || !strings.Contains(err.Error(), "PUT /api/rules") {
				t.Fatalf("got %v", err)
			}
			if n := read(t, db, c.kept); n != "1" {
				t.Errorf("%s rows are left, want 1", n)
			}
			// The earlier program must still find the database as it left it.
			if made := read(t, db, "SELECT concat(to_regclass('schema_versions'), to_regclass('rules'))"); made != "" {
				t.Errorf("the refused start left %s", made)
			}
			if _, err := db.Exec(context.Background(), c.byHand); err != nil {
				t.Fatal(err)
			}
			if err := startStore(url); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestUpgradeWithNothingToLose(t *testing.T) {
	url, db := emptyDatabase(t, oldTables, oldRestrictions)
	if err := startStore(url); err != nil {
		t.Fatal(err)
	}
	left := read(t, db, `SELECT concat(to_regclass('fallbacks'), (SELECT column_name FROM information_schema.columns
		WHERE table_schema = current_schema AND table_name = 'keys' AND column_name = 'restrictions'))`)
	if left != "" {
		t.Errorf("the upgrade left %s", left)
	}
	if name := read(t, db, "SELECT name FROM keys WHERE allow_model_fallback"); name != "interviews" {
		t.Errorf("the key is now %q", name)
	}
}

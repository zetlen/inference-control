-- Applied at every start, so each statement must be safe to run again.
CREATE TABLE IF NOT EXISTS backends (
    name           text PRIMARY KEY,
    base_url       text NOT NULL,
    credential_env text NOT NULL,
    auth           text NOT NULL,
    formats        text[] NOT NULL,
    check_models   jsonb NOT NULL,
    estimate       jsonb NOT NULL,
    prices         jsonb NOT NULL,
    position       int NOT NULL,
    checked_at     timestamptz NOT NULL,
    check_error    text NOT NULL DEFAULT ''
);

-- The rules as the administrator wrote them, in one row, with the chains read from them.
CREATE TABLE IF NOT EXISTS rules (
    one       boolean PRIMARY KEY DEFAULT true CHECK (one),
    kdl       text NOT NULL,
    fallbacks jsonb NOT NULL
);

-- The named sets of restrictions in the rules. A key refers to one, so one in use cannot be removed.
CREATE TABLE IF NOT EXISTS rule_sets (
    name         text PRIMARY KEY,
    restrictions jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS keys (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       text NOT NULL,
    hash       bytea NOT NULL UNIQUE,
    limits     jsonb NOT NULL,
    backends   text[] NOT NULL,
    models     text[] NOT NULL,
    created_at           timestamptz NOT NULL,
    expires_at           timestamptz,
    revoked_at           timestamptz,
    allow_model_fallback boolean NOT NULL DEFAULT true,
    allow_paid_fallback  boolean NOT NULL DEFAULT false,
    rules                text REFERENCES rule_sets
);
ALTER TABLE keys ADD COLUMN IF NOT EXISTS allow_model_fallback boolean NOT NULL DEFAULT true;
ALTER TABLE keys ADD COLUMN IF NOT EXISTS allow_paid_fallback boolean NOT NULL DEFAULT false;
ALTER TABLE keys ADD COLUMN IF NOT EXISTS rules text REFERENCES rule_sets;
ALTER TABLE keys DROP COLUMN IF EXISTS restrictions;

DROP TABLE IF EXISTS fallbacks;

-- One row per call. A row starts with the most the call could use, and gets what it did use when the
-- call ends. A call whose end is never seen, such as one running when the program stops, keeps counting
-- the most it could use.
CREATE TABLE IF NOT EXISTS calls (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    key_id       bigint REFERENCES keys,
    started_at   timestamptz NOT NULL,
    ended_at     timestamptz,
    format       text NOT NULL,
    model_asked  text NOT NULL,
    model_sent   text NOT NULL,
    model_answered text NOT NULL DEFAULT '',
    backend      text NOT NULL,
    program      text NOT NULL,
    status       int NOT NULL DEFAULT 0,
    input_tokens bigint NOT NULL DEFAULT 0,
    cache_read_tokens  bigint NOT NULL DEFAULT 0,
    cache_write_tokens    bigint NOT NULL DEFAULT 0,
    cache_write_1h_tokens bigint NOT NULL DEFAULT 0,
    output_tokens         bigint NOT NULL DEFAULT 0,
    web_searches          bigint NOT NULL DEFAULT 0,
    speed                 text NOT NULL DEFAULT '',
    inference_geo         text NOT NULL DEFAULT '',
    -- What counts against the key's limits. Dollars are in billionths, so a limit never meets a float.
    tokens       bigint NOT NULL,
    cost_nano    bigint NOT NULL,
    cost_source  text NOT NULL
);
ALTER TABLE calls ADD COLUMN IF NOT EXISTS cache_write_1h_tokens bigint NOT NULL DEFAULT 0;
ALTER TABLE calls ADD COLUMN IF NOT EXISTS web_searches bigint NOT NULL DEFAULT 0;
ALTER TABLE calls ADD COLUMN IF NOT EXISTS speed text NOT NULL DEFAULT '';
ALTER TABLE calls ADD COLUMN IF NOT EXISTS inference_geo text NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS calls_key_started ON calls (key_id, started_at);

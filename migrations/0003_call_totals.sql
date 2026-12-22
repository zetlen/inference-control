-- What /metrics counts, added up as calls are settled, so that reading it does not read calls. key_id is
-- null for a backend check. It does not reference keys, because the check of a reference would make
-- settling a call wait while another call of the key is held. The sums are numeric, because one call's
-- cost can be as large as a bigint holds, and adding it up must never stop the call from settling.
CREATE TABLE call_totals (
    backend     text NOT NULL,
    format      text NOT NULL,
    key_id      bigint,
    status      int NOT NULL,
    cost_source text NOT NULL,
    calls                 bigint NOT NULL,
    input_tokens          numeric NOT NULL,
    cache_read_tokens     numeric NOT NULL,
    cache_write_tokens    numeric NOT NULL,
    cache_write_1h_tokens numeric NOT NULL,
    output_tokens         numeric NOT NULL,
    cost_nano             numeric NOT NULL,
    UNIQUE NULLS NOT DISTINCT (backend, format, key_id, status, cost_source)
);

-- A program of the earlier version could settle a call while the calls are added up.
LOCK TABLE calls IN SHARE MODE;

INSERT INTO call_totals
SELECT backend, format, key_id, status, cost_source, count(*), sum(input_tokens), sum(cache_read_tokens),
    sum(cache_write_tokens), sum(cache_write_1h_tokens), sum(output_tokens), sum(cost_nano)
FROM calls WHERE ended_at IS NOT NULL
GROUP BY backend, format, key_id, status, cost_source;

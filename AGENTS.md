# AGENTS.md

inference-control is one address for every AI model its owner uses, with a key and limits for each
caller. `docs/spec.md` holds the rules it keeps and the reasons. Read it first.

## Facts

- License: GNU GPL, version 3 or later. Do not copy in code from a project with other owners.
- Version: below 1.0.0, so no backwards compatibility. The git tags name the releases.
- Forge: GitHub `zetlen/inference-control` with `gh`. Work lands through pull requests.
- Merge gate: `make test`. It runs gofmt, vet through its dependency `make check`, and the tests. CI runs the same command.
- Hooks: lefthook, installed by `lefthook install`.
- Test prerequisites: Docker, for a Postgres that `make test` starts and removes. Set
  `IC_TEST_DATABASE_URL` to use another one.
- Reaches money: a running server spends from the accounts of its backends. The tests use fake ones.

## Non-negotiables

1. Change nothing in a request body but the model's name. Re-encoding the JSON changes bytes that the
   prompt cache is keyed on, and the caller pays full price with no error anywhere.
2. Hold the most a call could use before it is sent, in the same transaction that locks the key. Otherwise
   calls sent at once each see the same room under the limit.
3. Count a call whose use is unknown as the most it could use. Counting it as nothing lets a caller
   spend without limit by hanging up.
4. Keep the text of requests and answers out of the log and the database.
5. Store a credential of a backend nowhere. A backend names the environment variable that holds it.

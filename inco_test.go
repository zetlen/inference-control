package main

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/zetlen/inference-control/internal/inco"
)

// inco runs the administrator's command line against the test server and returns what it printed.
func (x *setup) inco(args ...string) string {
	x.t.Helper()
	env := map[string]string{"INCO_URL": x.url, "INCO_TOKEN": testAdmin}
	var out, errs bytes.Buffer
	if code := inco.Run(args, func(n string) string { return env[n] }, x.now(), &out, &errs); code != 0 {
		x.t.Fatalf("inco %s: exit %d: %s", strings.Join(args, " "), code, errs.String())
	}
	// Columns are padded to line up, and the tests read the words.
	lines := strings.Split(out.String(), "\n")
	for i, l := range lines {
		lines[i] = strings.Join(strings.Fields(l), " ")
	}
	return strings.Join(lines, "\n")
}

func TestAnAdministratorCanResetAKeyThatUsedUpItsLimit(t *testing.T) {
	x := start(t, answer)
	k := x.key(`{"name":"runaway","limits":[{"period":"day","usd":9,"calls":1}]}`)
	x.callAs("the first call", k, opus, 200, "")
	x.callAs("a call over the limit", k, opus, 429, fmt.Sprint(12*60*60+1))

	if out := x.inco("keys"); !strings.Contains(out, "1 runaway active $9.00 and 1 call a day") {
		t.Errorf("inco keys printed:\n%s", out)
	}
	if out := x.inco("usage", "runaway"); !strings.Contains(out, "day 1 call 1 call 0 calls") {
		t.Errorf("inco usage printed:\n%s", out)
	}

	x.pass(time.Second)
	if out := x.inco("reset", "runaway"); !strings.Contains(out, "day 0 calls 1 call 1 call") {
		t.Errorf("inco reset printed:\n%s", out)
	}
	x.callAs("a call after the reset", k, opus, 200, "")
	x.callAs("a second call after the reset", k, opus, 429, fmt.Sprint(12*60*60))
	var made int
	for _, c := range x.calls() {
		if c.KeyID != nil {
			made++
		}
	}
	if made != 2 {
		t.Errorf("the key has %d records of calls, and the reset should keep the one before it", made)
	}
	if out := x.inco("usage", "runaway"); !strings.Contains(out, "counting calls since") {
		t.Errorf("inco usage after a reset printed:\n%s", out)
	}
}

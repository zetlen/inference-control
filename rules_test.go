package main

import (
	"fmt"
	"strings"
	"testing"
)

const someRules = `// Why each chain is in this order.
fallback "anthropic/claude-opus-5-5" {
  try "openrouter/claude-sonnet-5-5"
  /-try claude-haiku-5-5
  try gpt-6.1-terra // Last resort.
}
fallback "fake/*" { try claude-sonnet-5-5 }
fallback default {
  try claude-sonnet-5-5
}
rules interviews {
  block web_search
  max-request-bytes 2_000_000
  max-output-tokens 16000
  max-in-flight 8
}
`

func TestRulesAreKeptAsTheyWereWritten(t *testing.T) {
	x := start(t, answer)
	if got := x.admin("GET", "/api/rules", "", 200); got != "" {
		t.Errorf("a new gateway has the rules %q", got)
	}
	const read = `{"fallbacks":{"anthropic/claude-opus-5-5":["openrouter/claude-sonnet-5-5","gpt-6.1-terra"],"default":["claude-sonnet-5-5"],"fake/*":["claude-sonnet-5-5"]},` +
		`"rules":{"interviews":{"block":["web_search"],"max-request-bytes":2000000,"max-output-tokens":16000,"max-in-flight":8}}}`
	if got := strings.TrimSpace(x.admin("PUT", "/api/rules", someRules, 200)); got != read {
		t.Errorf("the rules were read as\n%s\nwant\n%s", got, read)
	}
	if got := x.admin("GET", "/api/rules", "", 200); got != someRules {
		t.Errorf("the rules came back as %q", got)
	}
	x.admin("DELETE", "/api/rules", "", 200)
	if got := x.admin("GET", "/api/rules", "", 200); got != "" {
		t.Errorf("after they were removed, the rules are %q", got)
	}
	if resp, _ := x.do("PUT", "/api/rules", x.key(roomy), someRules); resp.StatusCode != 401 {
		t.Errorf("a caller's key could set the rules: %d", resp.StatusCode)
	}
}

func TestRulesWithAMistakeAreRefusedWithItsLine(t *testing.T) {
	x := start(t, answer)
	x.admin("PUT", "/api/rules", someRules, 200)
	for _, c := range []struct{ what, rules, says string }{
		{"nothing", "", "no rules"},
		{"a file whose line breaks curl removed", "// All of it. fallback default { try a }", "--data-binary"},
		{"JSON", `{"fallbacks":{"default":["a"]}}`, "rules:1:1"},
		{"a name with a slash and no quotes", "fallback default {\n  try openrouter/a\n}", "needs quotes"},
		{"a block that does not end", "fallback default {\n  try a\n", "rules:"},
		{"a name that is not UTF-8", "fallback \"a\xff\" { try b }", "UTF-8"},
		{"blocks in blocks without end", strings.Repeat("a{", 200_000), "braces"},
		{"an unknown rule", "\nfalback default { try a }", `Line 2 of the rules: "falback"`},
		{"an unknown step", "fallback default {\n  try a\n  tyr b\n}", `Line 3 of the rules: "tyr"`},
		{"no steps", "fallback default", "at least one try"},
		{"two models in a step", "fallback default { try a b }", "one name"},
		{"a step in a step", "fallback default { try a { try b } }", "block"},
		{"a step twice", "fallback default { try a; try a }", "already tries"},
		{"a step that is a pattern", `fallback default { try "fake/*" }`, "not a model"},
		{"a step with two slashes", `fallback default { try "a/b/c" }`, "not a model"},
		{"a step that is a number", "fallback default { try 7 }", "not numbers"},
		{"a step with a property", "fallback default { try a when=b }", "property"},
		{"a step with a type", "fallback default { try (x)a }", "type"},
		{"a fallback for nothing", "fallback { try a }", "one name"},
		{"a fallback for a name with a space", `fallback "a b" { try a }`, "not a model"},
		{"a fallback for a name with a hidden character", `fallback "a\u{0}" { try a }`, "not a model"},
		{"a fallback for a backend that is not there", `fallback "nowhere/*" { try a }`, "no backend"},
		{"a fallback twice", "fallback a { try b }\nfallback a { try c }", "Line 2 of the rules: there is already"},
		{"a set twice", "rules a { max-in-flight 1 }\nrules a { max-in-flight 1 }", "Line 2 of the rules: there are already"},
		{"an empty set", "rules a", "restrict nothing"},
		{"a set with a name in capitals", "rules A { max-in-flight 1 }", "lowercase"},
		{"an unknown restriction", "rules a {\n  blocks images\n}", `Line 2 of the rules: "blocks"`},
		{"a restriction twice", "rules a { max-in-flight 1; max-in-flight 2 }", "already have"},
		{"an unknown feature", "rules a { block web_serach }", "web_serach"},
		{"a kind of content", "rules a { block web_search images }", "images"},
		{"no feature", "rules a { block }", "block needs web_search"},
		{"a cap of zero", "rules a { max-in-flight 0 }", "above zero"},
		{"a cap that is not whole", "rules a { max-output-tokens 1.5 }", "above zero"},
		{"a cap in quotes", `rules a { max-request-bytes "5" }`, "above zero"},
		{"a cap that is too large", "rules a { max-request-bytes 99999999999999999999 }", "above zero"},
	} {
		if got := x.admin("PUT", "/api/rules", c.rules, 400); !strings.Contains(got, strings.ReplaceAll(c.says, `"`, `\"`)) {
			t.Errorf("%s: the refusal does not say %q: %s", c.what, c.says, got)
		}
	}
	if got := x.admin("GET", "/api/rules", "", 200); got != someRules {
		t.Errorf("rules that were refused changed the rules to %q", got)
	}
}

func TestAKeyObeysTheRulesItRefersTo(t *testing.T) {
	x := start(t, answer)
	x.admin("PUT", "/api/rules", "rules quiet { block web_search }", 200)
	k := x.key(roomy)
	id := tokKeyID(t, x, k)
	path := fmt.Sprintf("/api/keys/%d/rules", id)
	expect := func(when string, want int) {
		t.Helper()
		if resp, b := x.do("POST", pathResponses, k, `{"model":"gpt-6.1-terra","tools":[{"type":"web_search"}],"input":"hi"}`); resp.StatusCode != want {
			t.Errorf("%s: got %d %s, want %d", when, resp.StatusCode, b, want)
		}
	}
	expect("a key with no rules", 200)
	x.admin("PUT", path, `"quiet"`, 200)
	expect("the same key after it is given rules", 403)
	if list := x.admin("GET", "/api/keys", "", 200); !strings.Contains(list, `"rules":"quiet"`) {
		t.Errorf("the list of keys is %s", list)
	}
	for _, body := range []string{`"nowhere"`, `{"block":["web_search"]}`, ``} {
		x.admin("PUT", path, body, 400)
	}
	x.admin("PUT", "/api/keys/999999/rules", `"quiet"`, 404)
	x.admin("PUT", "/api/rules", "rules quiet { max-in-flight 8 }", 200)
	expect("after its rules change", 200)
	x.admin("PUT", "/api/rules", "rules quiet { block web_search }", 200)

	// Without its rules the key would be restricted by nothing.
	used := fmt.Sprintf("quiet (key %d)", id)
	if got := x.admin("PUT", "/api/rules", "rules loud { block web_search }", 400); !strings.Contains(got, used) {
		t.Errorf("the refusal does not name the key: %s", got)
	}
	x.admin("DELETE", "/api/rules", "", 400)
	expect("after its rules could not be removed", 403)

	x.admin("PUT", path, `null`, 200)
	expect("after its rules are lifted", 200)
	x.admin("PUT", path, `"quiet"`, 200)
	x.admin("DELETE", fmt.Sprintf("/api/keys/%d", id), "", 200)
	x.admin("DELETE", "/api/rules", "", 200) // a revoked key does not keep them
}

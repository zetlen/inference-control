package main

import (
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"unicode"

	"github.com/calico32/kdl-go"
)

// rules is what an administrator writes in KDL: the fallback chains, and the named sets of restrictions
// that keys refer to.
type rules struct {
	Fallbacks map[string][]string     `json:"fallbacks"` // the model that failed -> the models to try, in order
	Sets      map[string]restrictions `json:"rules"`
}

// maxBraces bounds how deep a document can nest. The parser calls itself for each level, and running out
// of stack would end the program.
const maxBraces = 10_000

// parseRules reads a document and refuses whatever it does not know, because a misspelt rule must not be
// left out without a word.
func parseRules(text string, have []backend) (rules, error) {
	out := rules{Fallbacks: map[string][]string{}, Sets: map[string]restrictions{}}
	if strings.Count(text, "{") > maxBraces {
		return out, bad("The rules have more than %d braces.", maxBraces)
	}
	doc, err := kdl.ParseNamedString("rules", text, kdl.WithVersion(kdl.Version2))
	if err != nil {
		return out, bad("Cannot read the rules: %v. A name with a slash needs quotes.", err)
	}
	for _, n := range doc.Nodes {
		switch n.Name() {
		case "fallback":
			match, targets, err := parseFallback(n, have)
			if err != nil {
				return out, err
			}
			if _, twice := out.Fallbacks[match]; twice {
				return out, badLine(n, "there is already a fallback for %q", match)
			}
			out.Fallbacks[match] = targets
		case "rules":
			name, set, err := parseSet(n)
			if err != nil {
				return out, err
			}
			if _, twice := out.Sets[name]; twice {
				return out, badLine(n, "there are already rules called %q", name)
			}
			out.Sets[name] = set
		default:
			return out, badLine(n, "%q is not known here. Use fallback or rules", n.Name())
		}
	}
	// curl's -d option removes line breaks, and then a comment on the first line takes in every rule.
	if len(doc.Nodes) == 0 {
		return out, bad("The body has no rules. With curl, send a file with --data-binary, because -d removes its line breaks. To remove all rules, use DELETE.")
	}
	return out, nil
}

func badLine(n *kdl.Node, format string, a ...any) error {
	return bad("Line %d of the rules: %s.", n.Location().Line, fmt.Sprintf(format, a...))
}

// plain refuses what no rule uses: a type annotation and a property.
func plain(n *kdl.Node) error {
	_, typed := n.TypeAnnotation()
	for _, v := range n.Arguments() {
		_, t := v.TypeAnnotation()
		typed = typed || t
	}
	if typed {
		return badLine(n, "%s cannot have a type in parentheses", n.Name())
	}
	if len(n.Properties()) > 0 {
		return badLine(n, "%s cannot have a property such as a=b", n.Name())
	}
	return nil
}

// leaf refuses a node with a block of its own.
func leaf(n *kdl.Node) error {
	if len(n.Children().Nodes) > 0 {
		return badLine(n, "%s cannot have a block", n.Name())
	}
	return plain(n)
}

// words returns the values of a node, which must be text.
func words(n *kdl.Node) ([]string, error) {
	var out []string
	for _, v := range n.Arguments() {
		s, ok := v.RawValue().(string)
		if !ok {
			return nil, badLine(n, "%s takes names, not numbers or #keywords. Put quotes around a name that looks like one", n.Name())
		}
		out = append(out, s)
	}
	return out, nil
}

func oneWord(n *kdl.Node, what string) (string, error) {
	w, err := words(n)
	if err == nil && len(w) != 1 {
		err = badLine(n, "%s takes one name, %s", n.Name(), what)
	}
	if err != nil {
		return "", err
	}
	return w[0], nil
}

func validFallbackModelOrRef(s string) bool {
	if s == "" || strings.Contains(s, "*") || strings.ContainsFunc(s, func(r rune) bool { return unicode.IsSpace(r) || unicode.IsControl(r) }) {
		return false
	}
	if strings.Count(s, "/") > 1 {
		return false
	}
	if first, rest, ok := strings.Cut(s, "/"); ok {
		return first != "" && rest != ""
	}
	return true
}

func parseFallback(n *kdl.Node, have []backend) (match string, targets []string, err error) {
	if err := plain(n); err != nil {
		return "", nil, err
	}
	if match, err = oneWord(n, "the model that failed, backend/* or default"); err != nil {
		return "", nil, err
	}
	if name, any := strings.CutSuffix(match, "/*"); any {
		if !slices.ContainsFunc(have, func(b backend) bool { return b.Name == name }) {
			return "", nil, badLine(n, "there is no backend %q", name)
		}
	} else if !validFallbackModelOrRef(match) {
		return "", nil, badLine(n, "%q is not a model, backend/model, backend/* or default", match)
	}
	for _, try := range n.Children().Nodes {
		if try.Name() != "try" {
			return "", nil, badLine(try, "%q is not known in a fallback. Use try", try.Name())
		}
		if err := leaf(try); err != nil {
			return "", nil, err
		}
		target, err := oneWord(try, "a model or backend/model")
		if err != nil {
			return "", nil, err
		}
		if !validFallbackModelOrRef(target) {
			return "", nil, badLine(try, "%q is not a model or backend/model", target)
		}
		if contains(targets, target) {
			return "", nil, badLine(try, "this fallback already tries %q", target)
		}
		targets = append(targets, target)
	}
	if len(targets) == 0 {
		return "", nil, badLine(n, "the fallback for %q needs at least one try", match)
	}
	return match, targets, nil
}

func parseSet(n *kdl.Node) (name string, set restrictions, err error) {
	if err := plain(n); err != nil {
		return "", set, err
	}
	if name, err = oneWord(n, "which keys refer to"); err != nil {
		return "", set, err
	}
	if !backendName.MatchString(name) {
		return "", set, badLine(n, "the name %q can only have lowercase letters, digits and hyphens", name)
	}
	seen := map[string]bool{}
	for _, c := range n.Children().Nodes {
		if err := leaf(c); err != nil {
			return "", set, err
		}
		if seen[c.Name()] {
			return "", set, badLine(c, "these rules already have %s", c.Name())
		}
		seen[c.Name()] = true
		switch c.Name() {
		case "block":
			set.Block, err = words(c)
			if err == nil && len(set.Block) == 0 {
				err = badLine(c, "block needs at least one of %s", strings.Join(features, ", "))
			}
			for _, f := range set.Block {
				if !contains(features, f) {
					err = badLine(c, "%q cannot be blocked. Use %s", f, strings.Join(features, ", "))
				}
			}
		case "max-request-bytes":
			set.MaxRequestBytes, err = count(c)
		case "max-output-tokens":
			set.MaxOutputTokens, err = count(c)
		case "max-in-flight":
			set.MaxInFlight, err = count(c)
		default:
			err = badLine(c, "%q is not known in rules. Use block, max-request-bytes, max-output-tokens or max-in-flight", c.Name())
		}
		if err != nil {
			return "", set, err
		}
	}
	if len(seen) == 0 {
		return "", set, badLine(n, "the rules %q are empty, so they would restrict nothing", name)
	}
	return name, set, nil
}

func count(n *kdl.Node) (*int64, error) {
	if args := n.Arguments(); len(args) == 1 {
		if v, ok := args[0].RawValue().(int); ok && v > 0 {
			i := int64(v)
			return &i, nil
		}
	}
	return nil, badLine(n, "%s takes one whole number above zero", n.Name())
}

func (s *server) putRules(r *http.Request) (int, any, error) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return 0, nil, bad("Cannot read the body: %v", err)
	}
	have, err := s.store.backends(r.Context())
	if err != nil {
		return 0, nil, err
	}
	parsed, err := parseRules(string(body), have)
	if err != nil {
		return 0, nil, err
	}
	return 200, parsed, s.store.setRules(r.Context(), string(body), parsed)
}

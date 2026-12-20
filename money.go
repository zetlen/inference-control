package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/big"
)

// usd is an amount in billionths of a dollar. One token of the cheapest models costs less than a
// millionth.
type usd int64

const nanoPerDollar = 1_000_000_000

// parseUSD reads a decimal exactly and rounds it up, so a cost is never counted as less than it is.
func parseUSD(s string) (usd, error) {
	r, ok := new(big.Rat).SetString(s)
	if !ok || r.Sign() < 0 {
		return 0, fmt.Errorf("%q is not an amount of dollars", s)
	}
	return ceil(r.Mul(r, big.NewRat(nanoPerDollar, 1)))
}

func ceil(r *big.Rat) (usd, error) {
	n := new(big.Int).Add(r.Num(), new(big.Int).Sub(r.Denom(), big.NewInt(1)))
	n.Div(n, r.Denom())
	if !n.IsInt64() {
		return 0, fmt.Errorf("the amount is too large")
	}
	return usd(n.Int64()), nil
}

func (u usd) String() string {
	return new(big.Rat).SetFrac64(int64(u), nanoPerDollar).FloatString(9)
}

func (u usd) MarshalJSON() ([]byte, error) { return []byte(u.String()), nil }

func (u *usd) UnmarshalJSON(b []byte) error {
	var n json.Number
	if err := json.Unmarshal(b, &n); err != nil {
		return err
	}
	v, err := parseUSD(n.String())
	*u = v
	return err
}

// defaultWebSearchFee is Anthropic's published fee ($10 per 1,000 searches) when a paid model's price
// omits web_search.
const defaultWebSearchFee usd = 10_000_000

// priceOverride replaces parts of a model's price when a condition such as prompt length matches.
// Absent fields inherit the base price.
type priceOverride struct {
	MinPromptTokens *int64 `json:"min_prompt_tokens,omitempty"`
	Input           *usd   `json:"input,omitempty"`
	CacheRead       *usd   `json:"cache_read,omitempty"`
	CacheWrite      *usd   `json:"cache_write,omitempty"`
	CacheWrite1h    *usd   `json:"cache_write_1h,omitempty"`
	Output          *usd   `json:"output,omitempty"`
}

// price is what a model costs, in dollars per million tokens, plus per-use fees such as web search.
type price struct {
	Input        usd             `json:"input"`
	CacheRead    usd             `json:"cache_read"`
	CacheWrite   usd             `json:"cache_write"`
	CacheWrite1h usd             `json:"cache_write_1h,omitempty"`
	Output       usd             `json:"output"`
	WebSearch    usd             `json:"web_search,omitempty"`
	Overrides    []priceOverride `json:"overrides,omitempty"`
}

// UnmarshalJSON defaults omitted cache prices to the input rate on a paid price so an incomplete price
// never treats cached tokens as free, while {} remains explicitly free.
func (p *price) UnmarshalJSON(b []byte) error {
	var raw struct {
		Input        *usd            `json:"input"`
		CacheRead    *usd            `json:"cache_read"`
		CacheWrite   *usd            `json:"cache_write"`
		CacheWrite1h *usd            `json:"cache_write_1h"`
		Output       *usd            `json:"output"`
		WebSearch    *usd            `json:"web_search"`
		Overrides    []priceOverride `json:"overrides"`
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&raw); err != nil {
		return err
	}
	var out price
	if raw.Input != nil {
		out.Input = *raw.Input
	}
	if raw.Output != nil {
		out.Output = *raw.Output
	}
	if raw.CacheRead != nil {
		out.CacheRead = *raw.CacheRead
	} else {
		out.CacheRead = out.Input
	}
	if raw.CacheWrite != nil {
		out.CacheWrite = *raw.CacheWrite
	} else {
		out.CacheWrite = out.Input
	}
	if raw.CacheWrite1h != nil {
		out.CacheWrite1h = *raw.CacheWrite1h
	} else if out.Input > 0 || out.CacheWrite > 0 {
		// Anthropic prices 1-hour cache writes at 2x base input; never fall back to the 5-minute rate.
		out.CacheWrite1h = max(out.CacheWrite, doubleUSD(out.Input))
	}
	if raw.WebSearch != nil {
		out.WebSearch = *raw.WebSearch
	}
	for _, ov := range raw.Overrides {
		if ov.MinPromptTokens != nil && *ov.MinPromptTokens < 0 {
			return fmt.Errorf("min_prompt_tokens cannot be below zero")
		}
	}
	out.Overrides = raw.Overrides
	*p = out
	return nil
}

func doubleUSD(u usd) usd {
	if u > (1<<63-1)/2 {
		return 1<<63 - 1
	}
	return u * 2
}

func addUSD(a, b usd) usd {
	if a > (1<<63-1)-b {
		return 1<<63 - 1
	}
	return a + b
}

func (p price) write1h() usd { return max(p.CacheWrite, p.CacheWrite1h) }

func (p price) webSearchFee() usd {
	if p.WebSearch > 0 {
		return p.WebSearch
	}
	if p.free() {
		return 0
	}
	return defaultWebSearchFee
}

func (p price) free() bool {
	if p.Input != 0 || p.CacheRead != 0 || p.CacheWrite != 0 || p.CacheWrite1h != 0 || p.Output != 0 || p.WebSearch != 0 {
		return false
	}
	for _, ov := range p.Overrides {
		if (ov.Input != nil && *ov.Input != 0) ||
			(ov.CacheRead != nil && *ov.CacheRead != 0) ||
			(ov.CacheWrite != nil && *ov.CacheWrite != 0) ||
			(ov.CacheWrite1h != nil && *ov.CacheWrite1h != 0) ||
			(ov.Output != nil && *ov.Output != 0) {
			return false
		}
	}
	return true
}

// forPrompt applies the highest matching min_prompt_tokens override to p.
func (p price) forPrompt(promptTokens int64) price {
	var match *priceOverride
	for i := range p.Overrides {
		ov := &p.Overrides[i]
		if ov.MinPromptTokens != nil && promptTokens > *ov.MinPromptTokens {
			if match == nil || *ov.MinPromptTokens >= *match.MinPromptTokens {
				match = ov
			}
		}
	}
	if match == nil {
		return p
	}
	tier := p
	if match.Input != nil {
		tier.Input = *match.Input
	}
	if match.CacheRead != nil {
		tier.CacheRead = *match.CacheRead
	}
	if match.CacheWrite != nil {
		tier.CacheWrite = *match.CacheWrite
	}
	if match.CacheWrite1h != nil {
		tier.CacheWrite1h = *match.CacheWrite1h
	} else if match.Input != nil {
		tier.CacheWrite1h = max(tier.CacheWrite, doubleUSD(*match.Input))
	}
	if match.Output != nil {
		tier.Output = *match.Output
	}
	return tier
}

// dearest returns a single-tier price covering the highest token rate across base pricing, 1-hour cache
// writes, and every pricing override, so a hold never underestimates what a call can cost.
func (p price) dearest() price {
	in := max(p.Input, p.CacheRead, p.CacheWrite, p.write1h())
	out := p.Output
	for _, ov := range p.Overrides {
		if ov.Input != nil {
			in = max(in, *ov.Input)
			if ov.CacheWrite1h == nil {
				in = max(in, doubleUSD(*ov.Input))
			}
		}
		if ov.CacheRead != nil {
			in = max(in, *ov.CacheRead)
		}
		if ov.CacheWrite != nil {
			in = max(in, *ov.CacheWrite)
		}
		if ov.CacheWrite1h != nil {
			in = max(in, *ov.CacheWrite1h)
		}
		if ov.Output != nil {
			out = max(out, *ov.Output)
		}
	}
	return price{Input: in, CacheRead: in, CacheWrite: in, CacheWrite1h: in, Output: out, WebSearch: p.WebSearch}
}

func maxDearest(a, b price) price {
	in := max(a.Input, b.Input)
	return price{Input: in, CacheRead: in, CacheWrite: in, CacheWrite1h: in, Output: max(a.Output, b.Output), WebSearch: max(a.WebSearch, b.WebSearch)}
}

func (p price) webSearchCost(n int64) usd {
	if n <= 0 {
		return 0
	}
	c := new(big.Int).Mul(big.NewInt(int64(p.webSearchFee())), big.NewInt(n))
	if !c.IsInt64() {
		return 1<<63 - 1
	}
	return usd(c.Int64())
}

func (p price) cost(u usage) usd {
	tier := p.forPrompt(u.promptTokens())
	w1h := min(max(u.CacheWrite1h, 0), max(u.CacheWrite, 0))
	w5m := max(u.CacheWrite, 0) - w1h
	sum := new(big.Int)
	for _, x := range [][2]int64{
		{int64(tier.Input), max(u.Input, 0)},
		{int64(tier.CacheRead), max(u.CacheRead, 0)},
		{int64(tier.CacheWrite), w5m},
		{int64(tier.write1h()), w1h},
		{int64(tier.Output), max(u.Output, 0)},
	} {
		sum.Add(sum, new(big.Int).Mul(big.NewInt(x[0]), big.NewInt(x[1])))
	}
	denom := big.NewInt(1_000_000)
	if u.Fast {
		sum.Mul(sum, big.NewInt(2))
	}
	if u.USGeo {
		sum.Mul(sum, big.NewInt(11))
		denom.Mul(denom, big.NewInt(10))
	}
	if u.WebSearches > 0 {
		fee := new(big.Int).Mul(big.NewInt(int64(p.webSearchFee())), big.NewInt(u.WebSearches))
		fee.Mul(fee, denom)
		sum.Add(sum, fee)
	}
	c, err := ceil(new(big.Rat).SetFrac(sum, denom))
	if err != nil {
		return 1<<63 - 1
	}
	return c
}

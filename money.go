package main

import (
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

// price is what a model costs, in dollars per million tokens.
type price struct {
	Input      usd `json:"input"`
	CacheRead  usd `json:"cache_read"`
	CacheWrite usd `json:"cache_write"`
	Output     usd `json:"output"`
}

func (p price) free() bool { return p == price{} }

func (p price) cost(u usage) usd {
	sum := new(big.Int)
	for _, x := range [][2]int64{{int64(p.Input), u.Input}, {int64(p.CacheRead), u.CacheRead}, {int64(p.CacheWrite), u.CacheWrite}, {int64(p.Output), u.Output}} {
		sum.Add(sum, new(big.Int).Mul(big.NewInt(x[0]), big.NewInt(x[1])))
	}
	c, err := ceil(new(big.Rat).SetFrac(sum, big.NewInt(1_000_000)))
	if err != nil {
		return 1<<63 - 1
	}
	return c
}

// highest is the most any input token can cost, which is what an estimate uses.
func (p price) highest() usd { return max(p.Input, p.CacheRead, p.CacheWrite) }

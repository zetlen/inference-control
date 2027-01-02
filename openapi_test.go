package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

var updateOpenAPI = flag.Bool("update", false, "write openapi.json")

const openAPIPath = "openapi.json"

type obj = map[string]any

var (
	usdType             = reflect.TypeFor[usd]()
	timeType            = reflect.TypeFor[time.Time]()
	snakeCasePattern    = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)
	muxRoutePattern     = regexp.MustCompile(`(?:mux\.HandleFunc|route)\("([A-Z]+) ([^"]+)"`)
	geminiPathPattern   = regexp.MustCompile(`rawPath == "(/v1beta/[^"]+)"`)
	geminiActionPattern = regexp.MustCompile(`action != "([a-zA-Z]+)"`)
)

// nonNullRefusedV1Fields are refused whenever non-null on /v1 inference endpoints.
var nonNullRefusedV1Fields = []string{
	"previous_response_id",
	"previous_message_id",
	"conversation",
	"prompt",
	"thread",
}

// alwaysRefusedV1Fields are refused whenever present on /v1 inference endpoints, including null.
var alwaysRefusedV1Fields = []string{
	"models",
}

func jsonFieldInfo(f reflect.StructField) (name string, omitempty, skip bool) {
	tag := f.Tag.Get("json")
	if tag == "-" {
		return "", false, true
	}
	parts := strings.Split(tag, ",")
	name = parts[0]
	if name == "" {
		name = f.Name
	}
	return name, slices.Contains(parts[1:], "omitempty"), false
}

func nullableSchema(s obj) obj {
	if t, ok := s["type"].(string); ok {
		cp := make(obj, len(s))
		for k, v := range s {
			cp[k] = v
		}
		cp["type"] = []string{t, "null"}
		return cp
	}
	return obj{"anyOf": []any{s, obj{"type": "null"}}}
}

func schemaForType(t reflect.Type, priceRef string, input bool) obj {
	if t == usdType {
		return obj{
			"type":        "number",
			"description": "Amount in USD with nanodollar precision, serialized with 9 decimal places in responses.",
		}
	}
	if t == timeType {
		return obj{"type": "string", "format": "date-time"}
	}
	switch t.Kind() {
	case reflect.Pointer:
		return nullableSchema(schemaForType(t.Elem(), priceRef, input))
	case reflect.Bool:
		return obj{"type": "boolean"}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return obj{"type": "integer"}
	case reflect.Float32, reflect.Float64:
		return obj{"type": "number"}
	case reflect.String:
		return obj{"type": "string"}
	case reflect.Slice, reflect.Array:
		items := schemaForType(t.Elem(), priceRef, input)
		if t.Elem() == reflect.TypeFor[priceOverride]() {
			items = obj{"$ref": "#/components/schemas/PriceOverride"}
		}
		if t.Elem() == reflect.TypeFor[limit]() {
			items = obj{"$ref": "#/components/schemas/Limit"}
		}
		if t.Elem() == reflect.TypeFor[keyLimitStatus]() {
			items = obj{"$ref": "#/components/schemas/KeyLimitStatus"}
		}
		if t.Elem() == reflect.TypeFor[listedModel]() {
			items = obj{"$ref": "#/components/schemas/ListedModel"}
		}
		return obj{"type": "array", "items": items}
	case reflect.Map:
		val := schemaForType(t.Elem(), priceRef, input)
		if t.Elem() == reflect.TypeFor[price]() {
			val = obj{"$ref": "#/components/schemas/" + priceRef}
		}
		if t.Elem() == reflect.TypeFor[restrictions]() {
			val = obj{"$ref": "#/components/schemas/Restrictions"}
		}
		return obj{"type": "object", "additionalProperties": val}
	case reflect.Struct:
		return structSchema(t, priceRef, input, nil, nil)
	default:
		panic(fmt.Sprintf("unsupported OpenAPI reflection type: %s", t))
	}
}

func structSchema(t reflect.Type, priceRef string, input bool, exclude []string, forceRequired []string) obj {
	props := obj{}
	required := []string{}
	addFields := func(st reflect.Type, walk func(reflect.Type)) {
		for i := range st.NumField() {
			f := st.Field(i)
			if f.Anonymous && f.Type.Kind() == reflect.Struct && f.Tag.Get("json") == "" {
				walk(f.Type)
				continue
			}
			if !f.IsExported() {
				continue
			}
			name, omitempty, skip := jsonFieldInfo(f)
			if skip || slices.Contains(exclude, name) {
				continue
			}
			var ps obj
			switch {
			case f.Type == reflect.TypeFor[*price]():
				ps = obj{"$ref": "#/components/schemas/" + priceRef}
			default:
				ft := f.Type
				if omitempty && ft.Kind() == reflect.Pointer {
					ps = schemaForType(ft.Elem(), priceRef, input)
				} else {
					ps = schemaForType(ft, priceRef, input)
				}
			}
			props[name] = ps
			if !omitempty && forceRequired == nil {
				required = append(required, name)
			}
		}
	}
	var walk func(reflect.Type)
	walk = func(st reflect.Type) { addFields(st, walk) }
	walk(t)

	if forceRequired != nil {
		required = slices.Clone(forceRequired)
	}
	slices.Sort(required)
	out := obj{
		"type":                 "object",
		"additionalProperties": false,
		"properties":           props,
	}
	if len(required) > 0 {
		out["required"] = required
	}
	return out
}

func refSchema(name string) obj {
	return obj{"$ref": "#/components/schemas/" + name}
}

func refHeader(name string) obj {
	return obj{"$ref": "#/components/headers/" + name}
}

func geminiAllowedTopFields() map[string]bool {
	out := make(map[string]bool, len(geminiTopFields)+len(geminiKeyMap))
	for k, v := range geminiTopFields {
		if v {
			out[k] = true
		}
	}
	for snake, camel := range geminiKeyMap {
		if geminiTopFields[camel] {
			out[snake] = true
		}
	}
	return out
}

func passthroughSchema(fieldSets []map[string]bool, refuseNonNull []string, refuseAlways []string, description string, modelRequired bool, backgroundFalseOnly bool) obj {
	names := map[string]bool{}
	for _, set := range fieldSets {
		for k := range set {
			names[k] = true
		}
	}
	for _, refused := range refuseNonNull {
		delete(names, refused)
	}
	for _, refused := range refuseAlways {
		delete(names, refused)
	}
	sorted := make([]string, 0, len(names))
	for k := range names {
		sorted = append(sorted, k)
	}
	slices.Sort(sorted)

	props := obj{}
	for _, k := range sorted {
		props[k] = obj{"description": "Passed through unchanged to the selected backend."}
	}
	if modelRequired {
		props["model"] = obj{
			"type":        "string",
			"minLength":   1,
			"description": "Model name or backend/model. Only this field's value may be rewritten to the backend's listed model ID.",
		}
	} else {
		props["model"] = obj{
			"type":        []string{"string", "null"},
			"description": "Optional Gemini model name; when present, it must match the model path parameter.",
		}
	}
	if backgroundFalseOnly {
		props["background"] = obj{
			"enum":        []any{false, nil},
			"description": "Background calls are refused when true because their usage cannot be counted.",
		}
	}
	for _, refused := range refuseNonNull {
		props[refused] = obj{
			"type":        "null",
			"description": "Refused with HTTP 400 when non-null.",
		}
	}
	for _, refused := range refuseAlways {
		props[refused] = obj{
			"not":         obj{},
			"description": "Refused with HTTP 400 whenever present, including null.",
		}
	}

	out := obj{
		"type":                 "object",
		"description":          description,
		"properties":           props,
		"additionalProperties": obj{"type": "null"},
	}
	if modelRequired {
		out["required"] = []string{"model"}
	}
	return out
}

func errorResponse(refName, description string) obj {
	return obj{
		"description": description,
		"content": obj{
			"application/json": obj{
				"schema": refSchema(refName),
			},
		},
	}
}

func v1ErrorResponses(codes ...int) obj {
	descriptions := map[int]string{
		400: "Invalid request, malformed JSON, unknown non-null field, or body parsing limit exceeded.",
		401: "Missing, unknown, revoked, or expired credentials.",
		402: "Key spending or token budget limit exceeded, or request exceeds the whole limit.",
		403: "Key restriction or model/backend permission denied.",
		404: "Requested resource or model does not exist.",
		405: "HTTP method not allowed on this endpoint.",
		415: "Compressed request body (Content-Encoding) is not accepted.",
		429: "Rate limit, max-in-flight cap, or per-key in-flight body memory cap exceeded.",
		500: "Unexpected gateway failure.",
		502: "No eligible backend answered successfully.",
		503: "Gateway in-flight body memory cap exceeded or database unavailable.",
	}
	out := obj{}
	for _, code := range codes {
		r := errorResponse("RefusalError", descriptions[code])
		if code == 429 || code == 503 {
			r["headers"] = obj{"Retry-After": refHeader("Retry-After")}
		}
		out[strconv.Itoa(code)] = r
	}
	return out
}

func geminiErrorResponses(codes ...int) obj {
	descriptions := map[int]string{
		400: "Invalid request, invalid path encoding, unsupported query parameter, unknown non-null field, cachedContent set, or body limit exceeded.",
		401: "Missing, unknown, revoked, or expired caller key.",
		402: "Key spending or token budget limit exceeded.",
		403: "Key restriction or model/backend permission denied.",
		404: "Unsupported Gemini endpoint or model not found.",
		405: "HTTP method not allowed on this Gemini endpoint.",
		415: "Compressed request body (Content-Encoding) is not accepted.",
		429: "Rate limit, max-in-flight cap, or per-key in-flight body memory cap exceeded.",
		500: "Unexpected gateway failure.",
		502: "No eligible Gemini backend answered successfully.",
		503: "Gateway in-flight body memory cap exceeded.",
	}
	out := obj{}
	for _, code := range codes {
		r := errorResponse("GeminiError", descriptions[code])
		if code == 429 || code == 503 {
			r["headers"] = obj{"Retry-After": refHeader("Retry-After")}
		}
		out[strconv.Itoa(code)] = r
	}
	return out
}

func mergeResponses(dst, src obj) obj {
	out := make(obj, len(dst)+len(src))
	for k, v := range dst {
		out[k] = v
	}
	for k, v := range src {
		out[k] = v
	}
	return out
}

func jsonResponse(schema obj, description string, headers obj) obj {
	r := obj{
		"description": description,
		"content": obj{
			"application/json": obj{"schema": schema},
		},
	}
	if len(headers) > 0 {
		r["headers"] = headers
	}
	return r
}

func inferenceDescription(base string, forwarded []string, tailRule string) string {
	return fmt.Sprintf(
		"%s Forwarded request headers: %s. Returned backend headers: %s. Body caps: %d bytes (%d MiB) per request, %d MiB per key in flight, %d MiB total in flight, nesting depth %d, and %d commas, arrays, and objects. %s",
		base,
		strings.Join(forwarded, ", "),
		strings.Join(returnedHeaders, ", "),
		maxBody,
		maxBody>>20,
		(maxBodies/keysThatFillBodies)>>20,
		maxBodies>>20,
		maxDepth,
		maxParts,
		tailRule,
	)
}

func buildOpenAPI() ([]byte, error) {
	formats := []string{formatAnthropic, formatResponses, formatChat, formatEmbeddings, formatGemini}
	authKinds := []string{"bearer", "x-api-key", "x-goog-api-key", "none"}
	periods := []string{"minute", "hour", "day", "month", "total"}
	costSources := []string{costReported, costSet, costListed, costOther, costBackend, costHeld, costNone}

	priceSchema := structSchema(reflect.TypeFor[price](), "Price", false, nil, nil)
	priceInputSchema := structSchema(reflect.TypeFor[price](), "PriceInput", true, nil, []string{})
	priceOverrideSchema := structSchema(reflect.TypeFor[priceOverride](), "PriceOverride", false, nil, nil)

	backendSchema := structSchema(reflect.TypeFor[backend](), "Price", false, nil, nil)
	backendProps := backendSchema["properties"].(obj)
	backendProps["auth"].(obj)["enum"] = authKinds
	backendProps["formats"].(obj)["items"].(obj)["enum"] = formats

	putBackendSchema := structSchema(
		reflect.TypeFor[backend](),
		"PriceInput",
		true,
		[]string{"name", "checked_at", "check_error"},
		[]string{"base_url", "credential_env", "formats", "check_models", "estimate"},
	)
	putBackendProps := putBackendSchema["properties"].(obj)
	putBackendProps["auth"].(obj)["enum"] = authKinds
	putBackendProps["formats"].(obj)["items"].(obj)["enum"] = formats
	putBackendProps["credential_env"].(obj)["description"] = "Environment variable name holding the backend credential. Must start with IC_CREDENTIAL_."
	putBackendProps["position"].(obj)["description"] = "Ordering priority when multiple backends serve a model; lower values are tried first."

	limitSchema := structSchema(reflect.TypeFor[limit](), "Price", false, nil, nil)
	limitSchema["properties"].(obj)["period"].(obj)["enum"] = periods

	keySchema := structSchema(reflect.TypeFor[key](), "Price", false, nil, nil)
	keyProps := keySchema["properties"].(obj)
	keyProps["backends"] = obj{"type": []string{"array", "null"}, "items": obj{"type": "string"}}
	keyProps["models"] = obj{"type": []string{"array", "null"}, "items": obj{"type": "string"}}

	createKeySchema := structSchema(
		reflect.TypeFor[createKeyRequest](),
		"Price",
		true,
		nil,
		[]string{"name", "limits"},
	)
	createKeyProps := createKeySchema["properties"].(obj)
	createKeyProps["backends"] = obj{"type": []string{"array", "null"}, "items": obj{"type": "string"}}
	createKeyProps["models"] = obj{"type": []string{"array", "null"}, "items": obj{"type": "string"}}
	createKeyProps["allow_paid_fallback"] = obj{"type": "boolean"}

	createdKeySchema := structSchema(reflect.TypeFor[createdKey](), "Price", false, nil, nil)
	createdKeyProps := createdKeySchema["properties"].(obj)
	createdKeyProps["backends"] = obj{"type": []string{"array", "null"}, "items": obj{"type": "string"}}
	createdKeyProps["models"] = obj{"type": []string{"array", "null"}, "items": obj{"type": "string"}}
	createdKeyProps["secret"].(obj)["description"] = "Caller key secret (ic-...). Returned only when the key is created."

	keyLimitStatusSchema := structSchema(reflect.TypeFor[keyLimitStatus](), "Price", false, nil, nil)
	keyLimitStatusSchema["properties"].(obj)["period"].(obj)["enum"] = periods

	keyStatusSchema := structSchema(reflect.TypeFor[keyStatus](), "Price", false, nil, nil)

	callSchema := structSchema(reflect.TypeFor[call](), "Price", false, nil, nil)
	callProps := callSchema["properties"].(obj)
	callProps["format"].(obj)["enum"] = formats
	callProps["cost_source"].(obj)["enum"] = costSources

	rulesSchema := structSchema(reflect.TypeFor[rules](), "Price", false, nil, nil)
	restrictionsSchema := structSchema(reflect.TypeFor[restrictions](), "Price", false, nil, nil)
	listedModelSchema := structSchema(reflect.TypeFor[listedModel](), "Price", false, nil, nil)
	listedModelSchema["properties"].(obj)["formats"].(obj)["items"].(obj)["enum"] = formats
	modelListResponseSchema := structSchema(reflect.TypeFor[modelListResponse](), "Price", false, nil, nil)

	schemas := obj{
		"Backend":           backendSchema,
		"PutBackendRequest": putBackendSchema,
		"Price":             priceSchema,
		"PriceInput":        priceInputSchema,
		"PriceOverride":     priceOverrideSchema,
		"Limit":             limitSchema,
		"Key":               keySchema,
		"CreateKeyRequest":  createKeySchema,
		"CreatedKey":        createdKeySchema,
		"KeyStatus":         keyStatusSchema,
		"KeyLimitStatus":    keyLimitStatusSchema,
		"Call":              callSchema,
		"Rules":             rulesSchema,
		"Restrictions":      restrictionsSchema,
		"ListedModel":       listedModelSchema,
		"ModelListResponse": modelListResponseSchema,
		"GeminiModelList": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"models"},
			"properties": obj{
				"models": obj{
					"type":  "array",
					"items": obj{"type": "object"},
				},
			},
		},
		"BackendsResponse": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"backends"},
			"properties": obj{
				"backends": obj{"type": "array", "items": refSchema("Backend")},
			},
		},
		"KeysResponse": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"keys"},
			"properties": obj{
				"keys": obj{"type": "array", "items": refSchema("Key")},
			},
		},
		"CallsResponse": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"calls"},
			"properties": obj{
				"calls": obj{"type": "array", "items": refSchema("Call")},
			},
		},
		"OkResponse": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"ok"},
			"properties": obj{
				"ok": obj{"type": "boolean", "const": true},
			},
		},
		"SetKeyRulesRequest": obj{
			"type":        []string{"string", "null"},
			"description": "Name of a rule set defined in KDL rules, or null to clear the key's rule set.",
		},
		"RefusalError": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"type", "error"},
			"properties": obj{
				"type": obj{"type": "string", "const": "error"},
				"error": obj{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"type", "message"},
					"properties": obj{
						"type":    obj{"type": "string"},
						"message": obj{"type": "string"},
					},
				},
			},
		},
		"GeminiError": obj{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"error"},
			"properties": obj{
				"error": obj{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"code", "message", "status"},
					"properties": obj{
						"code":    obj{"type": "integer"},
						"message": obj{"type": "string"},
						"status":  obj{"type": "string"},
					},
				},
			},
		},
		"AnthropicMessagesRequest": passthroughSchema(
			[]map[string]bool{fieldsEverywhere, knownFields[formatAnthropic], anthropicTopFields},
			nonNullRefusedV1Fields,
			alwaysRefusedV1Fields,
			"Anthropic Messages request passed through as raw bytes with only model rewritten. Backends that do not report costs additionally restrict non-null top-level fields to anthropicTopFields (refusing container, mcp_servers, and fieldsEverywhere-only fields unless null).",
			true,
			false,
		),
		"OpenAIResponsesRequest": passthroughSchema(
			[]map[string]bool{fieldsEverywhere, knownFields[formatResponses]},
			nonNullRefusedV1Fields,
			alwaysRefusedV1Fields,
			"OpenAI Responses request passed through as raw bytes with only model rewritten.",
			true,
			true,
		),
		"OpenAIChatRequest": passthroughSchema(
			[]map[string]bool{fieldsEverywhere, knownFields[formatChat]},
			nonNullRefusedV1Fields,
			alwaysRefusedV1Fields,
			"OpenAI Chat Completions request passed through as raw bytes with only model rewritten.",
			true,
			false,
		),
		"OpenAIEmbeddingsRequest": passthroughSchema(
			[]map[string]bool{fieldsEverywhere, knownFields[formatEmbeddings]},
			nonNullRefusedV1Fields,
			alwaysRefusedV1Fields,
			"OpenAI Embeddings request passed through as raw bytes with only model rewritten.",
			true,
			false,
		),
		"GeminiGenerateRequest": passthroughSchema(
			[]map[string]bool{geminiAllowedTopFields()},
			[]string{"cachedContent", "cached_content"},
			nil,
			"Google Gemini generateContent or streamGenerateContent request passed through as raw bytes. Accepts camelCase fields and their snake_case aliases from geminiKeyMap. Non-null cachedContent, non-null cached_content, and unknown non-null top-level fields return HTTP 400.",
			false,
			false,
		),
		"GeminiCountTokensRequest": obj{
			"type":        "object",
			"description": "Google Gemini countTokens request passed through as raw bytes. Non-null cachedContent and cached_content return HTTP 400.",
			"properties": obj{
				"cachedContent":  obj{"type": "null", "description": "Refused with HTTP 400 when non-null."},
				"cached_content": obj{"type": "null", "description": "Refused with HTTP 400 when non-null."},
			},
			"additionalProperties": true,
		},
	}

	adminSecurity := []obj{{"adminBearer": []string{}}}
	v1CallerSecurity := []obj{{"callerBearer": []string{}}, {"callerApiKey": []string{}}, {"callerGoogHeaderKey": []string{}}}
	geminiCallerSecurity := []obj{{"callerBearer": []string{}}, {"callerApiKey": []string{}}, {"callerGoogHeaderKey": []string{}}, {"callerGoogQueryKey": []string{}}}

	callHeaders := obj{
		"X-Inference-Control-Call":          refHeader("X-Inference-Control-Call"),
		"X-Inference-Control-Remaining-USD": refHeader("X-Inference-Control-Remaining-USD"),
		"X-Inference-Backend":               refHeader("X-Inference-Backend"),
		"X-Inference-Model":                 refHeader("X-Inference-Model"),
	}

	v1InferenceOp := func(opID, summary, reqSchema string, stream bool) obj {
		okResp := obj{
			"description": "Upstream backend response passed through unchanged with gateway headers added.",
			"headers":     callHeaders,
			"content": obj{
				"application/json": obj{"schema": obj{"type": "object"}},
			},
		}
		if stream {
			okResp["content"].(obj)["text/event-stream"] = obj{"schema": obj{"type": "string"}}
		}
		return obj{
			"operationId": opID,
			"tags":        []string{"inference"},
			"summary":     summary,
			"description": inferenceDescription("Pass-through inference call. Request body bytes are forwarded unchanged except for replacing model.", forwardedHeaders, "Unknown non-null top-level fields return HTTP 400; null values pass through."),
			"security":    v1CallerSecurity,
			"parameters": []obj{
				{
					"name":        "beta",
					"in":          "query",
					"required":    false,
					"description": "Optional beta parameter forwarded for Anthropic clients. Any other query parameter returns HTTP 400.",
					"schema":      obj{"type": "string"},
				},
			},
			"requestBody": obj{
				"required": true,
				"content": obj{
					"application/json": obj{"schema": refSchema(reqSchema)},
				},
			},
			"responses": mergeResponses(obj{"200": okResp}, v1ErrorResponses(400, 401, 402, 403, 404, 415, 429, 500, 502, 503)),
		}
	}

	geminiModelParam := obj{
		"name":        "model",
		"in":          "path",
		"required":    true,
		"description": "Gemini model ID without a models/ prefix.",
		"schema": obj{
			"type":      "string",
			"maxLength": 200,
			"pattern":   `^[a-zA-Z0-9]([a-zA-Z0-9._-]*[a-zA-Z0-9])?$`,
		},
	}

	geminiInferenceOp := func(opID, summary, reqSchema string, allowAltSSE bool, tailRule string) obj {
		params := []obj{geminiModelParam}
		if allowAltSSE {
			params = append(params, obj{
				"name":        "alt",
				"in":          "query",
				"required":    false,
				"description": "Set to sse to request server-sent events.",
				"schema":      obj{"type": "string", "const": "sse"},
			})
		}
		okContent := obj{
			"application/json": obj{"schema": obj{"type": "object"}},
		}
		if allowAltSSE {
			okContent["text/event-stream"] = obj{"schema": obj{"type": "string"}}
		}
		return obj{
			"operationId": opID,
			"tags":        []string{"inference"},
			"summary":     summary,
			"description": inferenceDescription("Pass-through Google Gemini call. Percent-encoded path characters and unsupported query parameters return HTTP 400.", geminiForwardedHeaders, tailRule),
			"security":    geminiCallerSecurity,
			"parameters":  params,
			"requestBody": obj{
				"required": true,
				"content": obj{
					"application/json": obj{"schema": refSchema(reqSchema)},
				},
			},
			"responses": mergeResponses(
				obj{"200": obj{"description": "Upstream Gemini response passed through unchanged with gateway headers added.", "headers": callHeaders, "content": okContent}},
				geminiErrorResponses(400, 401, 402, 403, 404, 405, 415, 429, 500, 502, 503),
			),
		}
	}

	paginationParams := []obj{
		{
			"name":        "before",
			"in":          "query",
			"required":    false,
			"description": "Return calls with an id lower than this value.",
			"schema":      obj{"type": "integer", "format": "int64"},
		},
		{
			"name":        "limit",
			"in":          "query",
			"required":    false,
			"description": "Maximum number of calls to return (1 to 1000). Values outside that range default to 100.",
			"schema":      obj{"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
		},
	}

	paths := obj{
		"/api/backends": obj{
			"get": obj{
				"operationId": "list_backends",
				"tags":        []string{"admin"},
				"summary":     "List backends",
				"description": "Returns all configured backends ordered by position and name.",
				"security":    adminSecurity,
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("BackendsResponse"), "Configured backends.", nil)},
					v1ErrorResponses(401, 500),
				),
			},
		},
		"/api/backends/{name}": obj{
			"put": obj{
				"operationId": "put_backend",
				"tags":        []string{"admin"},
				"summary":     "Create or replace a backend",
				"description": "Runs live checks for every format before saving. Refuses and saves nothing when discovery or any check fails.",
				"security":    adminSecurity,
				"parameters": []obj{
					{
						"name":     "name",
						"in":       "path",
						"required": true,
						"schema":   obj{"type": "string", "pattern": `^[a-z0-9][a-z0-9-]*$`},
					},
				},
				"requestBody": obj{
					"required": true,
					"content": obj{
						"application/json": obj{"schema": refSchema("PutBackendRequest")},
					},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("Backend"), "Saved backend after checks passed.", nil)},
					v1ErrorResponses(400, 401, 500),
				),
			},
			"delete": obj{
				"operationId": "delete_backend",
				"tags":        []string{"admin"},
				"summary":     "Delete a backend",
				"security":    adminSecurity,
				"parameters": []obj{
					{
						"name":     "name",
						"in":       "path",
						"required": true,
						"schema":   obj{"type": "string"},
					},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("OkResponse"), "Backend deleted.", nil)},
					v1ErrorResponses(401, 404, 500),
				),
			},
		},
		"/api/keys": obj{
			"get": obj{
				"operationId": "list_keys",
				"tags":        []string{"admin"},
				"summary":     "List caller keys",
				"description": "Returns all caller keys, including revoked and expired keys, without their secrets.",
				"security":    adminSecurity,
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("KeysResponse"), "Caller keys.", nil)},
					v1ErrorResponses(401, 500),
				),
			},
			"post": obj{
				"operationId": "create_key",
				"tags":        []string{"admin"},
				"summary":     "Create a caller key",
				"description": "Creates a caller key and returns its secret once. At least one usd or tokens limit for hour, day, month, or total is required.",
				"security":    adminSecurity,
				"requestBody": obj{
					"required": true,
					"content": obj{
						"application/json": obj{"schema": refSchema("CreateKeyRequest")},
					},
				},
				"responses": mergeResponses(
					obj{"201": jsonResponse(refSchema("CreatedKey"), "Created key with one-time secret.", nil)},
					v1ErrorResponses(400, 401, 500),
				),
			},
		},
		"/api/keys/{id}/limits": obj{
			"put": obj{
				"operationId": "set_key_limits",
				"tags":        []string{"admin"},
				"summary":     "Replace a key's limits",
				"security":    adminSecurity,
				"parameters": []obj{
					{"name": "id", "in": "path", "required": true, "schema": obj{"type": "integer", "format": "int64"}},
				},
				"requestBody": obj{
					"required": true,
					"content": obj{
						"application/json": obj{"schema": obj{"type": "array", "items": refSchema("Limit")}},
					},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("OkResponse"), "Limits replaced.", nil)},
					v1ErrorResponses(400, 401, 404, 500),
				),
			},
		},
		"/api/keys/{id}/rules": obj{
			"put": obj{
				"operationId": "set_key_rules",
				"tags":        []string{"admin"},
				"summary":     "Assign or clear a key's rule set",
				"security":    adminSecurity,
				"parameters": []obj{
					{"name": "id", "in": "path", "required": true, "schema": obj{"type": "integer", "format": "int64"}},
				},
				"requestBody": obj{
					"required": true,
					"content": obj{
						"application/json": obj{"schema": refSchema("SetKeyRulesRequest")},
					},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("OkResponse"), "Rule set updated.", nil)},
					v1ErrorResponses(400, 401, 404, 500),
				),
			},
		},
		"/api/keys/{id}/usage": obj{
			"get": obj{
				"operationId": "get_key_usage",
				"tags":        []string{"admin"},
				"summary":     "Get a key's budget status",
				"description": "Returns what GET /v1/key returns to the key's caller: its limits, spent amounts including in-flight holds, remaining room, and minimum remaining_usd.",
				"security":    adminSecurity,
				"parameters": []obj{
					{"name": "id", "in": "path", "required": true, "schema": obj{"type": "integer", "format": "int64"}},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("KeyStatus"), "Key budget status.", nil)},
					v1ErrorResponses(401, 404, 500),
				),
			},
		},
		"/api/keys/{id}/reset": obj{
			"post": obj{
				"operationId": "reset_key",
				"tags":        []string{"admin"},
				"summary":     "Reset a key's limits",
				"description": "Sets the key's reset_at to now. Calls that began before it, including calls still running, stop counting against every limit of the key. Their records remain. Returns the key's budget status after the reset.",
				"security":    adminSecurity,
				"parameters": []obj{
					{"name": "id", "in": "path", "required": true, "schema": obj{"type": "integer", "format": "int64"}},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("KeyStatus"), "Key budget status after the reset.", nil)},
					v1ErrorResponses(401, 404, 500),
				),
			},
		},
		"/api/keys/{id}": obj{
			"delete": obj{
				"operationId": "revoke_key",
				"tags":        []string{"admin"},
				"summary":     "Revoke a caller key",
				"description": "Marks a key revoked and clears its rule set reference. The key record remains so historical calls still reference it.",
				"security":    adminSecurity,
				"parameters": []obj{
					{"name": "id", "in": "path", "required": true, "schema": obj{"type": "integer", "format": "int64"}},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("OkResponse"), "Key revoked.", nil)},
					v1ErrorResponses(401, 404, 500),
				),
			},
		},
		"/api/calls": obj{
			"get": obj{
				"operationId": "list_calls",
				"tags":        []string{"admin"},
				"summary":     "List call records",
				"description": "Returns recorded calls newest first, including backend check calls (key_id: null).",
				"security":    adminSecurity,
				"parameters": append([]obj{
					{
						"name":        "key_id",
						"in":          "query",
						"required":    false,
						"description": "Filter calls to a single key ID. Omit or set to 0 for all keys.",
						"schema":      obj{"type": "integer", "format": "int64"},
					},
				}, paginationParams...),
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("CallsResponse"), "Recorded calls.", nil)},
					v1ErrorResponses(401, 500),
				),
			},
		},
		"/api/rules": obj{
			"get": obj{
				"operationId": "get_rules",
				"tags":        []string{"admin"},
				"summary":     "Get KDL rules document",
				"description": "Returns the stored KDL rules text verbatim, preserving comments and formatting.",
				"security":    adminSecurity,
				"responses": mergeResponses(
					obj{
						"200": obj{
							"description": "Raw KDL rules document.",
							"content": obj{
								"text/plain": obj{"schema": obj{"type": "string"}},
							},
						},
					},
					v1ErrorResponses(401, 500),
				),
			},
			"put": obj{
				"operationId": "put_rules",
				"tags":        []string{"admin"},
				"summary":     "Replace KDL rules document",
				"description": "Parses and stores the raw KDL document (up to 1 MiB). Refuses removal of any rule set still referenced by a key.",
				"security":    adminSecurity,
				"requestBody": obj{
					"required": true,
					"content": obj{
						"text/plain": obj{"schema": obj{"type": "string"}},
					},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("Rules"), "Parsed rules.", nil)},
					v1ErrorResponses(400, 401, 500),
				),
			},
			"delete": obj{
				"operationId": "delete_rules",
				"tags":        []string{"admin"},
				"summary":     "Delete all rules",
				"description": "Clears the KDL rules document. Refused with HTTP 400 when any key references a rule set.",
				"security":    adminSecurity,
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("OkResponse"), "Rules cleared.", nil)},
					v1ErrorResponses(400, 401, 500),
				),
			},
		},
		"/v1/models": obj{
			"get": obj{
				"operationId": "list_models",
				"tags":        []string{"caller"},
				"summary":     "List models allowed for the caller key",
				"security":    v1CallerSecurity,
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("ModelListResponse"), "Models available to this key.", nil)},
					v1ErrorResponses(401, 500),
				),
			},
		},
		"/v1/key": obj{
			"get": obj{
				"operationId": "get_caller_key",
				"tags":        []string{"caller"},
				"summary":     "Get caller key budget status",
				"description": "Returns the caller key's limits, spent amounts including in-flight holds, remaining room, and minimum remaining_usd.",
				"security":    v1CallerSecurity,
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("KeyStatus"), "Caller key budget status.", nil)},
					v1ErrorResponses(401, 500),
				),
			},
		},
		"/v1/calls": obj{
			"get": obj{
				"operationId": "list_caller_calls",
				"tags":        []string{"caller"},
				"summary":     "List the caller key's calls",
				"description": "Returns recorded calls belonging to the authenticated caller key, newest first.",
				"security":    v1CallerSecurity,
				"parameters":  paginationParams,
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("CallsResponse"), "Caller key calls.", nil)},
					v1ErrorResponses(401, 500),
				),
			},
		},
		"/v1/calls/{id}": obj{
			"get": obj{
				"operationId": "get_caller_call",
				"tags":        []string{"caller"},
				"summary":     "Get one settled call belonging to the caller key",
				"description": "Returns HTTP 404 until the call has settled or when it belongs to another key.",
				"security":    v1CallerSecurity,
				"parameters": []obj{
					{"name": "id", "in": "path", "required": true, "schema": obj{"type": "integer", "format": "int64"}},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("Call"), "Settled call record.", nil)},
					v1ErrorResponses(401, 404, 500),
				),
			},
		},
		"/v1beta/models": obj{
			"get": obj{
				"operationId": "list_gemini_models",
				"tags":        []string{"caller"},
				"summary":     "List Gemini models allowed for the caller key",
				"security":    geminiCallerSecurity,
				"parameters": []obj{
					{"name": "pageSize", "in": "query", "required": false, "schema": obj{"type": "integer"}},
					{"name": "pageToken", "in": "query", "required": false, "schema": obj{"type": "string"}},
				},
				"responses": mergeResponses(
					obj{"200": jsonResponse(refSchema("GeminiModelList"), "Gemini models available to this key.", nil)},
					geminiErrorResponses(400, 401, 405, 500),
				),
			},
		},
		"/healthz": obj{
			"get": obj{
				"operationId": "get_health",
				"tags":        []string{"ops"},
				"summary":     "Check database connectivity",
				"description": "Pings Postgres with a 2-second timeout. Requires no credentials and makes no backend calls.",
				"security":    []obj{},
				"responses": obj{
					"200": obj{
						"description": "Postgres is reachable.",
						"content": obj{
							"text/plain": obj{"schema": obj{"type": "string", "const": "ok\n"}},
						},
					},
					"503": obj{
						"description": "Postgres is unreachable.",
						"content": obj{
							"text/plain": obj{"schema": obj{"type": "string", "const": "unavailable\n"}},
						},
					},
				},
			},
		},
		"/metrics": obj{
			"get": obj{
				"operationId": "get_metrics",
				"tags":        []string{"ops"},
				"summary":     "Get Prometheus metrics",
				"description": "Serves counters and gauges in Prometheus text exposition format.",
				"security":    adminSecurity,
				"responses": mergeResponses(
					obj{
						"200": obj{
							"description": "Prometheus exposition text.",
							"content": obj{
								prometheusContentType: obj{"schema": obj{"type": "string"}},
							},
						},
					},
					v1ErrorResponses(401, 500),
				),
			},
		},
		"/v1/messages":                                 obj{"post": v1InferenceOp("create_message", "Send an Anthropic Messages request", "AnthropicMessagesRequest", true)},
		"/v1/responses":                                obj{"post": v1InferenceOp("create_response", "Send an OpenAI Responses request", "OpenAIResponsesRequest", true)},
		"/v1/chat/completions":                         obj{"post": v1InferenceOp("create_chat_completion", "Send an OpenAI Chat Completions request", "OpenAIChatRequest", true)},
		"/v1/embeddings":                               obj{"post": v1InferenceOp("create_embedding", "Send an OpenAI Embeddings request", "OpenAIEmbeddingsRequest", false)},
		"/v1beta/models/{model}:generateContent":       obj{"post": geminiInferenceOp("gemini_generate_content", "Send a Gemini generateContent request", "GeminiGenerateRequest", false, "Unknown non-null top-level fields return HTTP 400; null values pass through.")},
		"/v1beta/models/{model}:streamGenerateContent": obj{"post": geminiInferenceOp("gemini_stream_generate_content", "Send a Gemini streamGenerateContent request", "GeminiGenerateRequest", true, "Unknown non-null top-level fields return HTTP 400; null values pass through.")},
		"/v1beta/models/{model}:countTokens":           obj{"post": geminiInferenceOp("gemini_count_tokens", "Send a Gemini countTokens request", "GeminiCountTokensRequest", false, "Non-null cachedContent or cached_content returns HTTP 400; other top-level fields pass through.")},
	}

	doc := obj{
		"openapi": "3.1.0",
		"info": obj{
			"title":       "inference-control",
			"version":     "dev",
			"summary":     "Self-hosted AI inference gateway with per-key spend, token, and rate controls.",
			"description": "HTTP API for administering backends, keys, and KDL rules, inspecting caller budgets and call records, and forwarding native Anthropic, OpenAI, and Google Gemini inference requests without body re-encoding.",
			"license": obj{
				"name":       "GPL-3.0-or-later",
				"identifier": "GPL-3.0-or-later",
			},
		},
		"servers": []obj{
			{"url": "http://127.0.0.1:8080", "description": "Default local IC_LISTEN address."},
		},
		"tags": []obj{
			{"name": "admin", "description": "Gateway administration endpoints authenticated with IC_ADMIN_TOKEN."},
			{"name": "caller", "description": "Caller self-inspection and model discovery endpoints authenticated with a caller key."},
			{"name": "ops", "description": "Health and Prometheus metrics endpoints."},
			{"name": "inference", "description": "Raw-byte pass-through model inference endpoints. Use official Anthropic, OpenAI, or Google SDKs rather than generated client stubs for these operations."},
		},
		"paths": paths,
		"components": obj{
			"securitySchemes": obj{
				"adminBearer": obj{
					"type":        "http",
					"scheme":      "bearer",
					"description": "Administrator token from IC_ADMIN_TOKEN sent in Authorization: Bearer.",
				},
				"callerBearer": obj{
					"type":        "http",
					"scheme":      "bearer",
					"description": "Caller key (ic-...) sent in Authorization: Bearer. Takes precedence over X-Api-Key and X-Goog-Api-Key.",
				},
				"callerApiKey": obj{
					"type":        "apiKey",
					"in":          "header",
					"name":        "x-api-key",
					"description": "Caller key (ic-...) sent in X-Api-Key. Takes precedence over X-Goog-Api-Key.",
				},
				"callerGoogHeaderKey": obj{
					"type":        "apiKey",
					"in":          "header",
					"name":        "x-goog-api-key",
					"description": "Caller key (ic-...) sent in X-Goog-Api-Key.",
				},
				"callerGoogQueryKey": obj{
					"type":        "apiKey",
					"in":          "query",
					"name":        "key",
					"description": "Caller key (ic-...) sent in the key query parameter on /v1beta endpoints only. Sending multiple key parameters returns HTTP 400.",
				},
			},
			"headers": obj{
				"X-Inference-Control-Call": obj{
					"description": "ID of the call record created for this attempt.",
					"required":    true,
					"schema":      obj{"type": "string", "pattern": `^[0-9]+$`},
				},
				"X-Inference-Control-Remaining-USD": obj{
					"description": "Minimum remaining USD across the key's USD limits after taking this call's hold, formatted to 9 decimal places. Present only when the key has a USD limit.",
					"required":    false,
					"schema":      obj{"type": "string", "pattern": `^[0-9]+\.[0-9]{9}$`},
				},
				"X-Inference-Backend": obj{
					"description": "Name of the backend that produced this response.",
					"required":    false,
					"schema":      obj{"type": "string"},
				},
				"X-Inference-Model": obj{
					"description": "Model ID sent to the backend that produced this response.",
					"required":    false,
					"schema":      obj{"type": "string"},
				},
				"Retry-After": obj{
					"description": "Whole seconds to wait before retrying.",
					"required":    false,
					"schema":      obj{"type": "string", "pattern": `^[0-9]+$`},
				},
			},
			"schemas": schemas,
		},
	}

	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

func collectSourceRoutes(t *testing.T) map[string]bool {
	t.Helper()
	routes := map[string]bool{}
	var serverSrc string
	for _, file := range []string{"server.go", "admin.go"} {
		b, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		text := string(b)
		if file == "server.go" {
			serverSrc = text
		}
		for _, m := range muxRoutePattern.FindAllStringSubmatch(text, -1) {
			routes[m[1]+" "+m[2]] = true
		}
	}
	for p := range callPaths {
		routes["POST "+p] = true
	}
	for _, m := range geminiPathPattern.FindAllStringSubmatch(serverSrc, -1) {
		routes["GET "+m[1]] = true
	}
	for _, m := range geminiActionPattern.FindAllStringSubmatch(serverSrc, -1) {
		routes["POST /v1beta/models/{model}:"+m[1]] = true
	}
	return routes
}

func decodeDoc(t *testing.T, data []byte) obj {
	t.Helper()
	var doc obj
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := dec.Decode(&doc); err != nil {
		t.Fatalf("decode openapi json: %v", err)
	}
	return doc
}

func checkRefs(t *testing.T, doc obj, v any, where string) {
	t.Helper()
	switch x := v.(type) {
	case map[string]any:
		if ref, ok := x["$ref"].(string); ok {
			if resolveRef(doc, ref) == nil {
				t.Errorf("%s: unresolved $ref %q", where, ref)
			}
		}
		for k, val := range x {
			checkRefs(t, doc, val, where+"."+k)
		}
	case []any:
		for i, val := range x {
			checkRefs(t, doc, val, fmt.Sprintf("%s[%d]", where, i))
		}
	}
}

func resolveRef(doc obj, ref string) obj {
	parts := strings.Split(strings.TrimPrefix(ref, "#/"), "/")
	var cur any = doc
	for _, p := range parts {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil
		}
		cur, ok = m[p]
		if !ok {
			return nil
		}
	}
	out, _ := cur.(map[string]any)
	return out
}

func TestOpenAPISpec(t *testing.T) {
	want, err := buildOpenAPI()
	if err != nil {
		t.Fatalf("buildOpenAPI: %v", err)
	}
	if *updateOpenAPI {
		if err := os.WriteFile(openAPIPath, want, 0o644); err != nil {
			t.Fatalf("write %s: %v", openAPIPath, err)
		}
	}
	got, err := os.ReadFile(openAPIPath)
	if err != nil {
		t.Fatalf("%s is missing or unreadable; run: go test -run TestOpenAPISpec -update (%v)", openAPIPath, err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("%s is out of date; run: go test -run TestOpenAPISpec -update", openAPIPath)
	}

	doc := decodeDoc(t, got)
	if doc["openapi"] != "3.1.0" {
		t.Fatalf("openapi version = %v, want 3.1.0", doc["openapi"])
	}
	checkRefs(t, doc, doc, "$")

	srcRoutes := collectSourceRoutes(t)
	specRoutes := map[string]bool{}
	opIDs := map[string]string{}
	paths := doc["paths"].(map[string]any)
	for path, rawItem := range paths {
		item := rawItem.(map[string]any)
		for method, rawOp := range item {
			key := strings.ToUpper(method) + " " + path
			specRoutes[key] = true
			op := rawOp.(map[string]any)
			opID, _ := op["operationId"].(string)
			if !snakeCasePattern.MatchString(opID) {
				t.Errorf("%s: operationId %q is not snake_case", key, opID)
			}
			if prev, dup := opIDs[opID]; dup {
				t.Errorf("%s: duplicate operationId %q (also on %s)", key, opID, prev)
			}
			opIDs[opID] = key
		}
	}
	for r := range srcRoutes {
		if !specRoutes[r] {
			t.Errorf("source route %q missing from %s", r, openAPIPath)
		}
	}
	for r := range specRoutes {
		if !srcRoutes[r] {
			t.Errorf("spec route %q not found in source", r)
		}
	}

	schemas := doc["components"].(map[string]any)["schemas"].(map[string]any)
	assertFieldsListed := func(schemaName string, fieldSets []map[string]bool, excluded []string) {
		t.Helper()
		props := schemas[schemaName].(map[string]any)["properties"].(map[string]any)
		for _, set := range fieldSets {
			for name := range set {
				if slices.Contains(excluded, name) {
					continue
				}
				if _, ok := props[name]; !ok {
					t.Errorf("%s missing allowed field %q", schemaName, name)
				}
			}
		}
	}
	allRefusedV1 := append(slices.Clone(nonNullRefusedV1Fields), alwaysRefusedV1Fields...)
	assertFieldsListed("AnthropicMessagesRequest", []map[string]bool{fieldsEverywhere, knownFields[formatAnthropic], anthropicTopFields}, allRefusedV1)
	assertFieldsListed("OpenAIResponsesRequest", []map[string]bool{fieldsEverywhere, knownFields[formatResponses]}, allRefusedV1)
	assertFieldsListed("OpenAIChatRequest", []map[string]bool{fieldsEverywhere, knownFields[formatChat]}, allRefusedV1)
	assertFieldsListed("OpenAIEmbeddingsRequest", []map[string]bool{fieldsEverywhere, knownFields[formatEmbeddings]}, allRefusedV1)
	assertFieldsListed("GeminiGenerateRequest", []map[string]bool{geminiTopFields}, []string{"cachedContent"})

	for _, name := range []string{"AnthropicMessagesRequest", "OpenAIChatRequest", "OpenAIEmbeddingsRequest"} {
		props := schemas[name].(obj)["properties"].(obj)
		if _, ok := props["background"]; ok {
			t.Errorf("%s must not advertise \"background\" as allowed", name)
		}
	}
	if _, ok := schemas["OpenAIResponsesRequest"].(obj)["properties"].(obj)["background"]; !ok {
		t.Errorf("OpenAIResponsesRequest must declare \"background\"")
	}
	for _, name := range []string{"AnthropicMessagesRequest", "OpenAIResponsesRequest", "OpenAIChatRequest", "OpenAIEmbeddingsRequest"} {
		m, _ := schemas[name].(obj)["properties"].(obj)["models"].(obj)
		if _, ok := m["not"]; !ok {
			t.Errorf("%s.properties.models must forbid presence with \"not\", got %#v", name, m)
		}
	}
	ctOp := paths["/v1beta/models/{model}:countTokens"].(obj)["post"].(obj)
	if desc, _ := ctOp["description"].(string); strings.Contains(desc, "Unknown non-null top-level fields return HTTP 400") {
		t.Errorf(":countTokens description must not claim unknown non-null top-level fields return HTTP 400")
	}
	geminiGenProps := schemas["GeminiGenerateRequest"].(obj)["properties"].(obj)
	for snake, camel := range geminiKeyMap {
		if geminiTopFields[camel] {
			if _, ok := geminiGenProps[snake]; !ok {
				t.Errorf("GeminiGenerateRequest missing snake_case alias %q for %q", snake, camel)
			}
		}
	}
	for _, name := range []string{"GeminiGenerateRequest", "GeminiCountTokensRequest"} {
		cc, ok := schemas[name].(obj)["properties"].(obj)["cached_content"].(obj)
		if !ok || cc["type"] != "null" {
			t.Errorf("%s.properties.cached_content must have type \"null\", got %#v", name, cc)
		}
	}

	v1MsgDesc, _ := paths["/v1/messages"].(obj)["post"].(obj)["description"].(string)
	for _, h := range forwardedHeaders {
		if !strings.Contains(v1MsgDesc, h) {
			t.Errorf("POST /v1/messages description missing forwarded header %q", h)
		}
	}
	for _, h := range returnedHeaders {
		if !strings.Contains(v1MsgDesc, h) {
			t.Errorf("POST /v1/messages description missing returned header %q", h)
		}
	}
	gemGenDesc, _ := paths["/v1beta/models/{model}:generateContent"].(obj)["post"].(obj)["description"].(string)
	for _, h := range geminiForwardedHeaders {
		if !strings.Contains(gemGenDesc, h) {
			t.Errorf("POST /v1beta/models/{model}:generateContent description missing forwarded header %q", h)
		}
	}
	for _, h := range returnedHeaders {
		if !strings.Contains(gemGenDesc, h) {
			t.Errorf("POST /v1beta/models/{model}:generateContent description missing returned header %q", h)
		}
	}
}

func validateSchema(t *testing.T, doc obj, schema obj, val any, path string) {
	t.Helper()
	if ref, ok := schema["$ref"].(string); ok {
		target := resolveRef(doc, ref)
		if target == nil {
			t.Fatalf("%s: unresolved $ref %q", path, ref)
		}
		validateSchema(t, doc, target, val, path)
		return
	}
	if notSchema, ok := schema["not"].(obj); ok && len(notSchema) == 0 {
		t.Errorf("%s: property is forbidden", path)
		return
	}
	if c, hasConst := schema["const"]; hasConst {
		if !valuesEqual(val, c) {
			t.Errorf("%s: value %#v != const %#v", path, val, c)
		}
		return
	}
	if enum, hasEnum := schema["enum"].([]any); hasEnum {
		matched := false
		for _, e := range enum {
			if valuesEqual(val, e) {
				matched = true
				break
			}
		}
		if !matched {
			t.Errorf("%s: value %#v not in enum %#v", path, val, enum)
		}
		return
	}
	if typ, hasType := schema["type"]; hasType {
		if !matchesType(typ, val) {
			t.Errorf("%s: value %#v (%T) does not match type %#v", path, val, val, typ)
			return
		}
	}
	switch x := val.(type) {
	case string:
		if minLen, ok := numberAsInt(schema["minLength"]); ok && int64(len(x)) < minLen {
			t.Errorf("%s: string %q shorter than minLength %d", path, x, minLen)
		}
		if pat, ok := schema["pattern"].(string); ok {
			if !regexp.MustCompile(pat).MatchString(x) {
				t.Errorf("%s: string %q does not match pattern %q", path, x, pat)
			}
		}
	case []any:
		if itemSchema, ok := schema["items"].(obj); ok {
			for i, item := range x {
				validateSchema(t, doc, itemSchema, item, fmt.Sprintf("%s[%d]", path, i))
			}
		}
	case map[string]any:
		if reqs, ok := schema["required"].([]any); ok {
			for _, r := range reqs {
				rk := r.(string)
				if _, exists := x[rk]; !exists {
					t.Errorf("%s: missing required property %q", path, rk)
				}
			}
		}
		props, _ := schema["properties"].(obj)
		addl, hasAddl := schema["additionalProperties"]
		for k, v := range x {
			if ps, ok := props[k].(obj); ok {
				validateSchema(t, doc, ps, v, path+"."+k)
				continue
			}
			if !hasAddl {
				continue
			}
			switch a := addl.(type) {
			case bool:
				if !a {
					t.Errorf("%s: unexpected property %q", path, k)
				}
			case obj:
				validateSchema(t, doc, a, v, path+"."+k)
			}
		}
	}
}

func numberAsInt(v any) (int64, bool) {
	switch n := v.(type) {
	case json.Number:
		i, err := strconv.ParseInt(n.String(), 10, 64)
		return i, err == nil
	case int:
		return int64(n), true
	case int64:
		return n, true
	case float64:
		if n != float64(int64(n)) {
			return 0, false
		}
		return int64(n), true
	default:
		return 0, false
	}
}

func valuesEqual(a, b any) bool {
	if ai, aok := numberAsInt(a); aok {
		if bi, bok := numberAsInt(b); bok {
			return ai == bi
		}
	}
	return reflect.DeepEqual(a, b)
}

func matchesType(spec any, val any) bool {
	checkOne := func(kind string) bool {
		switch kind {
		case "null":
			return val == nil
		case "boolean":
			_, ok := val.(bool)
			return ok
		case "integer":
			_, ok := numberAsInt(val)
			return ok
		case "number":
			n, ok := val.(json.Number)
			if !ok {
				return false
			}
			_, err := strconv.ParseFloat(n.String(), 64)
			return err == nil
		case "string":
			_, ok := val.(string)
			return ok
		case "array":
			_, ok := val.([]any)
			return ok
		case "object":
			_, ok := val.(map[string]any)
			return ok
		default:
			return false
		}
	}
	switch t := spec.(type) {
	case string:
		return checkOne(t)
	case []any:
		for _, item := range t {
			if s, ok := item.(string); ok && checkOne(s) {
				return true
			}
		}
		return false
	default:
		return false
	}
}

func decodeJSONValue(t *testing.T, raw []byte) any {
	t.Helper()
	var v any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		t.Fatalf("decode json body %q: %v", string(raw), err)
	}
	return v
}

func assertMatchesOpenAPI(t *testing.T, doc obj, method, pathTemplate string, resp *http.Response, rawBody string) {
	t.Helper()
	paths := doc["paths"].(obj)
	item, ok := paths[pathTemplate].(obj)
	if !ok {
		t.Fatalf("path %q missing from OpenAPI spec", pathTemplate)
	}
	op, ok := item[strings.ToLower(method)].(obj)
	if !ok {
		t.Fatalf("%s %s missing from OpenAPI spec", method, pathTemplate)
	}
	responses := op["responses"].(obj)
	statusKey := strconv.Itoa(resp.StatusCode)
	respSpec, ok := responses[statusKey].(obj)
	if !ok {
		t.Fatalf("%s %s: undocumented status %d (body: %s)", method, pathTemplate, resp.StatusCode, rawBody)
	}
	if headersSpec, ok := respSpec["headers"].(obj); ok {
		for name, rawHdr := range headersSpec {
			hdr := rawHdr.(obj)
			if ref, ok := hdr["$ref"].(string); ok {
				hdr = resolveRef(doc, ref)
			}
			val := resp.Header.Get(name)
			if req, _ := hdr["required"].(bool); req && val == "" {
				t.Errorf("%s %s %d: missing required response header %q", method, pathTemplate, resp.StatusCode, name)
				continue
			}
			if val != "" {
				if hs, ok := hdr["schema"].(obj); ok {
					validateSchema(t, doc, hs, val, fmt.Sprintf("%s %s %d header %s", method, pathTemplate, resp.StatusCode, name))
				}
			}
		}
	}
	content, _ := respSpec["content"].(obj)
	if len(content) == 0 {
		return
	}
	ct := resp.Header.Get("Content-Type")
	gotType, gotParams, err := mime.ParseMediaType(ct)
	if err != nil {
		t.Fatalf("%s %s %d: invalid Content-Type %q: %v", method, pathTemplate, resp.StatusCode, ct, err)
	}
	var matchedBase string
	var mediaSpec obj
	for mt, rawMS := range content {
		wantType, wantParams, err := mime.ParseMediaType(mt)
		if err != nil {
			t.Fatalf("%s %s %d: invalid spec media type %q: %v", method, pathTemplate, resp.StatusCode, mt, err)
		}
		if gotType != wantType {
			continue
		}
		paramsOK := true
		for k, v := range wantParams {
			if gotParams[k] != v {
				paramsOK = false
				break
			}
		}
		if paramsOK {
			matchedBase = wantType
			mediaSpec = rawMS.(obj)
			break
		}
	}
	if matchedBase == "" {
		t.Fatalf("%s %s %d: Content-Type %q does not match any documented media type in %v", method, pathTemplate, resp.StatusCode, ct, content)
	}
	switch matchedBase {
	case "application/json":
		schema := mediaSpec["schema"].(obj)
		validateSchema(t, doc, schema, decodeJSONValue(t, []byte(rawBody)), fmt.Sprintf("%s %s %d", method, pathTemplate, resp.StatusCode))
	case "text/plain":
		schema := mediaSpec["schema"].(obj)
		validateSchema(t, doc, schema, rawBody, fmt.Sprintf("%s %s %d", method, pathTemplate, resp.StatusCode))
	}
}

func TestOpenAPILiveResponses(t *testing.T) {
	rawSpec, err := os.ReadFile(openAPIPath)
	if err != nil {
		t.Fatalf("read %s: %v", openAPIPath, err)
	}
	doc := decodeDoc(t, rawSpec)
	schemas := doc["components"].(obj)["schemas"].(obj)

	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/messages":
			io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"anthropic/claude-opus-5.5","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}`)
		case "/v1/responses":
			io.WriteString(w, `{"id":"resp_1","object":"response","status":"completed","model":"openai/gpt-6.1-terra","output":[],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}`)
		default:
			io.WriteString(w, `{"id":"chatcmpl-1","object":"chat.completion","model":"openai/gpt-6.1-terra","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
		}
	})

	emb := newFakeEmbeddingsBackend(t, nil)
	embBody := `{"base_url":"` + emb.server.URL + `","credential_env":"IC_CREDENTIAL_OPENROUTER","formats":["embeddings"],"check_models":{"embeddings":"text-embedding-3-small"},"estimate":{"input":0.02,"output":0}}`
	validateSchema(t, doc, schemas["PutBackendRequest"].(obj), decodeJSONValue(t, []byte(embBody)), "PUT /api/backends/emb req")

	google := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, ":countTokens"):
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"totalTokens":4}`)
		case strings.HasSuffix(r.URL.Path, ":streamGenerateContent") && r.URL.Query().Get("alt") == "sse":
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":5,\"totalTokenCount\":15},\"modelVersion\":\"gemini-helium\"}\n\n")
		default:
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15,"serviceTier":"standard"},"modelVersion":"gemini-helium"}`)
		}
	})
	googleBody := `{"base_url":"` + google.server.URL + `","credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":4,"cache_read":0.4,"cache_write":4,"output":20}}`

	call := func(method, target, pathTemplate, token, body string, wantStatus int) (*http.Response, string) {
		t.Helper()
		req, _ := http.NewRequest(method, x.url+target, strings.NewReader(body))
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", method, target, err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		if resp.StatusCode != wantStatus {
			t.Fatalf("%s %s: status = %d, want %d (body: %s)", method, target, resp.StatusCode, wantStatus, string(b))
		}
		assertMatchesOpenAPI(t, doc, method, pathTemplate, resp, string(b))
		return resp, string(b)
	}

	call("GET", "/healthz", "/healthz", "", "", 200)
	call("GET", "/metrics", "/metrics", "wrong-token", "", 401)
	call("GET", "/metrics", "/metrics", testAdmin, "", 200)

	call("PUT", "/api/backends/emb", "/api/backends/{name}", testAdmin, embBody, 200)
	call("PUT", "/api/backends/google", "/api/backends/{name}", testAdmin, googleBody, 200)
	call("GET", "/api/backends", "/api/backends", testAdmin, "", 200)
	call("DELETE", "/api/backends/missing", "/api/backends/{name}", testAdmin, "", 404)

	_, usdKeyRaw := call("POST", "/api/keys", "/api/keys", testAdmin, `{"name":"usd-key","limits":[{"period":"day","usd":5}]}`, 201)
	var usdKey createdKey
	if err := json.Unmarshal([]byte(usdKeyRaw), &usdKey); err != nil {
		t.Fatalf("unmarshal usd key: %v", err)
	}
	_, tokKeyRaw := call("POST", "/api/keys", "/api/keys", testAdmin, `{"name":"tok-key","limits":[{"period":"day","tokens":100000}]}`, 201)
	var tokKey createdKey
	if err := json.Unmarshal([]byte(tokKeyRaw), &tokKey); err != nil {
		t.Fatalf("unmarshal tok key: %v", err)
	}
	call("POST", "/api/keys", "/api/keys", testAdmin, `{"name":"bad","limits":[{"period":"day","usd":1}],"unknown":true}`, 400)
	call("GET", "/api/keys", "/api/keys", testAdmin, "", 200)
	call("PUT", fmt.Sprintf("/api/keys/%d/limits", usdKey.ID), "/api/keys/{id}/limits", testAdmin, `[{"period":"day","usd":10}]`, 200)
	call("PUT", "/api/keys/999999/limits", "/api/keys/{id}/limits", testAdmin, `[{"period":"day","usd":10}]`, 404)
	call("GET", fmt.Sprintf("/api/keys/%d/usage", usdKey.ID), "/api/keys/{id}/usage", testAdmin, "", 200)
	call("GET", "/api/keys/999999/usage", "/api/keys/{id}/usage", testAdmin, "", 404)
	call("POST", fmt.Sprintf("/api/keys/%d/reset", usdKey.ID), "/api/keys/{id}/reset", testAdmin, "", 200)
	call("POST", "/api/keys/999999/reset", "/api/keys/{id}/reset", testAdmin, "", 404)

	call("GET", "/api/rules", "/api/rules", testAdmin, "", 200)
	call("PUT", "/api/rules", "/api/rules", testAdmin, `not-valid`, 400)
	call("PUT", "/api/rules", "/api/rules", testAdmin, "rules small {\n  max-request-bytes 100000\n}\n", 200)
	call("PUT", fmt.Sprintf("/api/keys/%d/rules", usdKey.ID), "/api/keys/{id}/rules", testAdmin, `"small"`, 200)
	call("DELETE", "/api/rules", "/api/rules", testAdmin, "", 400)
	call("PUT", fmt.Sprintf("/api/keys/%d/rules", usdKey.ID), "/api/keys/{id}/rules", testAdmin, `null`, 200)
	call("DELETE", "/api/rules", "/api/rules", testAdmin, "", 200)

	call("GET", "/v1/models", "/v1/models", usdKey.Secret, "", 200)
	call("GET", "/v1/key", "/v1/key", usdKey.Secret, "", 200)
	call("GET", "/v1/key", "/v1/key", tokKey.Secret, "", 200)
	call("GET", "/v1beta/models?key="+usdKey.Secret, "/v1beta/models", "", "", 200)
	call("GET", "/v1beta/models?key=bad-key", "/v1beta/models", "", "", 401)
	call("GET", "/v1beta/models?unknown=1", "/v1beta/models", usdKey.Secret, "", 400)
	req405, _ := http.NewRequest("POST", x.url+"/v1beta/models", strings.NewReader(`{}`))
	req405.Header.Set("Authorization", "Bearer "+usdKey.Secret)
	resp405, err := http.DefaultClient.Do(req405)
	if err != nil {
		t.Fatalf("POST /v1beta/models: %v", err)
	}
	b405, _ := io.ReadAll(resp405.Body)
	resp405.Body.Close()
	if resp405.StatusCode != 405 {
		t.Fatalf("POST /v1beta/models status = %d, want 405", resp405.StatusCode)
	}
	validateSchema(t, doc, schemas["GeminiError"].(obj), decodeJSONValue(t, b405), "POST /v1beta/models 405")

	call("POST", "/v1/messages", "/v1/messages", usdKey.Secret, `{"model":"claude-opus-5-5","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`, 200)
	call("POST", "/v1/messages", "/v1/messages", usdKey.Secret, `{"model":"claude-opus-5-5","background":false,"max_tokens":64}`, 400)
	call("POST", "/v1/messages", "/v1/messages", usdKey.Secret, `{"model":"claude-opus-5-5","models":null,"max_tokens":64}`, 400)

	chatResp, _ := call("POST", "/v1/chat/completions", "/v1/chat/completions", usdKey.Secret, `{"model":"gpt-6.1-terra","messages":[{"role":"user","content":"hi"}]}`, 200)
	if chatResp.Header.Get("X-Inference-Control-Remaining-USD") == "" {
		t.Errorf("expected X-Inference-Control-Remaining-USD on USD-limited chat response")
	}
	call("POST", "/v1/chat/completions", "/v1/chat/completions", usdKey.Secret, `{"model":"gpt-6.1-terra","messages":[{"role":"user","content":"hi"}],"unknown_extra":null}`, 200)
	call("POST", "/v1/chat/completions", "/v1/chat/completions", usdKey.Secret, `{"model":"gpt-6.1-terra","unknown_extra":1}`, 400)
	call("POST", "/v1/chat/completions", "/v1/chat/completions", usdKey.Secret, `{"model":"gpt-6.1-terra","models":["a"]}`, 400)
	call("POST", "/v1/chat/completions", "/v1/chat/completions", usdKey.Secret, `{"model":"gpt-6.1-terra","models":null}`, 400)
	call("POST", "/v1/chat/completions", "/v1/chat/completions", usdKey.Secret, `{"model":"gpt-6.1-terra","background":false}`, 400)

	call("POST", "/v1/responses", "/v1/responses", usdKey.Secret, `{"model":"gpt-6.1-terra","background":false,"input":"hi"}`, 200)
	call("POST", "/v1/responses", "/v1/responses", usdKey.Secret, `{"model":"gpt-6.1-terra","background":true}`, 400)

	call("POST", "/v1/embeddings", "/v1/embeddings", usdKey.Secret, `{"model":"text-embedding-3-small","input":"hello"}`, 200)
	call("POST", "/v1/embeddings", "/v1/embeddings", usdKey.Secret, `{"model":"text-embedding-3-small","background":false,"input":"hello"}`, 400)
	call("DELETE", "/api/backends/emb", "/api/backends/{name}", testAdmin, "", 200)

	call("POST", "/v1beta/models/gemini-helium:generateContent", "/v1beta/models/{model}:generateContent", usdKey.Secret, `{"contents":[{"parts":[{"text":"hi"}]}]}`, 200)
	call("POST", "/v1beta/models/gemini-helium:generateContent", "/v1beta/models/{model}:generateContent", usdKey.Secret, `{"system_instruction":{"parts":[{"text":"be brief"}]},"contents":[{"parts":[{"text":"hi"}]}]}`, 200)
	call("POST", "/v1beta/models/gemini-helium:generateContent", "/v1beta/models/{model}:generateContent", usdKey.Secret, `{"cachedContent":"corpora/1","contents":[{"parts":[{"text":"hi"}]}]}`, 400)
	call("POST", "/v1beta/models/gemini-helium:generateContent", "/v1beta/models/{model}:generateContent", usdKey.Secret, `{"cached_content":"corpora/1","contents":[{"parts":[{"text":"hi"}]}]}`, 400)
	call("POST", "/v1beta/models/gemini-helium:streamGenerateContent", "/v1beta/models/{model}:streamGenerateContent", usdKey.Secret, `{"contents":[{"parts":[{"text":"hi"}]}]}`, 200)
	call("POST", "/v1beta/models/gemini-helium:streamGenerateContent?alt=sse", "/v1beta/models/{model}:streamGenerateContent", usdKey.Secret, `{"contents":[{"parts":[{"text":"hi"}]}]}`, 200)
	call("POST", "/v1beta/models/gemini-helium:countTokens", "/v1beta/models/{model}:countTokens", usdKey.Secret, `{"contents":[{"parts":[{"text":"hi"}]}]}`, 200)
	call("POST", "/v1beta/models/gemini-helium:countTokens", "/v1beta/models/{model}:countTokens", usdKey.Secret, `{"extraField":123,"contents":[{"parts":[{"text":"hi"}]}]}`, 200)
	call("POST", "/v1beta/models/gemini-helium:countTokens", "/v1beta/models/{model}:countTokens", usdKey.Secret, `{"cached_content":"corpora/1","contents":[{"parts":[{"text":"hi"}]}]}`, 400)

	x.s.running.Wait()
	call("GET", "/api/calls", "/api/calls", testAdmin, "", 200)
	_, callerCallsRaw := call("GET", "/v1/calls", "/v1/calls", usdKey.Secret, "", 200)
	var callerCalls struct {
		Calls []callRecordForTest `json:"calls"`
	}
	if err := json.Unmarshal([]byte(callerCallsRaw), &callerCalls); err != nil {
		t.Fatalf("unmarshal caller calls: %v", err)
	}
	if len(callerCalls.Calls) == 0 {
		t.Fatalf("expected at least one caller call record")
	}
	call("GET", fmt.Sprintf("/v1/calls/%d", callerCalls.Calls[0].ID), "/v1/calls/{id}", usdKey.Secret, "", 200)
	call("GET", "/v1/calls/999999", "/v1/calls/{id}", usdKey.Secret, "", 404)
	call("DELETE", fmt.Sprintf("/api/keys/%d", tokKey.ID), "/api/keys/{id}", testAdmin, "", 200)
}

type callRecordForTest struct {
	ID int64 `json:"id"`
}

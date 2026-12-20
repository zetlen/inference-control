FROM --platform=$BUILDPLATFORM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG TARGETOS
ARG TARGETARCH
ARG VERSION=dev
RUN CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} \
	go build -trimpath -ldflags="-s -w -X main.version=${VERSION}" -o /out/inference-control .

# alpine:3.24 includes ca-certificates-bundle, so the runtime stage needs no target-arch RUN.
FROM alpine:3.24
COPY --from=build /out/inference-control /usr/local/bin/inference-control
COPY COPYING /usr/share/doc/inference-control/COPYING
LABEL org.opencontainers.image.source="https://github.com/zetlen/inference-control"
ENV IC_LISTEN=0.0.0.0:8080
EXPOSE 8080
USER 65534:65534
HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=3 \
	CMD p="${IC_LISTEN:-127.0.0.1:8080}"; p="${p##*:}"; wget -q -T 4 -O /dev/null "http://127.0.0.1:${p}/healthz"
ENTRYPOINT ["/usr/local/bin/inference-control"]

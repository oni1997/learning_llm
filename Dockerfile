FROM golang:1.24-alpine AS build
WORKDIR /src
COPY go.mod *.go index.html style.css ./
RUN CGO_ENABLED=0 go build -trimpath -o /mini-go .
FROM scratch
WORKDIR /app
COPY --from=build /mini-go /app/mini-go
COPY model/ /app/model/
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/app/mini-go", "-listen", ":8080"]
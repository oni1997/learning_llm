package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"net/http"
	"time"
)

//go:embed index.html
var page []byte

//go:embed style.css
var stylesheet []byte

// Pick the next character ID from the raw scores the model returned.
func sample(logits []float32, temperature float64) int {
	// Use the first character's score as the starting maximum.
	peak := logits[0]
	// Remember which vocabulary index has the highest score.
	best := 0
	for i, v := range logits {
		// When I find a larger score, keep both the new score and its index.
		if v > peak {
			peak = v
			best = i
		}
	}
	// A temperature of zero selects the highest-scoring character every time.
	if temperature == 0 {
		return best
	}
	// For a positive temperature, make room for one sampling weight per character.
	probabilities := make([]float64, len(logits))
	// Keep a running total so I can draw from the weights without a separate normalization
	// pass.
	total := 0.
	for i, v := range logits {
		// Subtract the maximum for stability. Dividing by temperature changes how sharply
		// the weights favour the top scores.
		probabilities[i] = math.Exp(float64(v-peak) / temperature)
		// Add this character's weight to the total.
		total += probabilities[i]
	}
	// Pick a random point between zero and the sum of all the weights.
	target := rand.Float64() * total
	for i, p := range probabilities {
		// Walk across the characters' intervals by subtracting each weight.
		target -= p
		// When I pass zero, the random point belonged to this character.
		if target < 0 {
			return i
		}
	}
	// Use the top character as a fallback if rounding leaves the loop without a selection.
	return best
}
// I pass each generated character to emit, which lets the HTTP handler stream it straight
// away.
func (m *model) generate(ctx context.Context, ids []int, count int, temp float64, emit func(string) error) error {
	// Give this request its own position counter and per-layer caches.
	s := m.newSession()
	// At the start the whole prompt is waiting to go through the model.
	pending := ids
	// Run once for each new character the caller requested.
	for n := 0; n < count; n++ {
		var logits []float32
		// Feed in whichever IDs the current cache still needs.
		for _, id := range pending {
			// Check for cancellation even when processing a long prompt or rebuilding a
			// window.
			if err := ctx.Err(); err != nil {
				return err
			}
			// Processing the last pending ID gives me the scores I need to sample.
			logits = s.step(id)
		}
		// Use the requested temperature to choose the next ID.
		next := sample(logits, temp)
		// Send its vocabulary string to the caller and stop if the write fails.
		if err := emit(m.Vocab[next]); err != nil {
			return err
		}
		// Keep the new ID with the earlier characters.
		ids = append(ids, next)
		// Normally only this latest ID needs processing on the next pass.
		pending = ids[len(ids)-1:]
		// Learned absolute positions restart at zero on each shifted window.
		// Check whether the session has used all of its absolute position embeddings.
		if s.position == m.Context {
			// The window is shifting, so I start with fresh caches and positions.
			s = m.newSession()
			// Keep the most recent context-length IDs, including the character I just
			// sampled.
			ids = ids[len(ids)-m.Context:]
			// Replay that whole window next time so each character gets its new position.
			pending = ids
		}
	}
	// Return successfully once I've emitted the requested character count.
	return nil
}
// I build the routes around a single loaded model.
func (m *model) handler() http.Handler {
	// The mux matches each HTTP method and path to its handler.
	mux := http.NewServeMux()
	// A buffered channel with two places limits how many generations run together.
	mux.HandleFunc("GET /style.css", func(w http.ResponseWriter, r *http.Request) {
    w.Header().Set("Content-Type", "text/css; charset=utf-8")
    w.Write(stylesheet)
	})
	slots := make(chan struct{}, 2)
	// The {$} pattern matches just the root page.
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		// Tell the browser to interpret the embedded bytes as UTF-8 HTML.
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		// Send the page embedded at build time.
		w.Write(page)
	})
	// Return a short response so the readiness probe can check that the server is up.
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) { fmt.Fprintln(w, "ok") })
	// This is the endpoint my browser demo and curl examples use.
	mux.HandleFunc("POST /generate", func(w http.ResponseWriter, r *http.Request) {
		// Decode JSON into a request with defaults already filled in.
		req := struct {
			// The prompt is the text the model should continue.
			Prompt      string
			// Count is the number of new characters to send.
			Count       int
			// Temperature controls how much randomness to use when sampling.
			Temperature float64
		// If those two fields are omitted, generate 120 characters at temperature 0.8.
		}{Count: 120, Temperature: 0.8}
		// Limit how many request-body bytes the decoder can read to 16 KiB.
		body := http.MaxBytesReader(w, r.Body, 16384)
		// Read the JSON directly from the bounded body.
		dec := json.NewDecoder(body)
		// Check decoding and the supported ranges before starting any inference.
		if err := dec.Decode(&req); err != nil || req.Count < 1 || req.Count > 512 || req.Temperature < 0 || req.Temperature > 5 {
			// Return HTTP 400 with the accepted settings if validation fails.
			http.Error(w, "Expected a JSON prompt, count 1–512 and temperature 0–5.", 400)
			return
		}
		// Convert the prompt to IDs and keep only the model's latest context window.
		ids, err := m.encode(req.Prompt)
		if err != nil {
			// Send the encoding error back so the caller knows which prompt needs fixing.
			http.Error(w, err.Error(), 400)
			return
		}
		// Try to reserve a generation slot without making the request wait in a queue.
		select {
		// Sending an empty value takes one of the two slots.
		case slots <- struct{}{}:
			// Release the slot when the handler exits, including on cancellation or a write
			// error.
			defer func() { <-slots }()
		default:
			// Return HTTP 429 immediately if both slots are occupied.
			http.Error(w, "Both generation slots are busy.", 429)
			return
		}
		// The response is a stream of plain text characters.
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		// Ask caches to avoid storing the generated response.
		w.Header().Set("Cache-Control", "no-store")
		// Ask supporting reverse proxies to disable response buffering.
		w.Header().Set("X-Accel-Buffering", "no")
		// Use the response controller to flush after each character.
		ctrl := http.NewResponseController(w)
		// Pass the request context down so a disconnected client can stop generation.
		err = m.generate(r.Context(), ids, req.Count, req.Temperature, func(piece string) error {
			// Write just the new character to the response.
			if _, err := fmt.Fprint(w, piece); err != nil {
				return err
			}
			// Flush now so the client can receive output while generation continues.
			return ctrl.Flush()
		})
		// Log unexpected errors while allowing an ordinary client cancellation to finish
		// quietly.
		if err != nil && r.Context().Err() == nil {
			log.Printf("stream: %v", err)
		}
	})
	// Return the router with the page, health check and generation endpoint registered.
	return mux
}
// This is where running the Go executable starts.
func main() {
	dir := flag.String("model", "model", "directory containing meta.json and weights.bin")
	addr := flag.String("listen", "127.0.0.1:8080", "HTTP listen address")
	check := flag.Bool("verify", false, "verify the reference and exit")

	flag.Parse()
	// Load the metadata and weights from the selected folder.
	m, err := load(*dir)
	if err != nil {
		// Exit if the model couldn't be loaded.
		log.Fatal(err)
	}
	// Run the reference prompt through Go before accepting requests.
	diff, err := m.verify()
	if err != nil {
		// Stop startup if the comparison with PyTorch fails.
		log.Fatal(err)
	}
	// Show how many scores were checked and the biggest difference.
	log.Printf("Verified %d logits, maximum absolute error %.8g", len(m.Vocab), diff)
	// In verification-only mode the work is done here.
	if *check {
		return
	}
	// Print the address so I know where to open the demo.
	log.Printf("Listening on %s", *addr)
	// Allow 5 seconds for headers, 15 seconds to read the request and 60 seconds idle
	// between requests.
	srv := http.Server{Addr: *addr, Handler: m.handler(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, IdleTimeout: 60 * time.Second}
	// Serve requests and report the reason if the server stops.
	log.Fatal(srv.ListenAndServe())
}
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
)

// These fields mirror the settings my Python exporter writes to meta.json.
type metadata struct {
	// I need the feature width, number of blocks, number of heads and maximum window
	// length.
	Width, Layers, Heads, Context int
	// The list index is a character ID. Its string is what I send back when that ID is
	// sampled.
	Vocab                         []string
	// Each entry describes the next chunk of numbers in weights.bin.
	Tensors                       []struct {
		// The name tells me which model parameter this chunk belongs to.
		Name  string
		// The dimensions tell me how many floats to read and how to use them.
		Shape []int
	}
	// Python also saves one known prompt and its final-position scores for verification.
	Reference struct {
		Prompt string
		Logits []float64
	}
}
// I keep the weight and bias together for each linear or normalization operation.
type affine struct{ weight, bias []float32 }
// Each block has two norms, the combined query/key/value projection, the attention output
// and two feed-forward projections.
type block struct{ n1, qkv, attn, n2, up, down affine }
type model struct {
	// Embedding metadata lets me read settings directly, for example m.Context.
	metadata
	// These flat arrays hold the learned character and position lookup tables.
	tokens, positions []float32
	// Store transformer blocks in the order they run.
	blocks            []block
	// These are the final layer norm and vocabulary projection.
	norm, out         affine
	// Reverse lookup for translating a Unicode character into its training ID.
	ids               map[rune]int
}

// Load both export files and check their layout before serving any requests.
func load(dir string) (*model, error) {
	// Start with an empty model that I fill from the export.
	m := new(model)
	// Read the JSON first so I know what to expect in the binary file.
	meta, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		// If I can't read the file, return that error to the caller.
		return nil, err
	}
	// Decode JSON directly into the embedded metadata fields.
	if err = json.Unmarshal(meta, &m.metadata); err != nil {
		return nil, err
	}
	// Use short names for the two dimensions that repeat throughout the loader.
	w, v := m.Width, len(m.Vocab)
	// Check the supported sizes. The width must split evenly across the attention heads.
	if w < 1 || w > 8192 || m.Heads < 1 || w%m.Heads != 0 || m.Context < 1 || m.Context > 8192 || m.Layers < 1 || m.Layers > 128 || v == 0 {
		return nil, fmt.Errorf("invalid model dimensions")
	}
	// Build the character-to-ID lookup from the saved vocabulary order.
	m.ids = map[rune]int{}
	for i, s := range m.Vocab {
		// A rune is a Unicode code point. A character can occupy several UTF-8 bytes.
		r := []rune(s)
		// My tokenizer expects exactly one code point per entry.
		if len(r) != 1 {
			return nil, fmt.Errorf("invalid vocabulary entry %d", i)
		}
		// Reject duplicate entries so each character maps to a single ID.
		if _, ok := m.ids[r[0]]; ok {
			return nil, fmt.Errorf("duplicate vocabulary entry")
		}
		// Keep its original index, which is also its row in the token embedding table.
		m.ids[r[0]] = i
	}
	// Read the flat weights in the same order the Python exporter wrote them.
	raw, err := os.ReadFile(filepath.Join(dir, "weights.bin"))
	if err != nil {
		return nil, err
	}
	// This index tracks the next tensor description in meta.json.
	index := 0
	// take consumes one named tensor and moves the byte slice forward.
	take := func(name string, shape ...int) []float32 {
		// If an earlier read failed, preserve that error and stop consuming bytes.
		if err != nil {
			return nil
		}
		// Check that the next tensor exists and that its name and dimensions match.
		if index >= len(m.Tensors) || m.Tensors[index].Name != name || !slices.Equal(shape, m.Tensors[index].Shape) {
			err = fmt.Errorf("expected tensor %s %v", name, shape)
			return nil
		}
		// Move on to the next metadata entry once the description matches.
		index++
		// Start at one so multiplying the dimensions gives the element count.
		n := 1
		for _, d := range shape {
			// Each float takes four bytes. Check the remaining capacity before multiplying
			// by d.
			if d > len(raw)/4/n {
				err = fmt.Errorf("short tensor %s", name)
				return nil
			}
			// Include this dimension in the number of values I need.
			n *= d
		}
		// Allocate space for the decoded numbers.
		data := make([]float32, n)
		for i := range data {
			// Read the next four bytes as bits and reinterpret them as the original
			// float32.
			data[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		// Skip the bytes I just consumed so the next read starts at the right place.
		raw = raw[n*4:]
		return data
	}
	// Most operations have a weight array followed by one bias per output feature.
	pair := func(name string, shape ...int) affine {
		return affine{take(name+".weight", shape...), take(name+".bias", shape[0])}
	}
	// Each vocabulary entry gets one row of width w.
	m.tokens = take("tokens.weight", v, w)
	// Each position in the context window gets another row of the same width.
	m.positions = take("positions.weight", m.Context, w)
	// Load each transformer block in training order.
	for i := 0; i < m.Layers; i++ {
		// Rebuild the exact PyTorch prefix, for example blocks.layers.0.
		p := fmt.Sprintf("blocks.layers.%d.", i)
		// Read norm1, then the packed Q/K/V weights and biases, then the attention output.
		// Finish with norm2 and the feed-forward expansion and contraction.
		m.blocks = append(m.blocks, block{pair(p+"norm1", w), affine{take(p+"self_attn.in_proj_weight", 3*w, w), take(p+"self_attn.in_proj_bias", 3*w)}, pair(p+"self_attn.out_proj", w, w), pair(p+"norm2", w), pair(p+"linear1", 4*w, w), pair(p+"linear2", w, 4*w)})
	}
	// Load the normalization applied after the last transformer block.
	m.norm = pair("blocks.norm", w)
	// Read the final projection that gives me one score per vocabulary entry.
	m.out = pair("output", v, w)
	// Return any error take recorded while decoding those tensors.
	if err != nil {
		return nil, err
	}
	// Both the byte stream and the metadata list should now be fully consumed.
	if len(raw) != 0 || index != len(m.Tensors) {
		return nil, fmt.Errorf("trailing model data")
	}
	// At this point the model is ready for a forward pass.
	return m, nil
}
// Compute one linear projection, y = W x + b, using the exported row-major weights.
func (a affine) linear(x []float32) []float32 {
	// The number of biases tells me how many outputs to allocate.
	y := make([]float32, len(a.bias))
	for i, b := range a.bias {
		// Slice out the row of weights for this output feature.
		row := a.weight[i*len(x) : (i+1)*len(x)]
		// Start a fresh dot product for the row.
		sum := float32(0)
		for j, v := range x {
			// Multiply each input feature by its matching weight and accumulate.
			sum += v * row[j]
		}
		// Add the learned bias after the dot product.
		y[i] = sum + b
	}
	return y
}
// Normalization here operates across all features of one character position.
func (a affine) normalize(x []float32) []float32 {
	// I accumulate in float64 before writing the result back as float32.
	var mean, variance float64
	for _, v := range x {
		// Sum the features to calculate their mean.
		mean += float64(v)
	}
	// Divide by the feature count to get the average.
	mean /= float64(len(x))
	for _, v := range x {
		// Measure each feature's distance from that average.
		d := float64(v) - mean
		// Sum squared distances to calculate the variance.
		variance += d * d
	}
	// Divide by the count and add the same epsilon as PyTorch before taking the reciprocal
	// square root.
	inv := 1 / math.Sqrt(variance/float64(len(x))+1e-5)
	y := make([]float32, len(x))
	for i, v := range x {
		// Centre and scale this feature, then apply its learned weight and bias.
		y[i] = float32((float64(v)-mean)*inv)*a.weight[i] + a.bias[i]
	}
	return y
}

// Each layer caches the keys and values for the characters already processed in this
// window.
type cache struct{ keys, values []float32 }
// A session holds the state for one generation. The trained parameters are shared.
type session struct {
	model    *model
	layers   []cache
	// Track the next absolute position within the current window.
	position int
}

// Start with one empty cache per transformer block and position zero.
func (m *model) newSession() *session { return &session{model: m, layers: make([]cache, m.Layers)} }
// Here I compute attention for the current character against itself and earlier characters.
func (c *cache) attention(qkv []float32, heads int) []float32 {
	// The projection contains three equally sized pieces in query, key, value order.
	w := len(qkv) / 3
	// Divide the width by the number of heads to get the features in each head.
	d := w / heads
	// Save the middle third as the current character's key.
	c.keys = append(c.keys, qkv[w:2*w]...)
	// Save the last third as its value. The first third is the current query.
	c.values = append(c.values, qkv[2*w:]...)
	// I need one score per cached position, including the current one.
	scores := make([]float64, len(c.keys)/w)
	// Reserve the full width so each head can write into its own section.
	out := make([]float32, w)
	// h is the feature offset where this head begins.
	for h := 0; h < w; h += d {
		// Start below any finite score so I can find the largest score in this head.
		peak := math.Inf(-1)
		// Compare the current query with the key at each cached position.
		for t := range scores {
			sum := float32(0)
			for j := 0; j < d; j++ {
				// Take the dot product over just this head's features.
				sum += qkv[h+j] * c.keys[t*w+h+j]
			}
			// Scale the dot product by the square root of the head dimension.
			scores[t] = float64(sum) / math.Sqrt(float64(d))
			// Keep the largest score for a numerically stable softmax.
			peak = math.Max(peak, scores[t])
		}
		total := 0.
		for t, s := range scores {
			// Subtracting the largest score keeps the exponential from overflowing.
			scores[t] = math.Exp(s - peak)
			// Add the exponential weights to get their normalization factor.
			total += scores[t]
		}
		for t, s := range scores {
			// Divide by their total so the attention weights sum to one.
			p := float32(s / total)
			for j := 0; j < d; j++ {
				// Mix the cached values using those weights and write this head's result.
				out[h+j] += p * c.values[t*w+h+j]
			}
		}
	}
	// Return all heads side by side as one vector.
	return out
}
// Process one character and return the scores for what could come next.
func (s *session) step(id int) []float32 {
	m := s.model
	w := m.Width
	// Allocate the feature vector for this position.
	x := make([]float32, w)
	for j := range x {
		// Combine the embedding for this character with the embedding for its current
		// position.
		x[j] = m.tokens[id*w+j] + m.positions[s.position*w+j]
	}
	// Advance the session so the next character uses the next position.
	s.position++
	for i, b := range m.blocks {
		// Normalize the vector, then calculate all three attention projections in one
		// operation.
		qkv := b.qkv.linear(b.n1.normalize(x))
		// Use this block's cache for attention and project the combined heads back to the
		// model width.
		a := b.attn.linear(s.layers[i].attention(qkv, m.Heads))
		for j := range x {
			// Add the attention result to the original features. This is the first residual
			// connection.
			x[j] += a[j]
		}
		// Normalize again and expand to the larger feed-forward width.
		ff := b.up.linear(b.n2.normalize(x))
		for j, v := range ff {
			// Apply GELU with the error function, matching the activation in my Python
			// trainer.
			ff[j] = float32(0.5 * float64(v) * (1 + math.Erf(float64(v)/math.Sqrt2)))
		}
		// Project the larger vector back down to the model width.
		y := b.down.linear(ff)
		for j := range x {
			// Add that result through the second residual connection.
			x[j] += y[j]
		}
	}
	// Apply the final norm and output projection to get the raw next-character scores.
	return m.out.linear(m.norm.normalize(x))
}
// Turn prompt text into the same IDs the model saw during training.
func (m *model) encode(prompt string) ([]int, error) {
	// I need at least one character to produce a next-character score.
	if prompt == "" {
		return nil, fmt.Errorf("enter a prompt")
	}
	var ids []int
	// Go ranges over the prompt one Unicode code point at a time.
	for _, r := range prompt {
		// Look up its ID and check whether training included that character.
		id, ok := m.ids[r]
		if !ok {
			// Include the actual unsupported character in the error.
			return nil, fmt.Errorf("character %q is outside the training vocabulary", r)
		}
		// Append each valid ID in prompt order.
		ids = append(ids, id)
	}
	// Keep the most recent window. max makes a short prompt start at index zero.
	return ids[max(0, len(ids)-m.Context):], nil
}
// I check the numerical output against the reference saved by the Python exporter.
func (m *model) verify() (float64, error) {
	// Encode exactly the prompt used for the reference calculation.
	ids, e := m.encode(m.Reference.Prompt)
	if e != nil {
		return 0, e
	}
	// Use a new session so earlier generations can't affect this check.
	s := m.newSession()
	var y []float32
	for _, id := range ids {
		// Process the prompt in order. The last iteration leaves the final-position logits
		// in y.
		y = s.step(id)
	}
	// Check that both implementations returned the same number of scores before comparing
	// them.
	if len(y) != len(m.Reference.Logits) {
		return 0, fmt.Errorf("reference size mismatch")
	}
	// Start tracking the largest absolute difference across all characters.
	diff := 0.
	for i, v := range y {
		// Compare the same vocabulary index in Go and PyTorch.
		diff = math.Max(diff, math.Abs(float64(v)-m.Reference.Logits[i]))
	}
	// Require the maximum difference to be at most 0.001. This check also fails if diff is
	// NaN.
	if !(diff <= 0.001) {
		return diff, fmt.Errorf("PyTorch reference mismatch: %g", diff)
	}
	// Return the measured error so startup and tests can report it.
	return diff, nil
}
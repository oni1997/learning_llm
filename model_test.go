package main

import "testing"
import "context"

// Check the exported model against the reference scores produced by PyTorch.
func TestExportedPyTorchLogits(t *testing.T) {
	// Load the same weights and metadata the server uses.
	m, err := load("model")
	if err != nil {
		// Stop this test immediately if the export can't be loaded.
		t.Fatal(err)
	}
	// Run the saved prompt and compare all of its final-position scores.
	diff, err := m.verify()
	if err != nil {
		// Fail if the scores differ beyond the tolerance or verification returns another
		// error.
		t.Fatal(err)
	}
	// Print the largest difference when I run go test -v.
	t.Logf("max abs error %.8g", diff)
}

// Check that moving the context window gives the same greedy characters as replaying it
// from scratch.
func TestShiftedWindow(t *testing.T) {
	// Load a separate model instance so this test can change its context length.
	m, err := load("model")
	if err != nil {
		// Stop before generation if loading failed.
		t.Fatal(err)
	}
	// A shorter window exercises position resets with just a few model calls.
	// Four positions are enough to force the window to shift on every new character here.
	m.Context = 4
	// My prompt has five characters. With a window of four, encode keeps 'irst'.
	ids, err := m.encode("First")
	if err != nil {
		// Stop if the test prompt contains an unsupported character.
		t.Fatal(err)
	}
	// Copy the IDs so the expected window has its own backing array.
	expected := append([]int(nil), ids...)
	// Ask for three characters at temperature zero. Check each one as the generator emits
	// it.
	err = m.generate(context.Background(), ids, 3, 0, func(char string) error {
		// Start the reference calculation with an empty cache for each comparison.
		s := m.newSession()
		// Keep the most recent output scores as I replay the expected window.
		var result []float32
		for _, id := range expected {
			// Pass one ID at a time so the window gets positions zero through three.
			result = s.step(id)
		}
		// Pick the most likely character using the same greedy rule.
		next := sample(result, 0)
		// Compare the emitted character with the one calculated from the fresh window.
		if m.Vocab[next] != char {
			// Print both characters if they disagree so I can see what went wrong.
			t.Fatalf("got %q, expected %q", char, m.Vocab[next])
		}
		// Drop the oldest ID and append the expected next one for the following comparison.
		expected = append(expected[1:], next)
		// Let generation continue after a successful comparison.
		return nil
	})
	// Check for an error returned by the generator itself.
	if err != nil {
		// Report that error through the test runner.
		t.Fatal(err)
	}
}
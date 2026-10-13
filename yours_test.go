// Your test file. Nothing here is graded. Write your own tests as you
// go. Delete or change the examples below.
//
// Useful commands:
//   go test .                    // run every test in this folder
//   go test -run TestSeq .       // run only tests whose name has TestSeq
//   go test -v .                 // print each test name as it runs
//   go test -race .              // catch data races (needed for Parts 2 and 3)
//
// A good habit: when you find a bug, add a test that would have
// caught it. Then you never chase the same bug twice.
package main

import "testing"


// A smoke test. When RunSeq is implemented, this passes: the returned
// slice has the right length. It does not check that the model
// actually trains.
func TestExampleSeq(t *testing.T) {
	cfg := SeqConfig{Seed: 1, Steps: 5, BatchSize: 32, LR: 0.01}
	w := RunSeq(cfg)
	if len(w) != D {
		t.Fatalf("RunSeq returned %d weights, want %d", len(w), D)
	}
}

func TestSeqSameTwice(t *testing.T) {
	cfg := SeqConfig{Seed: 2, Steps: 10, BatchSize: 32, LR: 0.01}
	w1 := RunSeq(cfg)
	w2 := RunSeq(cfg)

	if len(w1) != len(w2) {
		t.Fatalf("lengths %d and %d", len(w1), len(w2))	
	}
	for i := range w1 {
		if w1[i] != w2[i] {
			t.Fatalf("weight %d differs: %v vs %v", i, w1[i], w2[i])
		}
	}
}

func TestRunSeqLarge(t *testing.T) {
	const seed int64 = 3
	eval := NewBatcher(seed, 1024).Next(0)
	start := Loss(Init(seed), eval)

	cfg := SeqConfig{Seed: seed, Steps: 300, BatchSize: 64, LR: 0.02}
	end := Loss(RunSeq(cfg), eval)

	t.Logf("start loss %.6f, trained loss %.6f, ratio %.1f", start, end, start/end)
	if end*50 > start {
		t.Fatalf("trained loss %.6f, want at most %.6f (50x below start %.6f)", end, start/50, start)
	}
}

// Template for Part 2. Uncomment when RunLocal works.

func TestExampleLocal(t *testing.T) {
	cfg := LocalConfig{Seed: 1, Steps: 5, BatchSize: 32, LR: 0.01, NRanks: 4}
	w := RunLocal(cfg)
	if len(w) != D {
		t.Fatalf("RunLocal returned %d weights, want %d", len(w), D)
	}
}

// Template for Part 3. Uncomment when RunWorker works. Starts one
// worker and shuts it down.
//
func TestExampleWorker(t *testing.T) {
	addr, stop, err := RunWorker("localhost:0")
	if err != nil {
		t.Fatalf("RunWorker: %v", err)
	}
	defer stop()
	if addr == "" {
		t.Fatal("RunWorker returned an empty address")
	}
}

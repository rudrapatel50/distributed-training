# Distributed Training in Go

A small data-parallel training system built three ways: a sequential trainer, a multi-goroutine trainer, and a coordinator/worker system over RPC that survives worker crashes and slow workers. Built for Rutgers CS 417 (Distributed Systems), Fall 2026.

The model is deliberately tiny: linear regression with 16 weights, mean-squared-error loss, and minibatch SGD on a seeded synthetic dataset of 8,192 examples. The interesting part is the systems work, not the math: splitting each batch, moving gradients across goroutines and processes, and still producing **bit-for-bit identical weights** no matter how the work is split or which workers fail.

## Parts

**1. Sequential trainer (`RunSeq`).** The baseline loop: draw a batch, compute the summed gradient, update `w -= LR * g / BatchSize`.

**2. Parallel local trainer (`RunLocal`).** `NRanks` goroutines, each with its own copy of the weights and a contiguous slice of every batch. Ranks send partial gradients to rank 0 over channels. Rank 0 sums them **in rank order** and sends the total back, and every rank applies the same update. There's no shared memory between ranks.

**3. Coordinator and workers over RPC (`RunWorker`, `RunCoordinator`).** Stateless workers serve `Worker.Grad` over `net/rpc`. The coordinator owns the weights, fans each batch's slices out to the workers in parallel, and sums the results in slice order.

## Fault tolerance

Each gradient request is a pure function of its arguments, so any slice can be resent to any worker without changing the answer. The coordinator relies on that:

- **Worker pool:** a buffered channel of free worker IDs. Taking a worker means receiving from the channel, so when every worker is busy the coordinator blocks instead of spinning.
- **Timeouts:** if an attempt runs past `Timeout`, the same slice goes to a different free worker. The slow attempt keeps running.
- **First reply wins:** the first successful gradient for a slice is used, and later duplicates are ignored.
- **Crashes:** a worker whose RPC returns an error is never returned to the pool, which removes it for good.

## Why results are deterministic

Floating-point addition isn't associative: `(a+b)+c` can differ from `a+(b+c)` in the last bit. Gradients are always summed in a fixed order (rank order in Part 2, slice order in Part 3), never in arrival order. So 1 rank, 8 ranks, or 4 remote workers with crashes and stragglers all produce exactly the same weights.

## Running it

Go 1.22, standard library only.

```bash
go build -o p1 .

./p1 -mode seq                       # sequential
./p1 -mode local -n 4                # 4 goroutine ranks

./p1 -mode worker -addr localhost:9001 &
./p1 -mode worker -addr localhost:9002 &
./p1 -mode coord -n 4 -workers localhost:9001,localhost:9002
```

All three modes print the same final loss. To run workers on another machine, listen on `0.0.0.0:PORT` and pass `HOST_IP:PORT` to the coordinator.

## Testing

```bash
go test -race .
```

The project was tested with the race detector across 1-16 slices, with workers stopped between steps, killed mid-call, slowed down by 200-500 ms per call, or never reachable. In every case the final weights matched a healthy run bit for bit.

## Files

| File | Contents |
|---|---|
| `p1.go` | All three trainers, the worker, and the coordinator |
| `sealed.go` | Provided by the course: model, dataset, RPC types (unmodified) |
| `yours_test.go` | Tests |

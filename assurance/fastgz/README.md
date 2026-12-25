# fastgz reservation window

The invariant is that the number of unretired reservations cannot exceed
four times the worker count. With two workers, pause the ordered writer,
complete seven reservations and let both workers observe 7. A separate
unconditional increment admits indices 7 **and 8**, yielding nine reservations
for eight slots. This is a scheduling limit violation, not evidence of corrupt
bytes or a hang. Both decoder paths now only reserve the observed index if
it is still current. The retirement cursor only increases, so an old snapshot
can delay a new claim but cannot open extra capacity. As before, error teardown
advances the cursor to the total to let waiting threads exit.

- `python3 -B assurance/fastgz/window.py --rust` searches two and three
  workers, checks that the original algorithm violates the bound and replays
  the distinct reservation decisions through the actual Rust helper. Omit
  `--rust` for model-only execution.
- In `assurance/fastgz`, run `java -cp /path/to/tla2tools.jar tlc2.TLC -workers 1 Window`.
  Repeat with AtomicClaim set to FALSE in a copy of the config to obtain the
  original counterexample. CI requires the specific invariant failure.
- The model abstracts channels, ordered buffering, scheduling fairness and
  I/O. It permits delayed retirement and collapses out-of-range fetches.
  It proves neither general liveness nor a bound on total process memory.

In the multi-member reader the cursor advances upon ordered dequeue, before
output I/O finishes. The limit covers reservations relative to this cursor.

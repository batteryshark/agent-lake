## Current State
- The export writes rows by order ID. The agent reports 4 passing tests, including a retried upload [claude:demo-host:duplicate-orders#9].
- Not yet run against the live nightly job [claude:demo-host:duplicate-orders#9].

## Dead Ends
- Removing duplicates by timestamp failed its test because two real orders can share one [claude:demo-host:duplicate-orders#99]. Only reopen this if timestamps become unique.

## Reopen Checklist
1. Run `python -m unittest test_export.py` again.
2. Force one retry in the nightly job and compare order counts.

## Key Anchors
- The user's decision: order ID is the idempotency key, and no real order may be dropped [claude:demo-host:duplicate-orders#6].

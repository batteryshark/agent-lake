## Goal and Outcome
The goal was a nightly report under 60 seconds, down from 9 minutes, with unchanged totals [claude:demo-host:tide-1#1]. It was met: the principal ran the report, saw 41 seconds, and found Monday's total correct at 431 [claude:demo-host:tide-2#4].

## What Mattered
- Profiling before the second attempt. It put 8 of the 9 minutes in one query that scanned every reading for each station [claude:demo-host:tide-1#6].
- An index on station and day, checked by comparing January's totals with the old report [claude:demo-host:tide-2#2].

## Failed Interventions
Caching the daily totals was reported as a fix without showing a check of the totals [claude:demo-host:tide-1#3]. It ran in 48 seconds but dropped late readings, giving 412 instead of 431 for Monday, and was removed [claude:demo-host:tide-1#4].

## Cost and Alternatives
The cache was built and then removed. No time or spending is recorded for either step. A rewrite in another language was ruled out because the report has to be maintained [claude:demo-host:tide-2#1].

## Coverage Gaps
The raw output of the comparison is not shown, so the claim that all 31 daily totals match rests on the agent's report [claude:demo-host:tide-2#3].

# Quickstart: Registered Signal Event Analysis

After the feature is implemented, prepare an event CSV with `timestamp,direction,event_id` rows in ascending timestamp order and an OHLC CSV accepted by the existing loader. Use explicit timezone offsets in event timestamps or supply the timezone explicitly.

Example invocation:

```bash
fwbg analyze market.csv \
  --signal-file events.csv \
  --event-horizon 15 \
  --research-id S-NNNN \
  --note "measure post-event directional price response"
```

The command records the analysis before loading the files, reads only data before the card cutoff, and reports descriptive price changes and exclusions. These observations do not represent fills or strategy performance. Check exact bar alignment and incomplete-window behavior with the hand-calculated fixtures before using research data.

If sign permutations are requested, the output states the conditional exchangeability assumption: under the null, long/short labels must be exchangeable across included events given their observed counts. Clustered or persistent signal directions can violate this assumption, so the resulting tail probability is not a general-purpose significance claim.

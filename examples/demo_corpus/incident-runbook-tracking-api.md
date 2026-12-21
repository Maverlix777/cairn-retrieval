# Incident runbook: tracking API latency

Use this runbook when the p95 latency of the tracking API stays above 800 ms for ten minutes. The on-call engineer owns the incident until a handover is written down in the incident channel.

First check the cache hit ratio on the Redis dashboard. A ratio below 70 percent usually means the warm-up job failed after a deploy. Restart the warm-up job with `make warmup` and wait five minutes before looking at anything else.

If the cache looks healthy, look at the database connection pool. The pool size is 40 connections per instance. When more than 35 are busy for several minutes, scale the API from 6 to 10 instances using the autoscaling override named `burst-tracking`.

After the incident, the on-call engineer writes a short review within two working days. The review lists the timeline, the customer impact and one follow-up action with an owner.

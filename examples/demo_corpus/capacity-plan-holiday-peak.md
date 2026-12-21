# Capacity plan: holiday peak

Last year the peak week handled 2.1 million scan events per day, about three times a normal day. We plan for four times a normal day this year.

The tracking API will run on 10 instances during the peak week instead of 6, and the event queue gets a second consumer group so that replays do not slow down live traffic. Load tests run on 12 and 14 November against a copy of last year's traffic.

A freeze on non-critical deployments starts on 20 November and ends on 2 January. Emergency fixes need approval from the engineering manager.

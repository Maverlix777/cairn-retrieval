# ADR 007: Use a durable event queue between scanners and the tracking store

Status: accepted. Parcel scanners used to write directly to the tracking store. During the autumn peak this caused lost updates whenever the store was restarted.

Decision: scanners publish scan events to a durable queue, and a small consumer applies them to the store in order per parcel. The queue keeps events for seven days so that a consumer bug can be fixed and the events replayed.

Consequences: a scan can appear in the customer view up to 20 seconds late. The support team was told about this delay. Ordering is guaranteed per parcel identifier, not across parcels.

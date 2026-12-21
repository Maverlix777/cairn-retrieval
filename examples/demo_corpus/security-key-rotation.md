# Security procedure: rotating service credentials

Service credentials for the tracking store are rotated every 90 days. The rotation is done by the platform team and never by individual developers.

The procedure creates a second credential, updates the secret manager entry, restarts the consumers one by one and finally disables the old credential. If a consumer fails to start, stop the rotation and keep both credentials active until the cause is understood.

Developers must never paste credentials into chat, tickets or pull requests. If this happens by accident, report it to the platform team immediately so that the credential can be rotated out of schedule.

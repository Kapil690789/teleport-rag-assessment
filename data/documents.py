"""
data/documents.py
10 technical paragraphs about a logistics/air-cargo platform.
Covers: peak load, routing, APIs, ML models, storage, security, monitoring.
"""

DOCUMENTS: list[str] = [
    # 0
    "The system employs a horizontal auto-scaling architecture to handle peak load "
    "conditions. When incoming shipment requests exceed 80% of baseline throughput, "
    "the orchestration layer spins up additional processing nodes within 90 seconds. "
    "Load balancers distribute traffic using a weighted round-robin algorithm, "
    "ensuring no single node exceeds its capacity threshold during demand surges.",

    # 1
    "Route optimisation is performed by a graph-based algorithm that models air-cargo "
    "networks as directed weighted graphs. Edge weights encode a composite score of "
    "distance, fuel cost, carrier availability, and historical delay probability. "
    "The solver runs Dijkstra's algorithm with an A* heuristic for time-critical "
    "shipments, reducing average routing latency by 34% compared to naive shortest-path.",

    # 2
    "All external API integrations use an asynchronous event-driven pattern backed by "
    "a Kafka message broker. Each carrier partner publishes status updates to dedicated "
    "topics. Downstream consumers parse these events and update the central shipment "
    "tracking ledger in real time. Idempotency keys prevent duplicate processing during "
    "network retries, guaranteeing exactly-once semantics.",

    # 3
    "The machine learning pipeline for estimated time of arrival (ETA) prediction "
    "ingests historical shipment records, real-time weather data, and airport congestion "
    "indices. A gradient-boosted tree model is retrained nightly on a rolling 90-day "
    "window. Feature engineering includes cyclical encoding of departure hour and "
    "categorical embeddings for origin-destination airport pairs.",

    # 4
    "Document storage for airway bills, customs declarations, and invoices uses an "
    "object storage backend with versioning enabled. Every document write triggers an "
    "immutable audit log entry containing the actor identity, timestamp, and SHA-256 "
    "hash of the payload. Regulatory retention policies are enforced automatically "
    "via lifecycle rules that archive documents after 7 years.",

    # 5
    "The authentication layer implements OAuth 2.0 with PKCE for browser clients and "
    "mutual TLS for machine-to-machine service communication. JSON Web Tokens (JWT) "
    "carry scoped claims and expire after 15 minutes. Refresh tokens are stored in "
    "HTTP-only cookies, isolated per environment, and rotated on every use to prevent "
    "token replay attacks.",

    # 6
    "Real-time monitoring is built on a three-tier observability stack: metrics are "
    "collected by Prometheus with 15-second scrape intervals, logs are aggregated in "
    "an Elasticsearch cluster, and distributed traces are captured via OpenTelemetry. "
    "Alerting rules trigger PagerDuty notifications when the 99th-percentile API "
    "response time exceeds 500 ms for more than two consecutive minutes.",

    # 7
    "The eCommerce fulfilment module integrates with major marketplace APIs through a "
    "unified adapter layer. Each adapter normalises marketplace-specific order schemas "
    "into an internal canonical model before forwarding to the warehouse management "
    "system. Webhook callbacks notify sellers of status transitions — from picked to "
    "packed to dispatched — with end-to-end latency under 3 seconds.",

    # 8
    "Database sharding is implemented across three geographic regions to minimise "
    "read latency for globally distributed operations teams. A consistent-hashing ring "
    "determines shard assignment based on shipment ID. Cross-shard queries are handled "
    "by a query fan-out layer that aggregates partial results and applies a merge-sort "
    "before returning the final paginated response.",

    # 9
    "Disaster recovery follows an active-passive configuration with a recovery time "
    "objective (RTO) of 4 hours and a recovery point objective (RPO) of 15 minutes. "
    "Continuous WAL streaming replicates the primary database to a standby in a "
    "separate availability zone. Monthly failover drills validate the runbook and "
    "surface any configuration drift before it can affect production.",
]

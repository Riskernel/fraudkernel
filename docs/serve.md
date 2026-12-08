# Serve a detector

`fraudkernel.serve` scores one event per request over HTTP, keeps the alerts it raises in a SQLite file, writes one JSON line
per decision, and shows an operations screen for the people who review alerts. It is a reference service: small, readable and
safe by default, not a tuned production system.

```bash
pip install 'fraudkernel[serve]'
export FRAUDKERNEL_API_KEY='a-long-random-key-of-your-own'
fraudkernel serve --db alerts.db --log decisions.jsonl --policy src/fraudkernel/policy/demo/policy.yaml
```

The key is read from the environment only (never a flag, so it stays out of shell history). There is no default key: the
service refuses to start without one, and refuses a key shorter than 16 characters. Without a saved model, the command fits a
demo detector on a simulated world at start-up; `--model DIR` saves it there and loads it next time. Pass `--policy PATH` to
attach a validated `PolicyBundle` (mapping tree contributions to custom reason codes and populating `recommended_action` and
`policy_version`), and `--use-labels` to enable trailing `*_known_fraud` features updated live whenever an analyst confirms an
alert as `fraud`.

## Score an event

```bash
curl -s -H "X-API-Key: $FRAUDKERNEL_API_KEY" -H 'content-type: application/json' \
  -d '{"event_id": 900000001, "event_time": "2025-01-01T00:00:00Z", "account_id": 7, "event_type": "payment", "rail": "card_cnp", "amount": 42.0}' \
  http://127.0.0.1:8000/v1/score
```

The body is an `Event` (see `fraudkernel schema Event`); the answer is a `Score` with the risk score, the model version and
reason codes. Reason codes come from the detector's own `explain` method when it has one; otherwise `DetectorScorer` calls
`fraudkernel.explain.explain_detector`, which reads LightGBM tree contributions. So the LightGBM-backed detectors (the
demo scorer, `gradient_boosting`, is one) return up to three reasons per score, and a detector with no tree model (a rule
engine, or the scikit-learn fallback used when LightGBM is absent) returns an empty list.

| Route | What it does |
|---|---|
| `GET /healthz` | Liveness, no key needed. |
| `POST /v1/score` | Score one event. A score at or above the alert threshold also stores an alert. |
| `POST /v1/agent-risk/score` | Score an autonomous agent tool proposal (`{"proposal": ..., "telemetry": ...}` or `"snapshot"`), returning `AgentRiskResponse`. |
| `GET /v1/alerts`, `GET /v1/alerts/{id}` | List alerts (filter by status) or read one with its event and reasons. |
| `POST /v1/alerts/{id}/label` | Mark an alert `fraud` or `legit`; confirmed `fraud` verdicts feed back into `IncrementalFeatureProvider.observe_label` when label features are enabled. |
| `GET /v1/stats` | Counts (`scored`, `duplicates`, `clamped`, `labels_fed_back`), active `policy_version`, and latency percentiles measured by this process. |

A retry is safe: an event id sent again with the same content returns the first score and changes nothing (the stats count it
under `duplicates`). The same id with different content gets 409. The service remembers the last 100,000 event ids, in memory.

Send the key as `X-API-Key` or `Authorization: Bearer`. Requests over the body size cap get 413, too many requests get 429 with
a `Retry-After` header, and malformed events get 422. The JSON API and the screen have separate rate-limit buckets, so a busy replay does not lock
you out of the screen. The service publishes no OpenAPI page. `--help` shows the limits and their defaults.

## The operations screen

Open `http://127.0.0.1:8000/`, sign in with the key (the page sets an HTTP-only, same-site cookie), and review the open alerts.
Each row opens a detail panel with the reason codes and the event, and the Fraud and Legit buttons label it. The pages are
rendered by the server; the only script is the vendored [htmx](https://htmx.org) file (Zero-Clause BSD licence, text in
`src/fraudkernel/serve/static/LICENSE`). The page policy allows scripts and styles from the service itself only, and everything
an event contains is escaped before it is shown.

## The decision log

One JSON object per line, appended for every scored event: time, event id, account, amount, score, `pass` or `flag`, the
threshold, the alert id, reason codes, model version and latency. It is plain text you can `grep` or load with pandas. It never
holds an API key.

## Replay a simulated world

```bash
fraudkernel replay --url http://127.0.0.1:8000 --n-events 2000 --limit 500 --rate 50
```

The replay sends only what a decision could see at the time. The simulator's truth columns and the label process stay behind.

## Run it in a container

`deploy/` holds a Dockerfile and a compose file with two services: `api` (bound to the host's loopback only, read-only
filesystem, no extra capabilities, non-root user) and `replay`, which waits for `api` to report healthy and then streams a
simulated world into it.

```bash
cd deploy && cp .env.example .env     # then set FRAUDKERNEL_API_KEY in .env
docker compose up --build
```

Put a TLS-terminating proxy in front before the service is reachable from anywhere but your own machine.

## How features are computed

Serving and training use the same incremental engine, `fraudkernel.features.IncrementalFeatureEngine`, which is checked
against the batch feature table: on a stream longer than any buffer, with missing ids in every id column, the served feature
rows equal the batch rows to within 1e-9. Event times arrive with microsecond resolution while the simulator stores
nanoseconds, so the check feeds both sides the same microsecond times. The engine keeps its state in memory, so a restart is a cold start: histories begin empty and
scores for returning entities differ until they build up again. State grows with the entities and events seen, not with a
fixed buffer.

Time handling follows from that. Events are expected roughly in time order.

- **One shared clock.** The service keeps one clock for all entities: the latest event time it has accepted. Every event
  older than the clock is a late event (below), whichever entity sent it. So a client whose events run ahead of the true time
  by up to the future limit (next bullet) still biases the features of every other entity: their events are placed at that
  client's time, their gaps since the previous event shrink to zero or to the spacing of the ahead-running client's posts, and
  window counts shift by up to the limit (300 seconds by default). A key holder can keep this up indefinitely by posting a
  fresh future-dated event before the clock catches up. The bias is bounded and visible in the `clamped` counter, and keys
  belong to trusted clients, but it is not removed.
- **Late events.** An event older than the clock is processed at the clock and counted under `clamped` in the stats. It sees
  every earlier arrival, including ones at the same time, so a burst that arrives a little out of order still counts its own
  members. It is also stored at the clock, not at its true time, so for a late event the served features differ from the
  batch table, and so do the features of LATER on-time events of the same entity: their gap since the previous event is
  shorter than the true gap, and the late event stays in their windows for as long as the distance it was clamped by.
- **Ties.** Events with equal times do not see each other, as in the batch table, with one exception: a late event of ANY
  entity first commits everything waiting at the clock, so an in-order event at that same time that arrives after it does
  see the earlier ones (batch would not). The service keeps at most 10,000 events waiting at one instant: the event that
  brings the count to 10,000 commits them, so beyond that the later events at that instant do see the earlier ones. The
  feature engine itself has no such cap (`max_pending=None`), so `check_parity` and `replay_features` equal the batch table on
  any frame, however many events share a time.
- **Future times.** An event more than 300 seconds ahead of the server clock is refused with 422. The limit is set with
  `IncrementalFeatureProvider(max_future_skew_s=...)` and saved in `serve.json`; the command line has no flag for it.
- **No lower bound.** A replay of 2025 data is accepted. Do not mix a replay of past data with real-time events in one
  service. One POST dated today during a replay moves the clock to today and, from then on, nothing leaves a window while
  the clock stays there: the replay events after it are clamped to it, so their counts and sums only grow (false alerts, the
  opposite of missed ones), `secs_since_prev` is 0, and the history lists keep growing. Only a restart clears it.
- **Time zones.** A time without an offset is read as UTC; send `Z` or `+hh:mm`. A naive local time east of UTC (for
  example UTC+9) is refused as ahead of the clock only while the event is fresher than the offset; an old event stamped that
  way reads as past and is accepted. A naive client west of UTC (UTC-5) on its own is not clamped or refused at all: its
  events are read as 5 hours earlier than they happened, so `clamped` stays 0 and features such as `hour` are wrong (07:00
  local is scored as 07:00 UTC, not 12:00). Only when a correct client has moved the clock past it are the UTC-5 events
  clamped, and then the gap since its previous event is 5 hours instead of the true gap.
- **Retries.** A retry after a failure is safe only within the last 256 events: those are remembered, so the same event does
  not enter a history twice. After more than 256 other events a retry is scored as new, enters history again and sees its own
  first copy. A retry whose content changed (for example a corrected time) is a new event and enters twice.
- **Event ids.** Use a unique id per event. After a restart, or beyond the last 100,000 ids, a reused id is scored as new,
  but the alert store keeps the first alert for that id (`INSERT OR IGNORE`).
- **Memory.** State for idle entities is never evicted, so memory grows with the entities seen. This has not been measured.

## Swapping the feature engine

The service calls one `features_for` method to build features for an event. Another provider with the same method can replace
the incremental one without touching the service, the store or the app.

## Live analyst label feedback and agent bridge

- **Label feedback.** Labeling an alert `fraud` (via `POST /v1/alerts/{id}/label`, the operations screen, or `DecisionService.label_alert`) routes the confirmed verdict into `IncrementalFeatureProvider.observe_label` (idempotently per `event_id`). When the feature spec has `use_labels=True` (`fraudkernel serve --use-labels`), subsequent events for the same account, device, IP or counterparty immediately reflect the updated trailing 30-day `*_known_fraud` count without leaking into earlier or same-instant events.
- **In-process agent bridge.** Use `FraudKernelRiskBridge(scorer, policy=..., conformal=...)` to score autonomous financial agent proposals in-process (both `.score_proposal(...) -> AgentRiskResponse` and duck-typed `.score(...) -> BridgeAssessment` with exact `Decimal` risk scores). See [Agent Risk Bridge](bridge.md).

# Scenarios

fraudlab v0.1 ships four scenarios that share one entity graph (accounts, devices, IPs, beneficiaries,
merchants, super-nodes), one label process and one cost model.

| Scenario | What it models |
|---|---|
| Card-not-present with card testing | Small probing charges before larger purchases |
| Instant payments and APP scams | Scam payments moved through mule chains |
| Account takeover | Login from a new device followed by a payout-method change |
| Sign-up and promo abuse | Many accounts sharing devices to farm promotions |

Exact `fraudlab.make` names, columns and defaults (each cited or labelled "illustrative") are in the
design note, `docs/design.md`.

## The label process

- Chargeback labels arrive after a delay, so recent events are unlabelled at training time.
- Some labelled "fraud" is friendly fraud (the cardholder disputes a legitimate purchase).
- Only reviewed alerts get labels, which creates selection bias.

## The cost model

Dollar loss per missed fraud, review cost per alert, customer friction, and a daily queue capacity.

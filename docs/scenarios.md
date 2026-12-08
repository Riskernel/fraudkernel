# Scenarios

`fraudkernel.make(scenario, seed=0, n_events=100_000, **options)` returns one `pandas.DataFrame`, sorted by time, with
exactly `n_events` rows. The same arguments give the identical frame. `fraudkernel.list_scenarios()` lists the scenarios
below. All scenarios share one column layout, one entity graph, one label process and one cost model; a column that does not
apply holds `-1`, `0` or `none`. Every default is cited or labelled illustrative in the
[design notes](design.md).

| name | what it models | the label problem it stresses |
|---|---|---|
| `cnp_card_testing` | Card-not-present purchases, bot card testing, cash-out, one-off stolen cards | disputes arrive late; friendly fraud adds noise |
| `app_scam_mules` | Instant payments, authorised-push-payment scams, mule chains | the victim authorised it; reports come late |
| `ato_payout_change` | Credential stuffing and account takeover with a payout-method change | stuffing is almost never reported |
| `promo_abuse` | Sign-up bonus abuse by device farms and referral rings | many accounts, one operator |
| `credit_bust_out` | A fabricated identity builds a clean record, raises its limit, spends it and never repays | the label arrives only at charge-off, after the loss |
| `refund_abuse` | Refund-as-a-service and order-status reset loops | real customers, honest-looking single events |

Each diagram below shows the order of events inside one fraud case. Read left to right as time.

## `cnp_card_testing`

A bot probes stolen card numbers with tiny payments on a weakly protected form, then spends the live ones.

```mermaid
flowchart LR
    A["burst of tiny charges<br/>digital goods or donation"] --> B["most cards fail,<br/>a few are live"]
    B --> C["one large purchase<br/>hours later"]
    C --> D["chargeback weeks later"]
    A -. "friendly fraud on honest<br/>purchases adds noise" .-> D
```

Typologies: `card_testing`, `card_cashout`, `stolen_card`. See [case 015](notebooks/04_card_testing_on_donation_forms.ipynb).

## `app_scam_mules`

The victim sends the payment themselves. The money then hops through mule accounts to a cash-out destination.

```mermaid
flowchart LR
    V["victim pays a new payee<br/>long session"] --> M1["mule 1"]
    M1 --> M2["mule 2"]
    M2 --> M3["mule n"]
    M3 --> X["external cash-out"]
    M1 -. "same operator:<br/>shared device and IP" .- M2
```

Typologies: `app_scam_payment`, `mule_hop`. See [case 020](notebooks/cases/020_mules_for_hire.ipynb).

## `ato_payout_change`

```mermaid
flowchart LR
    CS["credential stuffing<br/>failed logins across many accounts"] --> L["login from a new device<br/>behind a proxy"]
    L --> P["payout method changed<br/>to an attacker destination"]
    P --> W["1 to 3 withdrawals<br/>within hours"]
```

Typologies: `credential_stuffing`, `ato_takeover`. See [case 010](notebooks/03_new_payout_method_added.ipynb).

## `promo_abuse`

```mermaid
flowchart LR
    O["one operator"] --> A1["account 1"] & A2["account 2"] & A3["account n"]
    A1 & A2 & A3 --> B["sign up and redeem bonus<br/>within minutes"]
    B --> D["cash out to one shared destination"]
```

Typologies: `promo_farm`, `referral_ring`. See [case 018](notebooks/cases/018_welcome_bonus_farm.ipynb).

## `credit_bust_out`

Three stages per fraud identity, recorded in `hop`. The scenario exists for its label process: the issuer learns the
identity was fake only at charge-off, months after the last charge.

```mermaid
flowchart LR
    S0["stage 0, build-up<br/>small purchases, paid in full"] --> S1["stage 1, pump<br/>credit limit raised"]
    S1 --> S2["stage 2, run-up<br/>large charges, mostly at ring merchants"]
    S2 --> N["no payment ever"]
    N --> CO["charge-off: the label arrives"]
```

Honest customers are noisy on purpose: some carry a balance, some get limit increases, a few spend a lot in one week.
See [case 016](notebooks/cases/016_good_customer_then_gone.ipynb).

## `refund_abuse`

Two typologies abuse the refund and payout steps on a delivery marketplace.

```mermaid
flowchart LR
    subgraph refund_service
      B1["customer buys"] --> K["keeps the item"] --> R["'not received' refund<br/>weeks later, full price"]
    end
    subgraph order_reset
      D1["order delivered and paid"] --> RS["reset to 'in process'"] --> D2["reassigned to a controlled driver,<br/>paid again"]
      D2 --> RS
    end
```

The tell in `refund_service` is the account's refund history, not any single event. See
[cases 008 and 009](notebooks/cases/008_009_refunds_and_resets.ipynb).

## Episode scenarios

Further scenarios back case notebooks and are not part of the six-scenario benchmark set. They live in a separate
registry: `fraudkernel.make` accepts them, and `fraudkernel.list_scenarios(episodes=True)` lists them with the six above.

| name | what it models | case |
|---|---|---|
| `ramp_scam_wires` | Scam victims paying a crypto exchange from a bank account (small trial transfers, then larger wires), and a bank-insider run of very large wires | [case 011](notebooks/cases/011_pig_butchering_ramps.ipynb) |
| `wallet_layering` | One large theft from a treasury account, split into tranches and forwarded through fresh wallets, with labels that arrive days late | [case 012](notebooks/cases/012_bybit_laundering.ipynb) |
| `funnel_accounts` | Batches of fake-ID accounts that are funded and emptied (`fake_id_account`), and student-aid refund mules that forward a share (`ghost_refund`) | [case 013](notebooks/cases/013_onlyfake_fake_ids.ipynb), [case 017](notebooks/cases/017_ghost_students.ipynb) |

## `funnel_accounts`

An episode replay, not one of the six headline worlds: `fraudkernel.make("funnel_accounts")` accepts it, and
`list_scenarios(episodes=True)` lists it. It carries two typologies.

```mermaid
flowchart LR
    O["one operator"] --> A1["account 1"] & A2["account 2"] & A3["account n"]
    A1 & A2 & A3 --> F["outside funding credit, or school-labelled credit"]
    F --> X["most of it moves out within hours or days<br/>to destinations the operator shares"]
```

Typologies: `fake_id_account` (batch-opened accounts funded and emptied) and `ghost_refund` (mule accounts that
receive school-labelled credits and forward a share). Honest students also receive school-labelled credits, so the
credit alone is not the tell. Cases 013 and 017 replay it.

## Realism rules

The scenario generators draw each fraud type separately, so after drawing, `fraudkernel.sim.realism.blend` mixes the
populations so that no single raw signal is a label. A test requires a single-column AUC below 0.95 for `geo_km`,
`session_sec`, `amount` and `category`. Parameters are fixed in the design notes before any headline notebook runs; if a
result is weaker than hoped, the text changes, not the data.

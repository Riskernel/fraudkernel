# Design note: the fraudkernel simulator

This note says what `fraudkernel.sim` models, why, and where every default comes from. It is written
to be checked: every default is either cited or labelled **illustrative**, meaning a plausible
setting chosen by the author, not a measured fact. The simulator is written from scratch with
numpy and uses only standard published building blocks (lognormal delays, Zipf popularity,
Poisson counts). No code or data from any other fraud project is used.

**Rule for the headline results.** Parameters are fixed here, before the headline notebook is run.
If a result is weaker than hoped, the words change, not the data.

## 1. Why a new simulator

Public fraud datasets such as Kaggle's `creditcard.csv` give you a table of rows and a random
train/test split. Real fraud teams face things a random split hides:

1. Labels arrive late. A chargeback or a victim report can come weeks after the event.
2. Labels are noisy. A real customer sometimes disputes a purchase they made (friendly fraud).
3. Labels are biased. Only alerts that an analyst reviews get a fast, reliable label.
4. Fraud is organised. Mule chains, shared devices and shared payout destinations link events.
5. Money moves on several payment rails with different reversibility.
6. Teams have an alert budget (analyst capacity) and care about dollars, not only counts.

`fraudkernel.sim` builds a world with all six, with a seed, so a result can be reproduced.

## 2. What you get

```python
import fraudkernel

df = fraudkernel.make("cnp_card_testing", seed=0, n_events=100_000)
```

`fraudkernel.make(scenario, seed=0, n_events=100_000, **options)` returns one `pandas.DataFrame`,
sorted by time, with exactly `n_events` rows. Same arguments give the identical frame.
`fraudkernel.list_scenarios()` lists the six scenarios:

| name | what it models |
|---|---|
| `cnp_card_testing` | Card-not-present purchases, bot card testing, cash-out, one-off stolen cards |
| `app_scam_mules` | Instant payments, authorised-push-payment (APP) scams, mule chains |
| `ato_payout_change` | Credential stuffing and account takeover with a payout-method change |
| `promo_abuse` | Sign-up bonus abuse by device farms and referral rings |
| `credit_bust_out` | A fabricated identity builds a clean record, raises its limit, spends it, never repays |
| `refund_abuse` | Refund-as-a-service and order-status reset loops on a delivery marketplace |

Columns (the same in every scenario; a column that does not apply holds `-1`, `0` or `none`):

| column | meaning |
|---|---|
| `event_id`, `event_time` | row id and timestamp (UTC, naive) |
| `account_id`, `device_id`, `ip_id`, `counterparty_id`, `counterparty_type` | entity ids; the counterparty is a merchant, an account, a payout method, an external destination or a promo |
| `event_type`, `rail` | what happened (`purchase`, `transfer`, `login`, `withdrawal`, ...) and on which rail (`card_cnp`, `instant`, `ach`, `wire`, `wallet`) |
| `amount`, `category` | dollars; merchant category where relevant |
| `geo_km`, `session_sec` | two raw behavioural signals (distance from the usual place, session length) |
| `referrer_id`, `case_id`, `hop` | referral link; the fraud case an event belongs to; its position in the case |
| `typology`, `is_fraud` | the true fraud type (`legit` if none) and the true label |
| `friendly_fraud` | true legit event that will be disputed anyway |
| `legacy_score`, `reviewed`, `review_time` | a noisy hand-rule risk score and whether the legacy queue reviewed the event |
| `observed_label`, `label_source`, `label_time` | what the team learns: label (missing if never learned), where it came from (`review`, `report`, `none`) and when it arrives |
| `loss_usd` | dollars lost if this fraud event is not stopped |

Column roles (also in the data card as `roles`, and as `fraudkernel.FEATURE_COLUMNS`, `LABEL_PROCESS_COLUMNS`, `TRUTH_COLUMNS`): **truth** is `is_fraud`, `typology`, `case_id`, `hop`, `friendly_fraud`, `loss_usd` (`loss_usd > 0` and `case_id >= 0` hold only on fraud, so each is a perfect label); the **label process** is `observed_label`, `label_source`, `label_time`, `reviewed`, `review_time`; everything else is a feature. `fraudkernel.make(..., view="observable")` returns features plus the two label columns `labels_as_of` needs. Truth exists for scoring; never train on it.

Column roles (also in the data card as `roles`, and as `fraudkernel.FEATURE_COLUMNS`, `LABEL_PROCESS_COLUMNS`, `TRUTH_COLUMNS`): **truth** is `is_fraud`, `typology`, `case_id`, `hop`, `friendly_fraud`, `loss_usd` (`loss_usd > 0` and `case_id >= 0` hold only on fraud, so each is a perfect label); the **label process** is `observed_label`, `label_source`, `label_time`, `reviewed`, `review_time`; everything else is a feature. `fraudkernel.make(..., view="observable")` returns features plus the two label columns `labels_as_of` needs. Truth exists for scoring; never train on it.

`is_fraud` and `typology` are the simulator's truth and exist for scoring. A model trained
honestly uses only `observed_label` as of the training date; `fraudkernel.sim.labels_as_of(df, t)`
builds exactly that (section 4).

## 3. Scenarios

All six share the entity graph (section 3.5), the label process (section 4) and the cost
model (section 5). All sizes, rates and amounts below are illustrative.

### 3.1 `cnp_card_testing`

- Legitimate traffic: purchases at merchants with Zipf popularity across eight categories
  (grocery, food delivery, electronics, digital goods, travel, donation, apparel, subscription).
  Basket sizes are lognormal around a per-category median.
- `card_testing`: a bot runs a burst (median about 30 charges, minutes apart) of tiny amounts
  (0.5 to 5 dollars) on a merchant in a weakly protected category (digital goods or donation),
  over random card numbers, from a small set of attacker devices behind popular proxy IPs.
- `card_cashout`: some tested cards are used for one large purchase hours later.
- `stolen_card`: isolated fraud on a stolen card from an attacker device.
- Default fraud rate 1% of events, split 55/15/30 across the three typologies.
- Friendly fraud: 0.3% of legitimate purchases are later disputed.

### 3.2 `app_scam_mules`

- Legitimate traffic: transfers on instant, ACH and wire rails. Payees repeat (a payee slot is
  drawn from a geometric-like distribution, so most payments go to a known payee) and a few
  percent of transfers are large (rent, deposits).
- `app_scam_payment`: the victim sends 1 to 3 large payments (median about 2,500 dollars) to a
  new payee, with a long session. The payment is authorised by the victim, so it looks normal on
  the account side.
- `mule_hop`: the money moves from mule to mule (chain of 2 to 5 mule accounts) and ends at an external cash-out
  destination. Each hop waits hours, not minutes: the lag before a hop is lognormal with a median of 4 hours (sigma 1.2),
  drawn per hop (`sim/scenarios/app.py`, illustrative). Each hop passes on about 98.5% of the victim's total, compounded
  per hop (`0.985 ** hop`, times a uniform factor between 0.97 and 1.0 that is drawn per hop and does not compound), so a
  chain loses a small share per hop, not a large one. The realism blend (`sim/realism.py`, section 3.6) then replaces some
  fraud amounts with an honest amount, because `mule_hop` and `app_scam_payment` are not in its keep-amount list: with
  probability 0.80 per event for a skilled operator (40% of cases) and 0.10 for the rest. A blended hop therefore does not
  follow the chain, which is why a chain can show an amount far below its neighbours (the 79.45 hop between 7,304.52 and 7,057.14 in the case-020
  chain of notebook 01 has exactly that shape). That is a property of the blend, not of how mules skim. Entry mules are
  reused across cases with a Zipf law, so a few mules are super-nodes in the beneficiary graph.
  Mules run by the same operator (six per operator) share a device and an IP.
- Default fraud rate 0.5% of events.
- No friendly fraud: the victim authorised the payment.

### 3.3 `ato_payout_change`

- Legitimate traffic: logins, a few failed logins, purchases, withdrawals, and rare benign
  payout-method changes.
- `credential_stuffing`: bursts of failed logins from one attacker device over many accounts.
  Almost never reported, so almost never labelled.
- `ato_takeover`: failed logins, a login from a new device behind a popular proxy, a payout-method
  change to an attacker destination (destinations are reused across cases), then 1 to 3 withdrawals
  within hours.
- Default fraud rate 0.6% of events (40% credential stuffing). Friendly fraud: 0.2% of legitimate
  withdrawals are disputed.

### 3.4 `promo_abuse`

- Legitimate traffic: every user signs up; about 70% redeem a sign-up bonus; about 8% are
  referred by an earlier user (and the referrer gets a bonus); then purchases.
- `promo_farm`: one operator opens many accounts (median about 40) on a few shared devices and IPs;
  each account signs up, redeems the bonus within minutes and cashes out to a shared destination.
- `referral_ring`: accounts refer each other in a chain to collect referral bonuses; devices are
  distinct, IPs come from a small proxy pool.
- Default fraud rate 3% of events. No friendly fraud.

### 3.5 Shared entity graph

- **Accounts** have a heavy-tailed activity level (lognormal), a primary and a secondary device,
  and a home IP.
- **Shared devices:** a few percent of accounts reuse another account's device (households), and a
  tiny share use a small pool of public devices with a Zipf tail (kiosks): device super-nodes.
- **IP super-nodes:** a few percent of accounts sit behind a small set of carrier or office NAT
  addresses with a Zipf tail. Attackers use a proxy pool with a Zipf tail, so a popular proxy is
  also a super-node, and is also used by legitimate users in the roaming share of events.
- **Attackers:** rings control device blocks and reuse payout or cash-out destinations, so
  fraud events are linked by devices and destinations, while legitimate events mostly are not.
- `fraudkernel.sim.degree(df, "device")` and `entity_edges` expose the graph; `mule_chains` gives chain
  lengths.

### 3.6 Legit/fraud overlap (realism blend)

Scenario generators draw each typology separately, which leaves single signals that are almost labels
(an early build had raw `geo_km` at AUC 1.000 in `promo_abuse`, and every `cashout` was fraud). After
drawing, `fraudkernel.sim.realism.blend` mixes the two populations. All rates are **illustrative** and are `SimConfig` options. History: the blend was added after a first score table,
and the `app_scam_mules` mule parameters were changed after notebook 01 showed that scenario
perfectly separable. Each change made the data harder, not the headline bigger; a test keeps its honest
AUC below 0.99 at seed 0. Defaults are frozen for v0.1:

| option | default | what it models |
|---|---|---|
| `legit_travel_rate` | 0.10 | honest events with a far-away `geo_km` (travel, VPN, roaming): lognormal, median 900 km |
| `legit_quick_session_rate` | 0.25 | honest events with a 3 to 25 second session (autofill, one-tap checkout) |
| `legit_shared_device_rate` | 0.12 | honest events on a household, family or kiosk device (Zipf-popular pool) |
| `legit_nat_ip_rate` | 0.20 | honest events behind carrier NAT or public wifi (Zipf-popular pool) |
| `fraud_skilled_rate` | 0.40 | share of fraud operators (cases) that blend in on purpose |
| `fraud_blend_skilled` / `fraud_blend_sloppy` | 0.80 / 0.10 | per signal, chance a fraud event looks honest: `geo_km`, `session_sec`, device plus IP (anti-detect browser on a residential proxy), amount |

Skill belongs to the operator (the case), so a careful operator blends every signal at once. Card-test
amounts and fixed promo bonuses are kept as designed. `promo_abuse` also has honest cash-outs (35% of
honest redeemers withdraw their bonus), and APP mules hold funds for hours (median 4 h) rather than minutes.

Guard: `tests/test_sim.py::test_no_single_raw_signal_separates_fraud` requires, at seed 0 and 100,000
events, a single-column ROC AUC below 0.95 for `geo_km`, `session_sec`, `amount` and `category`, and no
event type that is 100% fraud. 

An earlier `app_scam_mules` build was perfectly separable (honest AUC 1.000, recall@1% 1.000): mules were
reused across cases for the whole horizon, so once one label arrived the point-in-time `known_fraud`
entity features flagged the rest of the ring, and honest traffic never paid a first-time beneficiary.
Now (illustrative, `SimConfig`): `mule_pool_factor` 8 mule accounts per case, each recruited at a random
time and usable for `mule_life_days` 10; operators' devices are shared across random mules;
`legit_new_payee_rate` 0.25 (honest one-off or long-tail payees, some of them later-recruited mules),
`legit_external_rate` 0.04 (exchanges, cards), `legit_new_device_rate` 0.05 (new phone, first login).
Guard: `test_app_scam_mules_not_near_perfectly_separable` requires honest AUC below 0.99 at seed 0
(an illustrative ceiling).

**Disclosure.** That ceiling was set after the re-parameterisation, not before: the scenario was first perfectly separable, its mule and payee parameters were changed, and the guard was written to keep it from regressing. It is a regression fence, not a pre-registered claim of realism, so no number that sits on it is a headline here. A second, multivariate guard (`test_shallow_model_on_raw_columns_stays_below_ceiling`) fits a depth-3 tree on the raw observable columns only and requires its AUC to stay below a per-scenario ceiling equal to the value measured at seed 0 plus 0.03 (`GUARD_MEASURED` in `tests/test_wave2_round1.py`; measured: `cnp_card_testing` 0.818, `app_scam_mules` 0.757, `ato_payout_change` 0.835, `promo_abuse` 0.905, `credit_bust_out` 0.895, `refund_abuse` 0.932); the single-column guards cannot see combinations.

### 3.6b Entity ids carry no label (realism fix, wave 2)

The scenario builders allocated ids in blocks (legit accounts first, then attacker accounts; attacker devices from a low dense range), so the raw `account_id` alone had AUC 1.000 in two scenarios. After generation every entity id (`account_id`, `device_id`, `ip_id`, `counterparty_id`, `referrer_id`) now goes through one seeded random bijection that preserves equality across columns (a mule hop that pays an account still points at that account) and drops order. `tests` assert that no id range separates fraud from legit. This changed every world, so every number in the README, docs and notebooks was regenerated; it is a bug fix, not tuning for a headline.

### 3.6c The label feature is a trailing window (run 4)

`E_known_fraud` (per entity, fraud labels that have arrived) first counted every arrived label since world start. A test
window sits later in time than the train window, so the count had a different distribution there: on `cnp_card_testing`
seed 3 the mean of `device_id_known_fraud` was 0.063 in train and 0.186 in test, and an external review found that dropping the
feature lifted recall at 1% from 0.36 to 0.80. It is now the count of fraud labels whose arrival time fell in the trailing
30 days (`KNOWN_FRAUD_WINDOW`, `[t - 30 d, t)`), which is stationary once the first window has filled. The upper bound is
still strict: a label that arrives at or after the event time is never read (`tests/ml/test_features_leakage.py` rewrites the
future and checks nothing moves). `tests/test_round4.py::test_known_fraud_is_stationary_between_train_and_test` compares the
test mean with the train mean after the warm-up on a simulated world and also checks that the old cumulative count fails the
same comparison. The window is a modelling choice made for stationarity, not tuned on any result.

### 3.6d The count and fan-out features are trailing windows too (wave 3)

The same review that found the `known_fraud` drift found it again in two sibling families. `E_n_prior` (the entity's events) and
`E_distinct_<O>` (distinct partners of `O` seen with `E`) counted everything since the world started. Every simulated entity is
live from the first day, so both grow roughly in step with world time: on `cnp_card_testing` seed 3 the test-row means of
`account_id_n_prior` and `device_id_distinct_account_id` were about 2.6 times their train means, and a classifier that tried to
tell train rows from test rows on the point-in-time columns reached AUC 0.988 (`scripts/adversarial_validation.py`). Both
families are now trailing 30-day counts, `TRAILING_WINDOW` in `features/pit.py`, with the same pattern as `known_fraud`:

- `E_n_prior` is the number of the entity's events with time in `[t - 30 d, t)`. It is the same quantity as `E_cnt_30d` would be;
  the column keeps its name so saved models keep working. Rows in the first 30 days of
  the world see a shorter history, so these columns have a warm-up like every windowed count (`docs/bench.md` lists it).
- `E_distinct_<O>` is the number of distinct partners `O` among the entity's events with time in `[t - 30 d, t)`. A partner seen
  at day 0 and again at day 25 is still counted at day 40 (its last sighting is inside the window); a partner last seen 31 days ago
  is not. The count is exact and vectorised: each event is the first of its entity-partner pair inside the window of every query
  time in `(max(t_x, p_x + 30 d), t_x + 30 d]` (`p_x` is the previous event of the same pair), so the distinct count at `t` is the
  number of such intervals of the entity that contain `t`, two `searchsorted` calls over sorted interval ends and starts.
- Both bounds follow the leakage rule: events at or after `t` are never read, and an event exactly 30 days earlier still counts.
  `tests/ml/test_features_leakage.py` checks both families against a row-by-row reference and at the window edges.
- `E_amt_ratio` (amount over the entity's prior mean) and `E_secs_since_prev` still look at the full history; they are ratios and
  gaps, not growing counts, and the drift guard in `tests/test_round4.py` covers every column.

The window is a modelling choice made for stationarity, not tuned on any result. Reference scores in `results/bench_v1.md` and
the README numbers were regenerated with the trailing-window columns at full size (2,000,000 events, 10 seeds).

What the ablation says (`ablation_no_known_fraud` in `results/results.json`, same seeds and test rows, only the `*_known_fraud`
columns differ). Taking the label-count columns out makes the honest point-in-time model score higher, not lower, in the two
worlds where the headline gap is largest: `ato_payout_change` honest recall 0.706 ± 0.110 with the columns and 0.782 ± 0.086
without, a seed-paired difference of +0.077 [+0.033, +0.120], better without in 9 of 10 seeds; `cnp_card_testing` 0.831 ± 0.084
with and 0.861 ± 0.026 without, +0.030 [-0.031, +0.091], interval includes 0, but the spread across seeds falls by two thirds.
`app_scam_mules` is slightly worse without them (-0.011 [-0.018, -0.004]) and `promo_abuse` is unchanged. The naive-minus-honest
gap moves with it, mostly because the honest number rises. We have not isolated why. One candidate: at training time the counts
near the cutoff miss labels that arrive later, so the feature is itself a label-delay channel, trained on immature negatives.

The headline keeps the full point-in-time model (with the label-count columns) as its primary anchor, as a deliberate
demonstration and not because it is the best model: a label-count feature makes the random-split gap larger, because under late
labels it is trained on immature negatives. The ablated model is shown beside it in the README, with the paired difference and both
gaps with their intervals, so a reader can take either as the baseline. We changed no data or parameter to get this reading.

### 3.6e A regularised arm next to the untuned gradient boosting (wave 3)

`GradientBoosting` is the untuned reference: LightGBM's default 20-row leaves, 200 trees. In `ato_payout_change` the training
labels cover under half of the true fraud rows, and a 20-row leaf can memorise those label holes, so a protocol gap measured
with it may partly be a regularisation gap (an external review of round 5 made this point with a spot check). `GradientBoostingTuned`
(`baselines/models.py`) is the regularised arm: `min_child_samples=200` (a leaf needs 200 training rows, so a hole of a few labelled
rows cannot form its own leaf), `subsample=0.8` redrawn every tree, `colsample_bytree=0.8`, `learning_rate=0.05`, `num_leaves=31`,
and a fixed 400 trees. The values were set once, for that reason, before any run of the arm, and are never tuned per seed,
per scenario or on test rows. The tree count is fixed because early stopping needs a hold-out ordered by time, and the model is
handed an unordered matrix. `results.json` carries it as `headline_tuned` (honest, matured, oracle and naive protocols on the same
shared test rows and the same point-in-time plus raw features, four scenarios, same seeds) and `results/bench_v1.md` as the
`gb_pit_tuned` row. The text follows whatever those numbers say: if the label-noise gap shrinks with a regularised model, the
README says so, and if it does not, it says that.

### 3.7 `credit_bust_out` and `refund_abuse`

Both were added in v0.2. Every value below is **illustrative**, set for plausibility and fixed before any notebook that uses
the scenario was run; none is measured on an issuer, retailer or platform. They live in `SimConfig`, the scenario module
constants, or `DEFAULT_LABEL_SPECS`.

`credit_bust_out` (`sim/scenarios/bust_out.py`). Each fraud identity (one `case_id`) has three stages, recorded in `hop`:
build-up (small purchases paid in full), pump (one large credit-limit increase) and run-up (large charges, mostly at the
ring's sham merchants, adding up to about the new limit, no payment follows). Rings share a few devices, proxy IPs and sham
merchants.

| default | value | what it models |
|---|---|---|
| fraud rate | 0.02 of events | share of events that belong to bust-out identities |
| identities per ring | lognormal, median 12 | ring size |
| run-up charges at sham merchants | 0.7 | the rest are at ordinary merchants |
| honest users with a one-week spending burst | 0.04 | a wedding, a move, a trip |
| honest users who get a limit increase | 0.12 | good customers are raised too |
| honest users who pay the statement in full | 0.55 | the rest carry a balance or pay in part |

Labels: the identity is labelled only at charge-off, months after the last run-up charge (`LabelSpec.anchor_end`), so no
report-sourced label exists for any event of an identity until the loss is done. The Federal Reserve describes busting out as
"maxing out a line of credit with no intention to repay"; stage lengths, amounts and shares are not taken from it.

`refund_abuse` (`sim/scenarios/refund.py`). A delivery marketplace where customers buy, drivers deliver and are paid per order,
and retailers refund. Typologies: `refund_service` (a real customer pays a service a cut to get "item not received"
refunds; single events look honest, the tell is refund history) and `order_reset` (an order is paid, reset to "in process" and
reassigned to a controlled driver, many times).

| default | value | what it models |
|---|---|---|
| fraud rate | 0.025 of events | share of events inside fraud cases |
| refund-service share of fraud events | 0.6 | the rest are order resets |
| purchases delivered by a driver | 0.40 | |
| honest re-dispatches paid to a second driver | 0.05 | looks like an order reset on a single event |
| honest refunds per purchase | 0.09 | returns |
| serial returners | 0.03 of users, 12 times the return rate | honest accounts with heavy refund history |
| honest refunds for the full price | 0.85 | |
| honest refunds issued at an in-store terminal | 0.10 | |
| refund-service refunds at one of 3 insider terminals | 0.30 | recruited insiders |

Labels: found by a retailer review or an undercover test buy, weeks after the refund.

Both scenarios go through the same legit/fraud overlap blend as the others (section 3.6).

### 3.8 `wire_bursts`

Added for case notebooks 005 and 006 and registered in `EPISODE_SCENARIOS`, not in the six-scenario benchmark set. Every value
is **illustrative**, set for plausibility and fixed before the notebooks were run; none is measured on a bank, and the public
facts about the two real incidents are context for the shape only. The constants sit at the top of
`sim/scenarios/wire_bursts.py`; both typologies pay out as `transfer` events on the wire rail.

| default | value | what it models |
|---|---|---|
| fraud rate | 0.004 of events | share of events inside fraud cases |
| share of fraud events that are `impersonated_transfer` | 0.45 | the rest are `wire_order_burst` |
| payments per `impersonated_transfer` case | 10 to 20 | a run of large wires after a fake instruction |
| beneficiaries per case | 3 to 6 | the payees are new to the sender (an assumption) |
| span of the series | 7 days | |
| median payment in the series | 12,000 | |
| orders per `wire_order_burst` | 30 to 40 | one compromised terminal |
| burst length | 4 hours, on a Thursday afternoon | |
| median burst order | 60,000 | about three times a hub's usual order |
| honest events that are hub orders | 0.08 | accounts with steady order flow |
| a hub's usual flow | 1.5 orders per working day | |
| honest events from business batch-payment accounts | 0.06 | a monthly batch day of 6 to 12 payments to repeat payees |
| honest wires that are large and go to a first-time payee | 0.04 | a new supplier |

Labels: found by the payer or the bank within days, one report per case (`LabelSpec` entries `impersonated_transfer` and
`wire_order_burst`). Both typologies go through the same legit/fraud overlap blend as the others (section 3.6), so a bare
amount does not give a series away. The reject-and-resend step of the real order burst is not modelled: each order appears once.

### 3.9 `funnel_accounts`

Two typologies in one episode replay, both labelled "illustrative" throughout. `fake_id_account`: operator batches of
12 accounts (median, range 3 to 60) open over about three days from a device pool of one sixth the batch size behind
proxy IPs; each account takes one to three outside ACH credits (median 900 dollars per operator) and moves 90 to 99
percent out within hours to three destinations the operator shares. `ghost_refund`: rings of 6 mule accounts (median,
range 2 to 40) open over about two weeks from shared devices and proxy IPs; each receives 1 plus Poisson(3)
school-labelled ACH credits (category 8) from Zipf-popular schools, 0.5 to 60 days after opening, median 1,800 dollars,
and forwards 70 percent about 30 hours later to ring-shared destinations. The 70 percent is a parameter chosen to match
the public outline of one case where the mule kept 30 percent, not a measurement. Honest look-alikes: 15 percent of
accounts are students who get the same school-labelled credit (30 percent of them within 20 days of opening, half on
campus NAT IPs, 40 percent with a second credit 100 to 130 days later) and spend it in 1 plus Poisson(1.5) pieces to
varied payees. Label processes: 60 percent of fake-ID cases reported (median 30 days after the last event) and 50
percent of refund-mule cases (median 60 days). Loss counts the outflow `transfer`, not the credit.

## 4. Label process

The simulator knows the truth. A team observes something else, in this order:

1. **Fraud is reported late, or never.** Each fraud typology has a probability of ever being
   reported and a lognormal delay (median, shape, min, max). Card chargebacks arrive weeks after
   the event; APP victims report in days; promo abuse is found by batch audits. When one victim
   or one audit finds a whole case (`by_case`), all events of the case get a label at about the same
   time, and mule hops get an extra tracing lag per hop.
2. **Friendly fraud.** A share of eligible legitimate events is disputed anyway and shows up as a
   fraud label (`observed_label = 1`, `is_fraud = 0`). The delay has the chargeback shape.
3. **Alert-only labels.** A legacy alert queue reviews the events with the highest `legacy_score`
   (top 1% of events) plus a random 0.25% audit sample. A review reveals the truth after a median
   of 6 hours. Everything else carries no label until, if ever, a report arrives.
4. **First evidence wins.** The label is the review if it comes first, else the report, else
   missing.

Consequences, all tested: labels never arrive before the event; unreviewed events are unlabelled
unless a report arrives; every legitimate (0) label sits on a reviewed event; some fraud is never
labelled.

`labels_as_of(df, t, maturity_days=90)` returns the training labels a team could build on day `t`:
a label that already arrived is used; an event older than the maturity window with no label yet is
treated as legitimate (the way teams label in practice, which turns late fraud into negatives);
a younger event with no label is unknown. It is the per-day label view, and its 90-day default
applies only to `labels_as_of`. It is not the headline protocol: `honest_time` treats every label that has not arrived by the
cutoff as legitimate, with no maturity window and no unknown class (see docs/evaluation.md, "Same test rows, five training
protocols").

Illustrative label parameters (median delay in days / probability fraud is ever reported):

| typology | median delay | reported |
|---|---|---|
| card_testing | 25 | 0.30 |
| card_cashout, stolen_card | 25 | 0.85 |
| app_scam_payment, mule_hop | 2 | 0.90 |
| credential_stuffing | 5 | 0.03 |
| ato_takeover | 3 | 0.90 |
| promo_farm | 14 | 0.60 |
| referral_ring | 21 | 0.50 |
| friendly fraud | 30 | 1.00 |

Source for the shape: card networks give cardholders a dispute window measured in months, so card
delays are weeks and capped at 120 days. The cap is checked against a primary source: Visa Core Rules and Visa Product and Service Rules
(public edition, fetched from usa.visa.com/dam/VCOM/download/about-visa/visa-rules-public.pdf), Table 11-30, Dispute Condition 10.4 Other Fraud,
Card-Absent Environment, Dispute Time Limit: "120 calendar days from the Transaction Processing Date" (ID# 0030255). Other conditions have
shorter or longer limits; the simulator uses one cap. The delay distribution itself is illustrative and was not compared with a published
industry distribution (none was found in a primary source); read the numbers as a plausible setting, not a benchmark of any institution.

### Test windows and sample size (set before the round-3 run, not tuned)

The shared test set is sampled by whole fraud case (`case_id`); a case that began before the cutoff is never tested. The headline worlds and
`fk-bench-v1` use 2,000,000 events because a probe of 10 seeds showed that 1,000,000 gives about 25 tested `cnp_card_testing` cases on average, while
2,000,000 gave a minimum of 38 (mean 44.5) and at least 348 for `app_scam_mules`. Fraud-rate and other realism parameters were not touched.


### Time to first alert under the oracle protocol (`promo_abuse`)

In `results/results.json` the oracle protocol alerts promo cases much later than the honest one: `case_within_1h` is 0.027 [0.011, 0.044]
against 0.240 [0.185, 0.294] for honest, and the mean time to the first alert is 4.4 h against 2.9 h. The oracle's value is below the
honest one in every one of the 10 seeds (oracle 0.000 to 0.077, honest 0.162 to 0.372), so this is systematic, not one bad draw. Case recall is not
the difference: the oracle alerts 0.999 of cases and 0.996 within 24 h.

It is not a bug in the protocol. All protocols are scored on the same test rows (`same_test_splits`), and only the training labels differ.
`scripts/promo_oracle_timing.py` (one seed, 79,172-row test window, 15 test cases; output
`docs/assets/promo_oracle_timing.json`) shows the mechanism. The 1% queue holds 792 alerts against 1,566 fraud events in the
window, so it can cover only about half of them. The oracle is certain about later events of a case, where entity counts have built up (mean score
0.91 for later events against 0.29 for the first event of a case), and every one of its alerts lands on a fraud event
(792 of 792), so the queue fills from the late events and leaves the first ones. The honest and matured models, trained on labels that miss some fraud, are probably less sure
about late events, which would explain why more of their alerts land early (20% and 33% of cases within an hour here, 0% for the oracle),
at the price of 19 alerts on legitimate rows for the honest model. In this check every protocol alerts every case within 24 h.
Read it as: with a queue smaller than a case's fraud events, a more accurate model spends its alerts on its most certain events, not on the earliest ones. Time to
first alert is therefore a column about queue use, not about label quality; do not read the oracle's low `case_within_1h` as a worse model. This is a one-seed check of the mechanism with a 15-case window; the 10-seed numbers above are the evidence for the size of the effect.

### Stylized facts: simulator against public sources

Generated by `scripts/stylized_facts.py` (1,000,000 events per scenario, seed 0) into `results/stylized_facts.md`; the public columns are
computed at run time from the open datasets (ULB creditcard via OpenML id 1597, Sparkov `fraudTest.csv`), never stored here. Sources fetched
for this table: Visa Core Rules (Table 11-30, ID# 0030255, 120 calendar days to dispute) at
<https://usa.visa.com/dam/VCOM/download/about-visa/visa-rules-public.pdf>; Regulation E, 12 CFR 1005.11(c) at
<https://www.law.cornell.edu/cfr/text/12/1005.11>; ULB dataset description at <https://www.openml.org/search?type=data&id=1597>; a vendor guide
(secondary) at <https://chargebacks911.com/chargeback-processing/>. Where the simulator and a source disagree the row says so; nothing was
retuned to close a gap.

| fact | simulator (per scenario) | public source | agreement |
|---|---|---|---|
| event-level fraud rate | `app_scam_mules` 0.51%; `ato_payout_change` 0.55%; `cnp_card_testing` 1.00%; `promo_abuse` 2.98% | ULB 0.17%; Sparkov 0.39% | simulator rates sit above ULB's 0.17% in every scenario and within a few multiples of Sparkov's; rates are per scenario by design, not a claim about any portfolio |
| legitimate amount median / p90 / p99 (USD) | `app_scam_mules` 76 / 475 / 2818; `ato_payout_change` 0 / 106 / 401; `cnp_card_testing` 50 / 499 / 1913; `promo_abuse` 19 / 63 / 190 | ULB (EUR) 22 / 203 / 1017; Sparkov 47 / 134 / 482 | compare the shape (heavy right tail), not the level; the simulator's amounts are illustrative |
| fraud amount median / p90 / p99 (USD) | `app_scam_mules` 1489 / 6890 / 13644; `ato_payout_change` 0 / 419 / 1668; `cnp_card_testing` 5 / 392 / 1209; `promo_abuse` 15 / 30 / 35 | ULB (EUR) 9 / 347 / 1357; Sparkov 372 / 1025 / 1160 | published sets show fraud amounts that differ from legitimate ones; the simulator does too, scenario by scenario |
| fraud label delay median / p90 / max (days) | `app_scam_mules` 2 / 6 / 45; `ato_payout_change` 2 / 9 / 46; `cnp_card_testing` 23 / 60 / 120; `promo_abuse` 17 / 45 / 90 | Visa dispute window 120 calendar days (Table 11-30, ID# 0030255); Regulation E investigation 10 business days, up to 45 days with provisional credit (12 CFR 1005.11(c)); a vendor guide puts a whole chargeback at 30 to 90 days | the simulator's maximum should not exceed the 120-day cap; the medians are illustrative and no published delay distribution was found, so none is claimed |

**Amounts over monetary events only.** In `ato_payout_change` most events are logins and profile or payout-destination changes with no
amount, so the all-events medians in the table above are 0 for both legitimate and fraud rows. Over the events that move money
(amount above 0) the medians are 42.86 USD for legitimate (46.1% of legitimate events) and
365.44 USD for fraud (23.4% of fraud events). These come from
`scripts/ato_monetary_medians.py` (same `fraudkernel.make` call and seed 0, but 500,000 events, not the 1,000,000 of the table, so that it runs
in seconds), output `docs/assets/ato_monetary_medians.json`, checked by `tests/test_wave3c_docs.py`. The table itself is not regenerated.

## 5. Cost model

`CostModel` has four knobs, all illustrative:

- `loss_usd` per fraud event is the amount times a loss-given-fraud factor per rail
  (card 0.9, instant 0.95, ACH 0.6, wire 0.98, wallet 0.8). Push payments are modelled as nearly
  irrevocable; card and ACH recover more. Mule hops and promo cash-outs move money already counted,
  so they carry no extra loss.
- `review_cost_usd = 5` per alert reviewed.
- `friction_cost_usd = 3` per legitimate event wrongly alerted.
- `queue_capacity = 0.01`: the alert budget is 1% of events.

`CostModel.evaluate(df, alerts)` returns loss prevented and missed, review and friction costs,
false positives and net benefit for a boolean alert mask.

## 6. Time, volume and speed

- Horizon 180 days from `2025-01-01`, with weekly and diurnal seasonality (illustrative shape).
  Fraud cases start inside the horizon; their labels may arrive after it ends. That is the point:
  the data is right-censored the way real data is.
- Seeded `numpy.random.Generator`; everything is vectorized. `scripts/bench_sim.py --n 1000000`
  times a million events; the result is recorded in the README after the run, not promised here.

## 7. What this is not

- Not calibrated to any institution. Rates, amounts and delays are illustrative.
- Not a how-to: adversarial behaviour is framed as evading a detector on synthetic data.
- Not a claim that a score on this data transfers to production. It makes the traps visible.

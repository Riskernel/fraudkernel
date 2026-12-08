# Case library

Each case takes a publicly reported fraud pattern, rebuilds it as a runnable world with `fraudkernel`, and shows what an
honest backtest says about it. Facts come only from the sources listed inside each notebook; amounts and rates in the
simulated worlds are illustrative and labelled as such. Every notebook runs with no API key, and the notebooks are rendered
in this site with their stored output.

Cases are numbered after the episodes of Missed Signals, the companion video series on fraud case studies.

| notebook | pattern | scenario it uses |
|---|---|---|
| [What the model saw in training: protocols and the alert queue](notebooks/01_the_creditcard_csv_trap.ipynb) | the random split versus the time split | all of them |
| [001 The infinite money glitch](notebooks/02_the_infinite_money_glitch.ipynb) | withdrawing against a deposit that has not cleared | `ato_payout_change` |
| [010 New payout method added](notebooks/03_new_payout_method_added.ipynb) | account takeover with a payout-method change | `ato_payout_change` |
| [015 Card testing on donation forms](notebooks/04_card_testing_on_donation_forms.ipynb) | bursts of tiny payments to find live cards | `cnp_card_testing` |
| [002 The refund that was Revolut's own money](notebooks/cases/002_revolut_refund_flaw.ipynb) | declined payments refunded as cash credits, then cashed out | `declined_refund_cashout` |
| [003 The padded customer list](notebooks/cases/003_customer_list_padding.ipynb) | a registry whose rows were written by a script | `customer_list_padding` |
| [004 The ledger gap](notebooks/cases/004_the_ledger_gap.ipynb) | two ledgers nobody reconciled | `app_scam_mules` |
| [005 The deepfake video call](notebooks/cases/005_arup_deepfake_cfo.ipynb) | a series of large wires on impersonated instructions | `wire_bursts` (`impersonated_transfer`) |
| [006 The order burst on a compromised terminal](notebooks/cases/006_bangladesh_bank_swift.ipynb) | dozens of wire orders in hours from a hub account | `wire_bursts` (`wire_order_burst`) |
| [007 Phantom partner settlement](notebooks/cases/007_partner_settlement_gap.ipynb) | partner volume booked but never settled; reconciliation catches 0.96 of phantom partner bookings at a 1% budget (budget-capped on seed 0; amount rule 0.02) | `partner_settlement_gap` |
| [008 and 009 Refunds and resets](notebooks/cases/008_009_refunds_and_resets.ipynb) | refunds as a service, order-status reset loops | `refund_abuse` |
| [014 Contact your bank](notebooks/cases/014_contact_your_bank.ipynb) | unauthorized transfers disputed, every claim handled alike | `unauthorized_claims` |
| [016 Good customer, then gone](notebooks/cases/016_good_customer_then_gone.ipynb) | credit card bust-out | `credit_bust_out` |
| [018 The welcome-bonus farm](notebooks/cases/018_welcome_bonus_farm.ipynb) | sign-up and promo abuse at scale | `promo_abuse` |
| [019 Loan applications that share a bank account](notebooks/cases/019_ppp_fintech_lenders.ipynb) | PPP fintech lenders: operator batches paying out to shared bank accounts; the bank-account fan-in feature catches about one in five at a 1% budget (0.21 mean recall over three seeds), a weak catch | `ppp_fintech_lenders` |
| [020 Mules for hire](notebooks/cases/020_mules_for_hire.ipynb) | recruited money mules | `app_scam_mules` |
| [011 Pig butchering and the on-ramp](notebooks/cases/011_pig_butchering_ramps.ipynb) | scam victims paying a crypto exchange from a bank account, and a bank-insider bulk wire run | `ramp_scam_wires` |
| [012 A cold-wallet theft and the layering after it](notebooks/cases/012_bybit_laundering.ipynb) | a large theft split into tranches and forwarded through fresh wallets | `wallet_layering` |
| [013 A $15 fake-ID site](notebooks/cases/013_onlyfake_fake_ids.ipynb) | fake-ID account batches used as funnel accounts | `fake_id_account` (scenario `funnel_accounts`) |
| [017 Ghost students](notebooks/cases/017_ghost_students.ipynb) | student-aid refunds paid into mule accounts | `ghost_refund` (scenario `funnel_accounts`) |

!!! limit "What a case notebook does not prove"
    A case notebook shows that a pattern is detectable or hidden under stated assumptions in a simulated world. It does not
    say how often the pattern occurs, what a real institution lost, or how a real model would have performed.

## What the replays do not analyse

Each replay uses only the data fraudkernel reads. Where the deciding evidence of the real incident sits elsewhere, this is what the replay leaves out.

- `002` Revolut refund flaw. Not analysed: how a decline became a credit inside the real payment system, and the partner bank's cash position.
- `003` Frank, four million customers. Not analysed: diligence documents, email deliverability and the one-time-code log.
- `005` Arup deepfake CFO. Not analysed: the deepfake video call itself, and whether the real payees were new.
- `006` Bangladesh Bank SWIFT. Not analysed: SWIFT message authentication and tampering, balance-report alteration, sanctions matching and the reject-and-resend step.
- `007` Wirecard missing billions. Not analysed: bank-originated balance confirmations and audit evidence, or whether a statement is genuine.
- `011` Pig butchering ramps. Not analysed: the exchange side, the scammer-victim messages, and the bank's approval and override logs.
- `012` Bybit laundering. Not analysed: how the signing process was compromised, and real chain data.
- `013` OnlyFake AI IDs. Not analysed: the ID image itself, the vendor's check and any template forensics.
- `014` Cash App, contact your bank. Not analysed: the legal clock, call-centre gaps and real claim data.
- `017` Ghost students. Not analysed: enrolment records, school-side verification and the real aid-disbursement process.
- `019` PPP fintech lenders. Not analysed: tax or payroll documents and inspector general records.

## Add a case

A case notebook has a fixed shape: the pattern in words with sources, a scenario, an honest-split backtest and a "what
this does not prove" box, all in the shared chart style (`fraudkernel.viz`). The case request issue form lists what to
include; see [Contributing](contributing.md).

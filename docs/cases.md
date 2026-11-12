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
| [004 The ledger gap](notebooks/cases/004_the_ledger_gap.ipynb) | two ledgers nobody reconciled | `app_scam_mules` |
| [008 and 009 Refunds and resets](notebooks/cases/008_009_refunds_and_resets.ipynb) | refunds as a service, order-status reset loops | `refund_abuse` |
| [016 Good customer, then gone](notebooks/cases/016_good_customer_then_gone.ipynb) | credit card bust-out | `credit_bust_out` |
| [018 The welcome-bonus farm](notebooks/cases/018_welcome_bonus_farm.ipynb) | sign-up and promo abuse at scale | `promo_abuse` |
| [020 Mules for hire](notebooks/cases/020_mules_for_hire.ipynb) | recruited money mules | `app_scam_mules` |

!!! limit "What a case notebook does not prove"
    A case notebook shows that a pattern is detectable or hidden under stated assumptions in a simulated world. It does not
    say how often the pattern occurs, what a real institution lost, or how a real model would have performed.

## Add a case

A case notebook has a fixed shape: the pattern in words with sources, a scenario, an honest-split backtest and a "what
this does not prove" box, all in the shared chart style (`fraudkernel.viz`). The case request issue form lists what to
include; see [Contributing](contributing.md). The recipe [R3](algogen.md#r3-news-case-to-simulator-scenario) can draft the
scenario config from a write-up, and a person checks it.

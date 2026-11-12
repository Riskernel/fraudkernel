# Glossary

Terms as fraudkernel uses them.

Alert budget
:   The number of alerts a team can review in a period, usually a share of events or a daily count. Recall at a budget asks
    how much fraud falls inside the top-ranked alerts that fit it.

Algogen recipe
:   A fraudkernel recipe that follows the Algogen pattern: a proposer suggests, deterministic code decides. Algogen is a
    method or category term, so "an Algogen" and "Algogens" are fine; it is never a product or company name, it
    takes no ™ or ® sign, and it appears only inside explanatory sentences, never as a badge, tagline, logo line or
    "Powered by" style label. See [Algogen recipes](algogen.md).

APP scam
:   Authorised push payment scam. The victim sends the payment themselves, so it looks normal on the account side.

Bust-out
:   A credit card identity that behaves like a good customer, has its limit raised, spends the whole line and never repays.
    The Federal Reserve describes it as "maxing out a line of credit with no intention to repay".

Cassette
:   A recorded model response replayed in place of a live call, so a notebook runs with no API key and gives the same output
    every time.

Chargeback
:   A reversal of a card payment started by the cardholder through their bank. It often arrives weeks after the event, and
    is a common source of fraud labels.

Dollar recall
:   Share of fraud dollars caught inside the alert budget, instead of share of fraud events.

Friendly fraud
:   A customer disputes a purchase they made. It puts a fraud label on a legitimate event.

Honest split
:   A split by time, with only the labels that had arrived by the cutoff used for training.

Label maturity
:   How much of the eventual label set has arrived at a given age. Recent events are immature: fraud among them is mostly not
    yet labelled.

Label time
:   When a label became known to the team, as opposed to when the event happened.

Leakage
:   Information in a training row or feature that the live system would not have had at scoring time, such as a future
    event or a late label.

Mule
:   An account used to receive and pass on stolen money, knowingly or not.

Point-in-time feature
:   A feature computed from events and labels strictly before the event it describes.

Precision floor
:   A minimum precision a proposed rule must clear. In recipe R1 you choose it once, before looking at results.

Random split
:   Shuffle all events, then split. Training rows come from the same weeks as the test rows.

Rail
:   The payment method and its rules: card not present, instant payment, ACH, wire, wallet. Rails differ in how reversible a
    payment is.

Typology
:   A fraud type inside a scenario, such as `card_testing` or `mule_hop`.

Wilson interval
:   A confidence interval for a proportion that behaves well for small counts and rates near zero.

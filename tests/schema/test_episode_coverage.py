"""The schema carries the 20 episode patterns: one hand-written, synthetic example per pattern, ids "001" to "020".

Each case is a short list of typed records. It must validate, survive a JSON round trip, and show the field that carries
the pattern (a link to an earlier payment, a hold that ends later, a shared attribute hash, a reconciliation gap, ...).
Nothing here is a detector: it shows the data model can hold the pattern, not that a model catches it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from fraudkernel import make
from fraudkernel.schema import (
    COUNTERPARTY_TYPES,
    EVENT_TYPES,
    AccountOpening,
    CreditLine,
    EntityAttribute,
    Event,
    LedgerEntry,
    hash_attribute,
    json_schemas,
    shared_attribute_groups,
    validate_frame,
)
from fraudkernel.sim import list_scenarios
from fraudkernel.sim.common import CP_TYPES
from fraudkernel.sim.common import EVENT_TYPES as SIM_EVENT_TYPES

T0 = datetime(2024, 3, 4, 9, 0, 0)
Record = Event | AccountOpening | LedgerEntry | CreditLine | EntityAttribute


def at(**kw: float) -> datetime:
    return T0 + timedelta(**kw)


def ev(
    event_id: int, event_type: str, when: datetime, account_id: int = 1, rail: str = "ach", amount: float = 100.0, **kw
) -> Event:
    return Event(event_id=event_id, event_time=when, account_id=account_id, event_type=event_type, rail=rail, amount=amount, **kw)  # type: ignore[arg-type]


def attr(name: str, raw: str, entity_id: int, when: datetime, entity_type: str = "account") -> EntityAttribute:
    return EntityAttribute(
        entity_type=entity_type, entity_id=entity_id, name=name, value_hash=hash_attribute(name, raw), first_seen=when
    )


def opening(account_id: int, when: datetime, product: str, **raw: str) -> AccountOpening:
    return AccountOpening(
        account_id=account_id, event_time=when, product=product, attributes=[attr(n, v, account_id, when) for n, v in raw.items()]
    )


def events(rs: list[Record]) -> list[Event]:
    return [r for r in rs if isinstance(r, Event)]


# ---- one builder per episode; each returns (plain description, records) -------------------------------------------------


def c001():
    dep = ev(1, "deposit", at(), amount=9000, status="approved", available_time=at(days=1), related_event_id=None)
    out = ev(2, "withdrawal", at(hours=3), amount=8500, status="approved")
    back = ev(3, "deposit_return", at(days=5), amount=9000, status="returned", related_event_id=1)
    return (
        "A deposit is approved with a hold that ends a day later, money leaves early, and the deposit is returned days later.",
        [dep, out, back],
    )


def c002():
    bad = ev(10, "purchase", at(), rail="card_cnp", amount=80, status="declined", currency="USD")
    ref = ev(11, "refund", at(minutes=20), rail="card_cnp", amount=80, status="approved", related_event_id=10, currency="USD")
    books = LedgerEntry(entry_id=1, event_time=at(minutes=20), account_id=1, amount=-80.0, side="ledger", reference="pay-10")
    bank = LedgerEntry(entry_id=2, event_time=at(minutes=20), account_id=1, amount=0.0, side="bank", reference="pay-10")
    return "A refund is issued against a payment that was declined, so the books move and the bank does not.", [
        bad,
        ref,
        books,
        bank,
    ]


def c003():
    t = at()
    opened = [ev(1 + i, "account_open", t + timedelta(minutes=3 * i), account_id=i + 1, amount=0) for i in range(3)]
    checks = [
        ev(
            10,
            "verification",
            t + timedelta(minutes=1),
            account_id=1,
            amount=0,
            status="approved",
            extra={"method": "document", "outcome": "pass"},
        ),
        ev(
            11,
            "verification",
            t + timedelta(minutes=4),
            account_id=2,
            amount=0,
            status="declined",
            extra={"method": "document", "outcome": "fail"},
        ),
    ]
    return "Three accounts are opened, but the verification log has a pass for only one of them.", [*opened, *checks]


def c004():
    return "Books and bank report different totals for the same reference, and the gap grows over three days.", [
        LedgerEntry(entry_id=i, event_time=at(days=d), account_id=1, amount=amt, side=side, reference=f"day{d}")
        for i, (d, side, amt) in enumerate(
            [
                (0, "ledger", 1000.0),
                (0, "bank", 1000.0),
                (1, "ledger", 2500.0),
                (1, "bank", 2100.0),
                (2, "ledger", 4000.0),
                (2, "bank", 2900.0),
            ]
        )
    ]


def c005():
    add = ev(
        20,
        "beneficiary_add",
        at(),
        rail="wire",
        amount=0,
        counterparty_id=900,
        counterparty_type="bank_account",
        status="approved",
    )
    pay = ev(
        21,
        "payment",
        at(minutes=12),
        rail="wire",
        amount=250000,
        counterparty_id=900,
        counterparty_type="bank_account",
        status="pending",
        currency="USD",
        channel="online_banking",
    )
    return "A payment instruction goes to a beneficiary added twelve minutes earlier.", [add, pay]


def c006():
    add = ev(30, "beneficiary_add", at(), rail="wire", amount=0, counterparty_id=901, counterparty_type="bank_account")
    pays = [
        ev(
            31 + i,
            "payment",
            at(hours=1 + i),
            rail="wire",
            amount=a,
            counterparty_id=901,
            counterparty_type="bank_account",
            status="pending",
            currency="USD",
            channel="interbank_message",
        )
        for i, a in enumerate([20_000_000.0, 20_000_000.0, 19_500_000.0])
    ]
    books = [
        LedgerEntry(
            entry_id=40 + i,
            event_time=at(hours=1 + i),
            account_id=1,
            amount=-p.amount,
            side="ledger",
            reference=f"instr-{p.event_id}",
        )
        for i, p in enumerate(pays)
    ]
    bank = [
        LedgerEntry(
            entry_id=50 + i,
            event_time=at(hours=1 + i),
            account_id=1,
            amount=-p.amount,
            side="bank",
            reference=f"instr-{p.event_id}",
        )
        for i, p in enumerate(pays[:2])
    ]
    return (
        "Three large interbank instructions go to one new beneficiary; the books record all three and the bank two.",
        [add, *pays, *books, *bank],
    )


def c007():
    recs: list[Record] = [
        LedgerEntry(entry_id=1, event_time=at(), account_id=5, amount=2_000_000.0, side="ledger", reference="trust-1"),
        LedgerEntry(entry_id=2, event_time=at(days=30), account_id=5, amount=0.0, side="bank", reference="trust-1"),
        ev(40, "bank_balance_snapshot", at(days=30), account_id=5, amount=0.0),
    ]
    return "The books show a balance that the bank never confirms.", recs


def c008():
    buy = ev(50, "purchase", at(), rail="card_cnp", amount=300, status="reversed")
    ref = ev(51, "refund", at(hours=2), rail="card_cnp", amount=300, status="approved", related_event_id=50)
    dsp = ev(52, "dispute", at(days=3), rail="card_cnp", amount=300, status="pending", related_event_id=50)
    return "A payment that was reversed is also refunded and then disputed.", [buy, ref, dsp]


def c009():
    order = ev(
        60,
        "purchase",
        at(),
        rail="card_cnp",
        amount=45,
        status="approved",
        channel="delivery_app",
        extra={"order_state": "in_progress"},
    )
    change = ev(
        61,
        "status_change",
        at(minutes=30),
        rail="card_cnp",
        amount=0,
        status="pending",
        related_event_id=60,
        channel="delivery_app",
        extra={"previous_status": "in_progress", "new_status": "reset"},
    )
    pay = ev(
        62,
        "payout",
        at(minutes=32),
        account_id=2,
        rail="instant",
        amount=30,
        status="approved",
        related_event_id=60,
        channel="delivery_app",
    )
    return "A payout is released on an order that was just reset to an earlier state.", [order, change, pay]


def c010():
    cred = ev(70, "credential_change", at(), account_id=7, rail="wallet", amount=0, device_id=555, status="approved")
    otp = ev(
        73,
        "verification",
        at(minutes=1),
        account_id=7,
        rail="wallet",
        amount=0,
        device_id=555,
        status="approved",
        extra={"method": "otp", "outcome": "pass"},
    )
    meth = ev(
        71,
        "payout_method_change",
        at(minutes=4),
        account_id=7,
        rail="wallet",
        amount=0,
        device_id=555,
        counterparty_id=800,
        counterparty_type="payout_method",
    )
    out = ev(
        72,
        "payout",
        at(minutes=9),
        account_id=7,
        rail="instant",
        amount=4800,
        device_id=555,
        counterparty_id=800,
        counterparty_type="payout_method",
        status="pending",
    )
    return (
        "A password change from a new device, a code check, a payout destination change, then a payout to it within ten minutes.",
        [cred, otp, meth, out],
    )


def c011():
    return "Bank money moves to an exchange, then through a wallet, and a larger amount leaves to a second wallet.", [
        ev(80, "onramp", at(), rail="instant", amount=15000, counterparty_id=300, counterparty_type="exchange", currency="USD"),
        ev(
            81,
            "wallet_transfer",
            at(hours=1),
            rail="wallet",
            amount=14900,
            counterparty_id=301,
            counterparty_type="wallet",
            currency="USDT",
        ),
        ev(
            82,
            "wallet_transfer",
            at(hours=2),
            rail="wallet",
            amount=14800,
            counterparty_id=302,
            counterparty_type="wallet",
            currency="USDT",
        ),
    ]


def c012():
    hops = [(400, 1_000_000.0), (401, 500_000.0), (402, 500_000.0), (403, 250_000.0), (404, 250_000.0)]
    return (
        "A large wallet balance is split and moved through several wallets, then to an exchange where a list screening matches.",
        [
            *(
                ev(
                    90 + i,
                    "wallet_transfer",
                    at(minutes=10 * i),
                    account_id=2,
                    rail="wallet",
                    amount=a,
                    counterparty_id=cp,
                    counterparty_type="wallet",
                    currency="ETH",
                    extra={"hop": i},
                )
                for i, (cp, a) in enumerate(hops)
            ),
            ev(
                95,
                "offramp",
                at(hours=2),
                account_id=2,
                rail="wallet",
                amount=250_000,
                counterparty_id=310,
                counterparty_type="exchange",
                currency="ETH",
            ),
            ev(
                96,
                "screening_hit",
                at(hours=2, minutes=1),
                account_id=2,
                rail="wallet",
                amount=0,
                counterparty_id=310,
                counterparty_type="exchange",
                extra={"list": "watchlist", "outcome": "match"},
            ),
        ],
    )


def c013():
    t = at()
    recs: list[Record] = [
        opening(1, t, "current_account", document_image="scan-A", document_number="D-1001", device="dev-x"),
        opening(
            2, t + timedelta(minutes=7), "current_account", document_image="scan-A", document_number="D-2002", device="dev-x"
        ),
        ev(
            70,
            "verification",
            t + timedelta(minutes=8),
            account_id=2,
            amount=0,
            status="approved",
            extra={"method": "document", "outcome": "pass"},
        ),
    ]
    return (
        "Two new accounts present the same document image hash with different document numbers, and both pass a document check.",
        recs,
    )


def c014():
    pay = ev(
        110,
        "transfer",
        at(),
        rail="instant",
        amount=1200,
        counterparty_id=600,
        counterparty_type="external",
        status="approved",
        channel="mobile",
    )
    dsp = ev(111, "dispute", at(days=2), rail="instant", amount=1200, status="pending", related_event_id=110, channel="mobile")
    return "A customer-authorised transfer is later disputed as not authorised.", [pay, dsp]


def c015():
    amounts = [0.5, 1.0, 1.0, 2.0, 0.5, 250.0]
    return "Many tiny authorisations from one device in a minute, most declined, then one larger one approved.", [
        ev(
            120 + i,
            "auth",
            at(seconds=8 * i),
            rail="card_cnp",
            amount=a,
            device_id=77,
            counterparty_id=650,
            counterparty_type="merchant",
            status="declined" if 0 < i < 5 else "approved",
            channel="ecom",
            currency="USD",
        )
        for i, a in enumerate(amounts)
    ]


def c016():
    lines = [
        CreditLine(account_id=9, event_time=at(days=30 * i), limit=lim, balance=bal)
        for i, (lim, bal) in enumerate([(1000, 100), (2000, 200), (5000, 400), (9000, 700), (9000, 8900)])
    ]
    ups = [
        ev(130 + i, "credit_limit_change", at(days=30 * i), account_id=9, rail="card_cnp", amount=lim, status="approved")
        for i, lim in enumerate([2000, 5000, 9000], start=1)
    ]
    spend = ev(140, "purchase", at(days=118), account_id=9, rail="card_cnp", amount=8200, status="approved")
    opens = [opening(a, at(days=-5), "credit_card", address="7 Ring Road", phone=f"+1-555-03{a:02d}") for a in (9, 10)]
    return (
        "The limit rises four times with small balances, then the balance hits the limit; a second account shares the address.",
        [*opens, *lines, *ups, spend],
    )


def c017():
    t = at()
    return "Several student-product applications share one address hash and one phone hash.", [
        opening(
            i, t + timedelta(hours=i), "student_account", address="9 Campus Way", phone="+1-555-0111", email=f"s{i}@example.test"
        )
        for i in range(1, 5)
    ]


def c018():
    t = at()
    recs: list[Record] = [
        opening(i, t + timedelta(minutes=i), "bonus_account", device="dev-farm", phone=f"+1-555-02{i:02d}") for i in range(1, 4)
    ]
    recs += [
        ev(
            150 + i,
            "promo_claim",
            t + timedelta(minutes=10 + i),
            account_id=i,
            rail="wallet",
            amount=25,
            counterparty_id=1,
            counterparty_type="promo",
            device_id=88,
        )
        for i in range(1, 4)
    ]
    return "Three openings from one device each claim the welcome bonus within minutes.", recs


def c019():
    t = at()
    recs: list[Record] = []
    for i in range(1, 4):
        o = AccountOpening(
            account_id=i, event_time=t + timedelta(days=i), product="small_business_loan",
            attributes=[
                attr("registration_id", f"reg-{i}", i, t),
                attr("employer_id", "payroll-77", i, t),
                attr("address", "5 Shared Plaza", i, t),
            ],
            extra={"requested_amount": 20833.0, "employees": 1},
        )  # fmt: skip
        app = ev(
            165 + i,
            "loan_application",
            t + timedelta(days=i),
            account_id=i,
            amount=20833,
            status="approved",
            channel="lender_portal",
            extra={"employees": 1},
        )
        recs += [
            o,
            app,
            ev(
                160 + i,
                "payout",
                t + timedelta(days=i + 2),
                account_id=i,
                amount=20833,
                status="approved",
                channel="loan_disbursement",
            ),
        ]
    return (
        "Loan applications with different registration ids share a payroll id and an address, and are paid out within two days.",
        recs,
    )


def c020():
    t = at()
    recs: list[Record] = []
    for i in range(3):
        a = 10 + i
        recs += [
            ev(
                170 + 2 * i,
                "transfer",
                t + timedelta(hours=i),
                account_id=50 + i,
                rail="instant",
                amount=950,
                counterparty_id=a,
                counterparty_type="account",
                extra={"direction": "in"},
            ),
            ev(
                171 + 2 * i,
                "transfer",
                t + timedelta(hours=i + 2),
                account_id=a,
                rail="instant",
                amount=940,
                counterparty_id=900,
                counterparty_type="external",
                extra={"direction": "out"},
            ),
            attr("payee", "payee-9", a, t, entity_type="account"),
        ]
    return (
        "Three accounts each receive money and send almost all of it out within two hours, and all three pay the same payee.",
        recs,
    )


CASES: dict[str, Callable[[], tuple[str, list[Record]]]] = {f"{i:03d}": globals()[f"c{i:03d}"] for i in range(1, 21)}


# ---- what each case must show (the field that carries the pattern) --------------------------------------------------------


def _by_id(rs: list[Record]) -> dict[int, Event]:
    return {e.event_id: e for e in events(rs)}


def _points_to(rs: list[Record], kind: str, target_status: str | None = None) -> None:
    by = _by_id(rs)
    links = [e for e in by.values() if e.event_type == kind]
    assert links
    for e in links:
        assert e.related_event_id in by and by[e.related_event_id].event_time < e.event_time
        if target_status:
            assert by[e.related_event_id].status == target_status


def _shared(rs: list[Record], name: str, n: int) -> None:
    groups = shared_attribute_groups(_entity_attrs(rs))
    assert any(k[0] == name and len(v) >= n for k, v in groups.items()), (name, groups)


def _entity_attrs(rs: list[Record]) -> list[EntityAttribute]:
    return [a for r in rs if isinstance(r, AccountOpening) for a in r.attributes] + [
        r for r in rs if isinstance(r, EntityAttribute)
    ]


def _unverified(rs: list[Record]) -> None:
    opened = {e.account_id for e in events(rs) if e.event_type == "account_open"}
    passed = {e.account_id for e in events(rs) if e.event_type == "verification" and e.extra.get("outcome") == "pass"}
    assert len(opened - passed) >= 2 and passed <= opened


def _pass_through(rs: list[Record]) -> None:
    ev_ = events(rs)
    for out in (e for e in ev_ if e.extra.get("direction") == "out"):
        inbound = [e for e in ev_ if e.extra.get("direction") == "in" and e.counterparty_id == out.account_id]
        assert inbound and timedelta(0) < out.event_time - inbound[0].event_time <= timedelta(hours=3)


def _gap(rs: list[Record]) -> None:
    by_ref: dict[str, dict[str, float]] = {}
    for r in rs:
        if isinstance(r, LedgerEntry):
            by_ref.setdefault(r.reference or "", {})[r.side] = r.amount
    assert any(abs(v.get("ledger", 0) - v.get("bank", 0)) > 0 for v in by_ref.values())


def _new_beneficiary(rs: list[Record]) -> None:
    ev_ = events(rs)
    added = {e.counterparty_id: e.event_time for e in ev_ if e.event_type == "beneficiary_add"}
    paid = [e for e in ev_ if e.event_type == "payment"]
    assert paid and all(e.counterparty_id in added and e.event_time > added[e.counterparty_id] for e in paid)


def _ordered(rs: list[Record], kinds: list[str]) -> None:
    got = [e.event_type for e in sorted(events(rs), key=lambda e: e.event_time)]
    assert got == kinds, got


def _chain(rs: list[Record]) -> None:
    types = {e.counterparty_type for e in events(rs)}
    assert types & {"wallet", "exchange"}
    assert any(e.counterparty_type == "exchange" for e in events(rs))


CHECKS: dict[str, Callable[[list[Record]], None]] = {
    "001": lambda rs: (
        _points_to(rs, "deposit_return", "approved"),
        _assert(_by_id(rs)[1].available_time > _by_id(rs)[1].event_time),
    ),  # type: ignore[operator]
    "002": lambda rs: (_points_to(rs, "refund", "declined"), _gap(rs)),
    "003": _unverified,
    "004": _gap,
    "005": _new_beneficiary,
    "006": lambda rs: (_new_beneficiary(rs), _gap(rs), _assert(len(events(rs)) == 4)),
    "007": _gap,
    "008": lambda rs: (_points_to(rs, "refund", "reversed"), _points_to(rs, "dispute", "reversed")),
    "009": lambda rs: (_ordered(rs, ["purchase", "status_change", "payout"]), _points_to(rs, "payout")),
    "010": lambda rs: _ordered(rs, ["credential_change", "verification", "payout_method_change", "payout"]),
    "011": lambda rs: (_ordered(rs, ["onramp", "wallet_transfer", "wallet_transfer"]), _chain(rs)),
    "012": lambda rs: (_chain(rs), _assert(any(e.event_type == "screening_hit" for e in events(rs)))),
    "013": lambda rs: (_shared(rs, "document_image", 2), _assert(any(e.event_type == "verification" for e in events(rs)))),
    "014": lambda rs: _points_to(rs, "dispute", "approved"),
    "015": lambda rs: _assert(Counter(e.status for e in events(rs))["declined"] >= 2 and min(e.amount for e in events(rs)) < 1.0),
    "016": lambda rs: (
        _assert(
            [r.limit for r in rs if isinstance(r, CreditLine)] == sorted(r.limit for r in rs if isinstance(r, CreditLine))
            and [r for r in rs if isinstance(r, CreditLine)][-1].balance
            > 0.9 * [r for r in rs if isinstance(r, CreditLine)][-1].limit
        )
        and _shared(rs, "address", 2)
    ),
    "017": lambda rs: (_shared(rs, "address", 4), _shared(rs, "phone", 4)),
    "018": lambda rs: (_shared(rs, "device", 3), _assert(sum(e.event_type == "promo_claim" for e in events(rs)) == 3)),
    "019": lambda rs: (
        _shared(rs, "employer_id", 3),
        _shared(rs, "address", 3),
        _assert(sum(e.event_type == "loan_application" for e in events(rs)) == 3),
    ),
    "020": lambda rs: (_pass_through(rs), _shared(rs, "payee", 3)),
}


def _assert(cond: object) -> None:
    assert cond


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_episode_pattern_validates_round_trips_and_shows_its_signal(case_id):
    description, records = CASES[case_id]()
    assert description and description[0].isupper() and description.endswith(".") and records
    for r in records:
        assert type(r).model_validate_json(r.model_dump_json()) == r
        assert type(r).model_validate(r.model_dump(mode="json")) == r
    CHECKS[case_id](records)
    for e in events(records):
        assert e.event_type in EVENT_TYPES and e.counterparty_type in COUNTERPARTY_TYPES


def test_the_twenty_cases_are_all_present():
    assert sorted(CASES) == [f"{i:03d}" for i in range(1, 21)] == sorted(CHECKS)


def test_new_event_fields_are_optional_and_checked():
    e = ev(1, "purchase", T0)
    assert (e.related_event_id, e.status, e.available_time, e.currency, e.channel) == (None, None, None, None, None)
    with pytest.raises(ValidationError):
        ev(1, "purchase", T0, status="settled")
    with pytest.raises(ValidationError):
        ev(1, "purchase", T0, unknown_field=1)


def test_attributes_must_be_hashed_and_equal_values_link():
    with pytest.raises(ValidationError, match="never the raw value"):
        EntityAttribute(entity_type="account", entity_id=1, name="email", value_hash="someone@example.test", first_seen=T0)
    assert hash_attribute("email", " A@x.test ") == hash_attribute("email", "a@x.test") != hash_attribute("phone", "a@x.test")
    groups = shared_attribute_groups([attr("phone", "1", 1, T0), attr("phone", "1", 2, T0), attr("phone", "2", 3, T0)])
    assert list(groups.values()) == [[("account", 1), ("account", 2)]]
    assert shared_attribute_groups([attr("phone", "1", 1, T0)] * 2) == {}


def test_ledger_and_credit_line_checks():
    with pytest.raises(ValidationError):
        LedgerEntry(entry_id=1, event_time=T0, account_id=1, amount=1.0, side="other")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CreditLine(account_id=1, event_time=T0, limit=-1.0, balance=0.0)


def test_new_models_are_in_json_schemas():
    schemas = json_schemas()
    for name in ("EntityAttribute", "AccountOpening", "LedgerEntry", "CreditLine"):
        assert schemas[name]["additionalProperties"] is False
    props = schemas["Event"]["properties"]
    assert {"related_event_id", "status", "available_time", "currency", "channel"} <= set(props)
    assert not {"related_event_id", "status", "available_time", "currency", "channel"} & set(schemas["Event"]["required"])


@pytest.mark.parametrize("scenario", list_scenarios())
def test_every_simulator_frame_still_validates(scenario):
    full = make(scenario, seed=0, n_events=1500)
    obs = make(scenario, seed=0, n_events=1500, view="observable")
    validate_frame(obs, "observable")
    assert set(full["event_type"].astype(str)) <= set(EVENT_TYPES)
    assert set(full["counterparty_type"].astype(str)) <= set(COUNTERPARTY_TYPES)
    for row in obs.head(50).itertuples():
        e = Event(
            event_id=int(row.event_id), event_time=row.event_time.floor("us").to_pydatetime(), account_id=int(row.account_id),
            event_type=str(row.event_type), rail=str(row.rail), amount=float(row.amount),
            counterparty_type=str(row.counterparty_type),
        )  # fmt: skip
        assert Event.model_validate_json(e.model_dump_json()) == e


def test_vocabulary_covers_the_simulator():
    assert set(SIM_EVENT_TYPES) <= set(EVENT_TYPES) and set(CP_TYPES) <= set(COUNTERPARTY_TYPES)

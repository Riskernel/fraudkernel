"""Loan applications through a fintech lender: batches of applications that pay out to shared bank accounts.

A fintech lender takes applications online and pays each approved loan to the bank account the applicant names. Every
application is one ``signup`` event: ``amount`` is the loan requested, ``counterparty_id`` is the disbursement bank account
(type ``account``), ``session_sec`` is the time spent on the form.

* honest applicants: one account, one bank account, the home device and IP, a form filled in over minutes.
* honest agents (accountants, bookkeepers): each files 10 to 30 clients over a few days from one office device and IP, with a
  different bank account for each client. They make device and IP fan-in noisy on purpose.
* honest linked pairs: owners who apply for two businesses together and name one bank account.
* ``ppp_application`` (fraud): an operator files a batch of applications on distinct accounts. Groups of 1 to 5 of them name the
  same bank account, the operator reuses a small pool of IPs and devices, filing is quick, and the amounts cluster near one
  figure per operator (a payroll-formula number). Shared bank account and shared IP are INFERENCE in the research file for
  episode 019, not published indicators; the published ones are many loans at one address and implausible pay per employee.

Labels arrive months after the application and for only part of a batch (``config.DEFAULT_LABEL_SPECS``), so use
``horizon_days=360`` or more. Every default below is illustrative. The research file marks none of these rates as measured.
"""

from __future__ import annotations

import numpy as np

from ..common import (
    CPT,
    DAY,
    ETYPE,
    RAIL,
    fit_sizes,
    legit_identity,
    make_population,
    part,
    sample_times,
)  # fmt: skip
from ..config import SimConfig

DEFAULT_FRAUD_RATE = 0.008
DEFAULT_FRIENDLY_FRAUD_RATE = 0.0
AGENT_SHARE = 0.08  # honest applications filed through an agent (illustrative)
AGENT_CLIENTS = (10, 30)  # clients per agent (illustrative)
LINKED_SHARE = 0.02  # honest applications that name another applicant's bank account (illustrative)
BATCH_MEDIAN, BATCH_SIGMA, BATCH_LO, BATCH_HI = 40.0, 0.6, 12, 200  # applications per operator (illustrative)
NEAR_FIGURE_SHARE = 0.75  # share of an operator's amounts within 3% of its figure (illustrative)

_AGENT_DEV = 7 * 10**9  # id offsets that cannot collide with realism.py's
_AGENT_IP = 7 * 10**9
_OP_IP = 5 * 10**9
_BANK_BASE = 10_000_000_000  # bank accounts live in their own range: ids are permuted jointly with account ids


def generate(rng: np.random.Generator, cfg: SimConfig, fraud_rate: float):
    n, H = cfg.n_events, cfg.horizon_s
    n_fraud = int(n * fraud_rate)
    sizes = fit_sizes(rng, n_fraud, BATCH_MEDIAN, BATCH_SIGMA, BATCH_LO, BATCH_HI)
    n_ops = sizes.size
    nf = int(sizes.sum())
    nl = n - nf
    n_agent_apps = int(AGENT_SHARE * nl)
    agent_sizes = fit_sizes(rng, n_agent_apps, 20.0, 0.3, *AGENT_CLIENTS)
    na = int(agent_sizes.sum())
    n_hon = nl - na  # ordinary applicants
    n_acc = nl  # honest accounts: ordinary applicants first, then agent clients
    pop = make_population(rng, n_acc)
    parts = []

    # ---- honest ordinary applicants ----------------------------------------------------
    acct = np.arange(n_hon, dtype=np.int64)
    dev, ip = legit_identity(rng, pop, acct)
    t = sample_times(rng, n_hon, cfg.horizon_days)
    bank = _BANK_BASE + acct
    linked = np.flatnonzero(rng.random(n_hon) < LINKED_SHARE)  # two businesses, one owner, one bank account
    other = rng.integers(0, n_hon, linked.size)
    t[linked] = t[other] + rng.uniform(0.0, 2 * DAY, linked.size)
    bank[linked] = bank[other]
    amount = np.clip(rng.lognormal(np.log(12_000.0), 0.8, n_hon), 500.0, 150_000.0)
    parts.append(
        part(
            n_hon,
            "legit",
            t=t,
            account=acct,
            device=dev,
            ip=ip,
            cp=bank,
            cp_type=CPT["account"],
            etype=ETYPE["signup"],
            rail=RAIL["ach"],
            amount=amount,
            geo=rng.exponential(15.0, n_hon),
            sess=rng.lognormal(np.log(600.0), 0.6, n_hon),
        )  # fmt: skip
    )

    # ---- honest agents: many clients, one device, different bank accounts -----------------
    if na:
        agent = np.repeat(np.arange(agent_sizes.size), agent_sizes)
        t0 = rng.uniform(0.0, H - 3 * DAY, agent_sizes.size)
        aacct = n_hon + np.arange(na, dtype=np.int64)
        parts.append(
            part(
                na,
                "legit",
                t=t0[agent] + rng.uniform(0.0, 3 * DAY, na),
                account=aacct,
                device=_AGENT_DEV + agent,
                ip=_AGENT_IP + agent,
                cp=_BANK_BASE + aacct,
                cp_type=CPT["account"],
                etype=ETYPE["signup"],
                rail=RAIL["ach"],
                amount=np.clip(rng.lognormal(np.log(12_000.0), 0.8, na), 500.0, 150_000.0),
                geo=rng.exponential(15.0, na),
                sess=rng.lognormal(np.log(420.0), 0.5, na),
            )  # fmt: skip
        )

    # ---- operators: batches that share bank accounts, IPs and an amount figure ---------------
    if nf:
        op = np.repeat(np.arange(n_ops), sizes)
        starts = np.cumsum(sizes) - sizes
        pos = np.arange(nf) - np.repeat(starts, sizes)
        per_bank = rng.integers(1, 6, n_ops)  # applications per bank account, 1 to 5
        bank_local = pos // per_bank[op]
        bank_start = np.cumsum(np.ceil(sizes / per_bank).astype(np.int64))
        bank_start = np.concatenate([[0], bank_start[:-1]])
        fbank = _BANK_BASE + n_acc + bank_start[op] + bank_local
        pool_ip = rng.integers(3, 9, n_ops)  # IPs per operator
        pool_dev = rng.integers(1, 4, n_ops)  # devices per operator
        ip_pick = np.floor(rng.random(nf) * pool_ip[op]).astype(np.int64)
        dev_pick = np.floor(rng.random(nf) * pool_dev[op]).astype(np.int64)
        fip = _OP_IP + op * 16 + ip_pick
        fdev = pop.dev_attacker_base + op * 4 + dev_pick
        figure = np.clip(rng.lognormal(np.log(12_000.0), 0.4, n_ops), 3_000.0, 20_833.0)
        near = rng.random(nf) < NEAR_FIGURE_SHARE
        famt = np.where(
            near, figure[op] * rng.uniform(0.97, 1.0, nf), np.clip(rng.lognormal(np.log(12_000.0), 0.6, nf), 500.0, 150_000.0)
        )
        t_start = rng.uniform(0.03 * H, 0.9 * H, n_ops)
        window = rng.uniform(1.0, 10.0, n_ops) * DAY
        parts.append(
            part(
                nf,
                "ppp_application",
                t=t_start[op] + rng.random(nf) * window[op],
                account=n_acc + np.arange(nf, dtype=np.int64),
                device=fdev,
                ip=fip,
                cp=fbank,
                cp_type=CPT["account"],
                etype=ETYPE["signup"],
                rail=RAIL["ach"],
                amount=famt,
                geo=rng.exponential(15.0, nf),
                sess=rng.lognormal(np.log(120.0), 0.5, nf),
                case=op,
                hop=0,
            )  # fmt: skip
        )
    return parts, np.zeros(n, bool)

# The fraud data science landscape

A map of what already exists for people who want to learn, benchmark or build fraud detection in the open, with an
honest note on what each thing is good for and where it falls short. It exists so that fraudkernel does not pretend the
field started with it, and so that you can find the right tool without reading ten READMEs.

**Disclosure.** fraudkernel is written by Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel), a
commercial fraud-scoring company. Riskernel appears once, in the vendor map, and is marked as the author's company.
Amir is a former Head of Fraud Data Science at NICE Actimize, which also appears in the vendor map, so read that entry
with that in mind. Vendor descriptions below are the vendors' own words; nothing here is a ranking or a product test.

**How this page was checked.** Every URL below was opened on 2026-11-02 (ET). GitHub star counts, licences and
last-push dates come from the public GitHub API on that date and will drift. Dataset sizes come from the dataset's own
page or paper, quoted where it matters. Some government hosts (Federal Reserve, CFPB, legislation.gov.uk) refused
connections from the build machine, so for those the entry names the copy that was actually opened (Cornell LII or the
Internet Archive) next to the official source. Nothing here is legal advice.

Contents: [Public datasets](#1-public-datasets) | [Open-source tools](#2-open-source-tools-and-simulators) |
[Paper lists](#3-paper-lists-we-link-to-and-do-not-copy) | [Regulation](#4-regulation-that-shapes-the-problem) |
[Vendor map](#5-neutral-vendor-map-by-category) | [Where fraudkernel fits](#6-where-fraudkernel-fits)

---

## 1. Public datasets

The recurring problem: real fraud data is private, so the public record is a handful of old, anonymised or simulated
sets. Most are random-split friendly and carry none of the things that make production fraud hard (late labels,
friendly-fraud noise, labels only on reviewed alerts, shared devices, several payment rails, a dollar budget).

### Kaggle "Credit Card Fraud Detection" (`creditcard.csv`)

- URL: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
- What it is, in its own words: European cardholders' transactions from September 2013, "492 frauds out of 284,807
  transactions" over two days (0.172% positive). Features V1 to V28 are "the principal components obtained with PCA";
  only `Time` and `Amount` are untransformed. The page recommends AUPRC for scoring.
- Licence: Database Contents licence (Open Database).
- Honest critique: the single most-used fraud teaching dataset, and a poor model of production. Two days of data means
  no seasonality, no drift and no label delay. PCA features hide what a feature means, so you cannot reason about
  point-in-time correctness, entity history or velocity. There is no account, device, merchant or beneficiary id, so
  graph and behavioural ideas cannot be tried. The usual notebook shuffles rows into a random train/test split, which
  lets a model see the future; that is the trap fraudkernel's first notebook measures.
- Useful for: a first look at class imbalance and metric choice. Not for: judging whether a model will work live.

### IEEE-CIS Fraud Detection (Kaggle competition)

- URL: <https://www.kaggle.com/c/ieee-fraud-detection> (data page: <https://www.kaggle.com/competitions/ieee-fraud-detection/data>)
- What it is: e-commerce card-not-present transactions supplied by Vesta Corporation, split into a transaction table
  and an identity table joined on `TransactionID`. Amazon's benchmark lists its train split at 561,013 rows with a 3.50%
  fraud ratio ([FDB](https://github.com/amazon-science/fraud-dataset-benchmark)). Published papers disagree on how many
  columns it has, which tells you something about how opaque it is.
- Honest critique: one of the few large, real, labelled card-not-present sets, so it is the best public stand-in for
  a real feature set. But many columns are Vesta-engineered and anonymised (`V1`...), `TransactionDT` is a time offset
  from an undisclosed reference rather than a timestamp, and the label-arrival process is not documented, so you cannot
  tell how mature a label is at any given time. Treat any competition-specific trick that reconstructs identity from anonymised columns as non-transferable
  to a live system.
- Useful for: tabular modelling practice on real-looking noise. Not for: label-delay or alert-budget questions.

### Bank Account Fraud (BAF), NeurIPS 2022 (Feedzai)

- URLs: <https://github.com/feedzai/bank-account-fraud>, paper <https://arxiv.org/abs/2211.13358>, data
  <https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022>
- What it is: "the first publicly available privacy-preserving, large-scale, realistic suite of tabular datasets",
  generated with tabular-synthesis techniques from an anonymised real bank-account-opening fraud dataset. Each variant
  deliberately contains a type of bias, for fairness and drift stress tests. Accepted at NeurIPS 2022.
- Licence note: the repository's code is Apache 2.0, with a header asking commercial users of the code to contact
  oss-licenses@feedzai.com; check the dataset page for data terms before reuse.
- Honest critique: the best public set for temporal drift and fairness evaluation, and its stated focus is temporal
  dynamics. It covers account opening only (one fraud typology, one rail), its variants are flat tables rather than
  entity graphs, and the paper's focus is not label delay or alert capacity. Good science, narrow scenario.
- Useful for: drift, fairness and operating-point studies on application fraud.

### PaySim (Kaggle "Synthetic Financial Datasets For Fraud Detection")

- URL: <https://www.kaggle.com/datasets/ealaxi/paysim1>; simulator: <https://github.com/EdgarLopezPhD/PaySim>
- What it is: a mobile-money simulator calibrated on "one month of financial logs from a mobile money service
  implemented in an African country". The Kaggle copy is "scaled down 1/4 of the original" and covers 744 hourly steps
  (30 days) with types CASH-IN, CASH-OUT, DEBIT, PAYMENT and TRANSFER. Licence on the dataset: CC BY-SA 4.0; the
  simulator repository is GPL-3.0.
- Honest critique: the page itself warns that fraudulent transactions are cancelled, so the balance columns "must not be
  used" for detection; a model that uses them is learning from information a live system would not have. Fraud is a simple
  transfer-then-cash-out pattern, there is no device or IP, and no label delay. The simulator code has been quiet since
  2021.
- Useful for: a quick mobile-money teaching example if you drop the balance columns.

### Sparkov simulated credit-card transactions

- URLs: <https://www.kaggle.com/datasets/kartik2112/fraud-detection> (CC0), generator
  <https://github.com/namebrandon/Sparkov_Data_Generation>
- What it is: simulated card transactions for 1 Jan 2019 to 31 Dec 2020, "1000 customers doing transactions with a pool
  of 800 merchants", built with a profile-driven generator and the `faker` library.
- Honest critique: convenient and large, with real-looking columns (merchant, category, geography), but the customer and
  merchant pools are tiny, behaviour comes from hand-set profile ranges, and fraud injection is simple. There is no
  device or network layer and no label delay, so it cannot expose the evaluation mistakes that matter most. Amazon's
  benchmark includes it as a card-fraud task.

### Elliptic Data Set (Bitcoin transaction graph)

- URL: <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set>; paper <https://arxiv.org/abs/1908.02591>
- What it is: 203,769 transaction nodes and 234,355 edges with 166 features each; 4,545 nodes (2%) labelled illicit,
  42,019 (21%) licit, the rest unlabelled; 49 time steps. Licence CC BY-NC-ND 4.0.
- Honest critique: the standard public graph benchmark and a real one, with a time axis that makes a temporal split
  possible. The features are anonymised, most nodes are unlabelled, and it is a cryptocurrency ledger, so it says little
  about card or bank payments. The non-commercial, no-derivatives licence limits what you can build on it.

### Fraud Dataset Benchmark (FDB, Amazon) as a collection

- URLs: <https://github.com/amazon-science/fraud-dataset-benchmark>, paper <https://arxiv.org/abs/2208.14417>
- Not a new dataset: a loader and fixed splits over nine public sets (IEEE-CIS, `creditcard.csv`, Sparkov and others)
  covering card fraud, bots, malicious URLs, fake jobs, loan default and IP blocklists. See section 2.

### Dal Pozzolo et al. 2018 (the canonical citation for label delay)

- Dal Pozzolo, Boracchi, Caelen, Alippi, Bontempi, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy",
  IEEE TNNLS 29(8), 2018. Introduces verification latency and the alert-feedback interaction, from the ULB group that released
  `creditcard.csv`. fraudkernel builds on that framing.

### Dal Pozzolo et al. 2018 (the canonical citation for label delay)

- Dal Pozzolo, Boracchi, Caelen, Alippi, Bontempi, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy",
  IEEE TNNLS 29(8), 2018. Introduces verification latency and the alert-feedback interaction, from the ULB group that released
  `creditcard.csv`. fraudkernel builds on that framing.

### Fraud-Detection-Handbook simulated data

- URLs: <https://fraud-detection-handbook.github.io/fraud-detection-handbook/>,
  <https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook>,
  pre-generated data <https://github.com/Fraud-Detection-Handbook/simulated-data-transformed>
- What it is: the open book "Reproducible Machine Learning for Credit Card Fraud Detection" with a small card-fraud
  simulator and chapters on model validation. 751 stars; last push 2024-02-07; code licence not declared in the
  API.
- Honest critique: the best practitioner handbook in the open and the closest ancestor of fraudkernel's approach to honest
  evaluation. Its simulator is cards only, with terminals and customers but no devices, mule chains, other rails or
  alert-only labels, and it has not been updated since early 2024. The Kaggle `creditcard.csv` page itself links to it.

---

## 2. Open-source tools and simulators

| Tool | URL | What it is | Honest critique |
|---|---|---|---|
| **PyOD** | <https://github.com/yzhao062/pyod> (paper: <https://jmlr.org/papers/v20/19-011.html>) | Python outlier-detection toolbox, BSD-2-Clause, about 10k stars, active in Oct 2026. | The standard unsupervised toolbox; a good baseline source (IsolationForest, ECOD, etc.). It is a library of detectors, not an evaluation protocol: nothing about label delay, budgets or time-aware splits. |
| **PyGOD** | <https://github.com/pygod-team/pygod> (paper: <https://arxiv.org/abs/2204.12095>) | Graph outlier detection library built on PyTorch Geometric, BSD-2-Clause, about 1.5k stars. Companion benchmark: [BOND](https://arxiv.org/abs/2206.10071). | Good for research on attributed-graph anomalies. It is a research library for attributed-graph anomalies, not a payment-fraud toolkit; last push 2024-11-14. |
| **DGFraud** | <https://github.com/safe-graph/DGFraud> | "A Deep Graph-based Toolbox for Fraud Detection", Apache-2.0, about 760 stars. | Reference implementations of graph fraud models. Last push 2022-04-20, so check compatibility with current deep-learning libraries before relying on it. |
| **Marble** | <https://github.com/checkmarble/marble>, <https://www.checkmarble.com/> | Open-core "real time decision engine for fraud and AML": rules, screening, case review. About 620 stars, active Oct 2026. | Source-available under the Elastic License 2.0, not an OSI open-source licence, and its own README markets it as an alternative to commercial platforms. A rules and case-management product, not a modelling or evaluation toolkit. |
| **Jube** | <https://github.com/jube-home/aml-fraud-transaction-monitoring> | Open-source transaction monitoring for AML and fraud (repo moved from `jube-home/jube`), AGPL-3.0, about 115 stars, active Oct 2026. | A deployable monitoring engine; AGPL matters for embedding in a closed product. It brings no datasets or benchmark. |
| **AMLSim** | <https://github.com/IBM/AMLSim> | Multi-agent simulator of banking transactions with injected money-laundering patterns, Apache-2.0, about 410 stars. | Money laundering, not fraud, and a Java/MASON stack that is heavy to set up. Last push 2025-09. Its patterns are a good model for how to describe typologies. |
| **PaySim** | <https://github.com/EdgarLopezPhD/PaySim> | Java mobile-money simulator (GPL-3.0, about 134 stars). | See the dataset entry above. GPL-3.0 is a copyleft licence, and the project has been quiet since 2021. |
| **Feedzai BAF** | <https://github.com/feedzai/bank-account-fraud> | Dataset suite and experiments, see section 1. | See above. |
| **Amazon Fraud Dataset Benchmark** | <https://github.com/amazon-science/fraud-dataset-benchmark> | MIT, about 280 stars. Python loaders, standard train/test splits and metrics over nine public datasets. | Standardises comparison, which is valuable, but only over the public datasets above and inherits their limits. Last push 2023-09. |
| **SantanderAI gen-fraud-graph** | <https://github.com/SantanderAI/gen-fraud-graph> | Apache-2.0 generator of large synthetic account/transaction graphs, "1K to 100M+ accounts", with injected cyclic laundering rings of 4 to 7 hops and optional embeddings. About 295 stars, pushed Oct 2026. | Designed for graph-database load tests and GNN training. Fraud is one pattern (cycles), there are no labels with delay, no devices or dollars-and-budget model, and its README says it is not yet on PyPI. |
| **Fraud-Detection-Handbook** | <https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook> | Book plus a simulator, see section 1. | See above. |
| **Sparkov** | <https://github.com/namebrandon/Sparkov_Data_Generation> | Profile-driven card-transaction generator behind the Kaggle Sparkov set. | See above. |

What nearly all of them have in common: they supply data or detectors. Few supply a protocol that tells you whether the
number you got will survive production, which is the gap fraudkernel aims at.

---

## 3. Paper lists we link to and do not copy

These are curated by other people, and we point readers at them rather than reproducing their lists.

- **safe-graph/graph-fraud-detection-papers**: <https://github.com/safe-graph/graph-fraud-detection-papers>.
  "A curated list of Graph/Transformer-based fraud, anomaly, and outlier detection papers & resources." About 1,900
  stars on 2026-11-02, pushed Sep 2026. The reference list for graph methods.
- **benedekrozemberczki/awesome-fraud-detection-papers**:
  <https://github.com/benedekrozemberczki/awesome-fraud-detection-papers>. "A curated list of data mining papers about
  fraud detection." About 1,840 stars, CC0-1.0, last push Jan 2026. Broader than graphs, mostly older data-mining
  work.

Both are paper lists, not code you can run, and neither tells you how to evaluate a model honestly. That is not a
criticism of them; it is a different job.

---

## 4. Regulation that shapes the problem

Regulation decides who pays when fraud succeeds, and therefore what a fraud team is allowed to optimise. These notes
describe public texts as read on 2026-11-02; they are a map, not legal advice.

### UK: Payment Systems Regulator APP reimbursement

- URLs: <https://www.psr.org.uk/our-work/app-scams/> and the maximum-level policy statement
  <https://www.psr.org.uk/publications/policy-statements/ps247-faster-payments-app-scams-reimbursement-requirement-confirming-the-maximum-level-of-reimbursement/>
- What it says: since 7 October 2024, payment firms must reimburse victims of authorised push payment (APP) scams on
  Faster Payments, with a per-claim cap of GBP 85,000 (PS24/7, which lowered the earlier cap). The cap and start date
  were read on the PSR policy-statement page and in law-firm summaries.
- Why it matters for modelling: reimbursement is now an obligation on payment firms, so "the customer authorised it" is no longer a
  reason to ignore a scam payment, and the cost of a missed scam is a modelled dollar (pound) loss.

### US: Regulation E (Electronic Fund Transfer Act)

- URLs (the copies opened): <https://www.law.cornell.edu/cfr/text/12/1005.2>,
  <https://www.law.cornell.edu/cfr/text/12/1005.6>, <https://www.law.cornell.edu/cfr/text/12/1005.11>. The CFPB also publishes
  Regulation E on consumerfinance.gov (that host refused the build machine's connection, so it is not linked).
- What it says: 12 CFR 1005.2(m) defines an unauthorized transfer as one initiated "by a person other than the consumer
  without actual authority", excluding, for example, a transfer by a person the consumer gave access to. 1005.6 caps
  consumer liability for unauthorized transfers (lesser of $50 or the amount, with a $500 tier when notice is late).
  1005.11 sets error-resolution timing (determination within 10 business days, extendable to 45 days under conditions).
- Why it matters for modelling: the "unauthorized" boundary decides whether a loss is the bank's. Scams where the
  customer is tricked into sending money sit in a contested grey area, which drives chargeback-like label behaviour and
  the friendly-fraud noise fraudkernel simulates.

### EU: PSD3 and the Payment Services Regulation (PSR)

- URL (law-firm briefing opened): <https://www.nortonrosefulbright.com/en/knowledge/publications/cedd39c6/psd3-and-psr-from-provisional-agreement-to-2026-readiness>.
  The primary texts are the Commission's 2023 proposals on EUR-Lex (not linked: the site did not return a page to
  the build machine).
- What it says (as of that briefing): Parliament and Council reached provisional political agreement on 27 November
  2025. Where a fraudster poses as the customer's payment provider, the transaction is treated as unauthorised and the
  provider reimburses if the user reports to the police and notifies the provider; providers must check that a payee's
  name matches the account identifier; the PSR applies 18 months after entry into force, with name-matching liability
  at 24 months. Publication in the Official Journal was not confirmed as of 2026-11-02 (the end-of-Q2 2026 date in
  that briefing has passed; the EUR-Lex procedure page for the Commission's PSR proposal, 2023/0210(COD), still showed
  "Ongoing" in search results: <https://eur-lex.europa.eu/procedure/EN/2023_210>), so confirm the in-force status
  before relying on it.
- Why it matters for modelling: it moves impersonation-scam losses onto the provider and makes payee-name checks a
  liability, so score features and alert budgets for instant payments become a compliance matter.

### US model risk: SR 11-7

- URL (Internet Archive snapshot of the Federal Reserve letter, the copy opened):
  <https://web.archive.org/web/2024/https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm>. The original is
  on federalreserve.gov, which refused the build machine's connection.
- What it says: SR 11-7, "Guidance on Model Risk Management", dated 4 April 2011 and issued jointly by the Federal
  Reserve and the OCC, sets expectations for model development, validation, ongoing monitoring, outcomes analysis,
  effective challenge and governance, including vendor models.
- Why it matters for modelling: any bank-owned fraud model is expected to have documented validation and outcomes
  analysis. An evaluation that cannot say how label delay or selection bias was handled will not satisfy a serious
  validator; that is the practical reason honest backtesting is more than good style.

---

## 5. Neutral vendor map by category

Fraud is bought as much as built. The map below lists commercial products by what they mainly do, in alphabetical
order inside each category, using each vendor's own homepage description (opened 2026-11-02). It is a starting
point for buyers, not a ranking, and a vendor can sit in more than one category. fraudkernel is independent of every
vendor listed.

**Payments and enterprise fraud platforms (banks and large processors)**

- [Feedzai](https://www.feedzai.com): "AI-Native Fraud & Financial Crime Prevention Platform".
- [Featurespace](https://www.featurespace.com): "real-time machine learning solutions to prevent fraud and financial crime".
- [NICE Actimize](https://www.niceactimize.com/fraud-management): enterprise fraud management for regulated institutions.
  *Disclosure: the author is a former employee.*
- [Riskernel](https://riskernel.com/?r=gh-fraudkernel): real-time fraud-scoring API; its
  site states a 47 ms median (under 50 ms) decision time. *Disclosure: Riskernel is the author's company and the sole
  reason this page lists a vendor by that name; the claim is the vendor's own and is not tested here.*

**E-commerce and marketplace fraud (card-not-present, chargebacks, account abuse)**

- [Forter](https://www.forter.com): "AI powered fraud, abuse, and payment decisions".
- [Sift](https://www.sift.com): "Stop payment fraud, account takeover and fake accounts in real time".
- [Stripe Radar](https://stripe.com/radar): fraud detection built into Stripe payments.

**Real-time risk for fintechs and banks, with orchestration and AML**

- [Alloy](https://www.alloy.com): "AI-powered risk management platform that accelerates onboarding, stops financial crime".
- [DataVisor](https://www.datavisor.com): "fraud and risk management platform" for real-time response to attacks.
- [Sardine](https://www.sardine.ai): "agentic risk platform" for fraud and AML.
- [SEON](https://www.seon.io): fraud prevention and AML platform built on first-party signals.
- [Unit21](https://www.unit21.com): "agentic AI for financial crime ops", detection plus investigation automation.

**Behavioural biometrics and session signals**

- [BioCatch](https://www.biocatch.com): "Behavioral Intelligence to Prevent Fraud & Build Trust".

**Identity verification and onboarding fraud**

- [Socure](https://www.socure.com): "AI-powered identity verification platform".

**Open-source or source-available decision engines**: see Marble and Jube in section 2.

Not listed does not mean not good: the aim is a representative sample, and the list is easy to extend (see
CONTRIBUTING). If you spot a vendor description that is out of date, please open an issue.

---

## 6. Where fraudkernel fits

| Need | Best existing option | What fraudkernel adds |
|---|---|---|
| A real tabular fraud set to practise on | IEEE-CIS, BAF | Not a replacement for real data: a world where you know the truth. |
| Time-aware, drift and fairness evaluation | BAF, Fraud-Detection-Handbook | Label-maturity-aware splits, alert-only labels, friendly-fraud noise, dollar and queue-capacity metrics in one protocol. |
| Graph and entity structure | Elliptic, gen-fraud-graph, AMLSim | Shared devices, mule chains and super-nodes inside payment scenarios that also have label delay and a cost model. |
| Several rails and typologies | None public that we found | Card-not-present, instant-payment scams, account takeover and promo abuse in one entity graph. |
| Outlier-detector implementations | PyOD, PyGOD | A way to test whether those detectors survive an honest backtest. |

Last full link check: 2026-11-02 (ET). To add or fix an entry, see `CONTRIBUTING.md`.

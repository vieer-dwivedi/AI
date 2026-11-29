# Discovery Notes: Meridian Components, shipment exceptions

> Sample FDE discovery artifact. Meridian Components is a **fictional** customer and every figure below is
> illustrative (it matches the targets in the README). On a real engagement these notes come from shadowing
> coordinators and replace every number here with measured ones.

**Customer:** Meridian Components Pvt. Ltd., industrial parts, about 1,500 orders per week to OEMs in India, the
Middle East and Europe.
**Team in scope:** 6 logistics coordinators, one ops lead (approver).
**Slice chosen:** shipment exceptions of three kinds (delay, damage, dispute) plus stock-outs. Customs holds, wrong
addresses and everything else stay manual for now ("start narrow, then expand").

## Workflow map (today)

| # | Step | System the coordinator opens | Typical time |
|---|---|---|---|
| 1 | Notice the problem, usually when the customer complains or a carrier email lands | Shared inbox | Hours to a day late |
| 2 | Find the order, tier, promised date and stock | ERP (SQL) | 5 min |
| 3 | Read the carrier email and check live tracking | Email + carrier portal | 5 to 10 min |
| 4 | Open the customer contract PDF and find the delivery SLA and penalty clause | File share (PDF) | 5 to 15 min |
| 5 | Decide: reship, expedite, reroute, partial ship, credit, or wait | Judgement, informal playbook | 5 min |
| 6 | Get manager approval if it costs money | Chat or phone | 0 to several hours |
| 7 | Write the customer and carrier emails, update the ERP | Email + ERP | 5 to 10 min |

**Total: 25 to 45 minutes per exception**, across 4+ systems with no single view. 8 to 12% of shipments hit an
exception, so the team is permanently in firefighting mode.

## What the agent takes over

| Step | Agent behaviour | Human role |
|---|---|---|
| 2 to 4 | Calls ERP, carrier and contract tools in parallel, cites the clause | None |
| 5 | Compares options by cost versus penalty, recommends one, explains why | Reviews the plan |
| 6 | Parks risky actions in the approval queue | **Approves or rejects** |
| 7 | Drafts the customer email and a case note (drafts only, nothing is sent without policy clearance) | Edits and sends |

Anything involving money, dates or arithmetic is done by deterministic tools (for example `calculate_penalty`),
never by the model.

## Pain points (ranked by how often interviewees raised them)

1. **Contract penalties are missed.** Nobody has time to read the PDFs, so the cost of a delay is guessed.
2. **Late detection.** Small delays become expensive because escalation arrives after the customer has complained.
3. **Inconsistent decisions.** Two coordinators handle the same delay differently; the rules live in people's heads
   (see `data/playbook.md`).
4. **Swivel-chair work.** The same facts are copied between ERP, email, tracking pages and PDFs.
5. **Approval latency.** Managers get vague requests with no cost comparison attached.

## Autonomy boundaries agreed with the ops lead (encoded in `policy.yaml`)

| Action | Rule |
|---|---|
| Draft email, add case note | Automatic |
| Update order status | Automatic, logged |
| Book expedited freight | Approval if cost is above INR 50,000 |
| Issue credit note | Approval if amount is above INR 25,000 |
| Create reship order | Always approval |
| Send email | Approval for Tier-1 customers (or when the tier is unknown) |
| Anything not listed | Denied |
| Plan confidence below 0.8, or a reason for a human | Case goes to "needs review", never auto-closes |

The agent **proposes while humans decide** until the metrics below earn more trust (shadow mode first).

## Success metrics

| KPI | Baseline | Pilot target | Where it is measured |
|---|---|---|---|
| Handling time per exception | 25 to 45 min | under 8 min including approval | Case timestamps, trace durations |
| Time to first customer response | 6 to 24 h | under 15 min | Draft creation time |
| SLA penalties incurred | Baseline month | down 30% | ERP credit notes and contract penalties |
| Coordinator capacity | 6 FTE | about 2.5x volume with the same team | Cases closed per coordinator |
| Policy violations | n/a | **0** | `make eval`, approval log |
| Human override rate | n/a | tracked, trending down | Approval comments and rejections |

Quality gates before going live are in `README.md` section 11 (classification at least 95%, tool-call correctness
at least 90%, resolution acceptability at least 85%, 0 policy violations, 100% on the injection suite).

## Open questions for the next interview

- Which exception types are next in line, and what do real examples look like (the 40 emails here are synthetic)?
- How does the carrier actually authenticate, rate-limit and push webhooks (the demo carrier API is a mock)?
- Which ERP is it really (SAP, Oracle, Postgres), and who grants read access, then write access?
- Who may approve what: is a single ops lead enough, or do thresholds differ by region or customer tier?
- Data residency: may customer emails and contract text leave the country or the VPC when sent to an LLM provider?
- What does the customer want in the weekly review of overrides, and who owns the playbook updates?

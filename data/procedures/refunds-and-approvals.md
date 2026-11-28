---
id: proc-refunds-approvals
title: "Internal: refunds, credits and approvals"
audience: internal
updated: 2026-10-01
---

# Refunds, credits and approvals (internal)

## Fee refunds

Refund a fee only when the transaction **failed or was reversed** and a fee was
charged. Never refund a fee on a completed transaction, and never refund a
crypto network fee.

- AI agents may refund a fee of up to **25.00** themselves.
- A fee over 25.00 needs a human's approval: create an approval request
  (`fee_refund`, with the transaction id), tell the customer a colleague is
  reviewing it, and complete the refund once it's approved.

## Goodwill credits

A goodwill credit compensates for a poor experience caused by us (for example,
a long delay we caused). It is never a substitute for a refund.

- Every goodwill credit needs a human's approval when an AI agent requests it.
- A single credit is at most **50.00**.
- Don't offer a credit before it's approved; say you've asked for one.

## Approvals

- A human can't approve their own request.
- An approval covers exactly one action with the parameters it was requested
  with, and can be used once.
- If an approval is rejected, tell the customer politely, without quoting the
  reviewer's internal note.

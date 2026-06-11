# Failed Payment Policy

## Overview

When a scheduled payment fails, Northwind follows a structured recovery process
designed to give customers time to resolve payment issues before access is
affected.

## Retry Schedule

Northwind automatically retries a failed payment **3 times over 5 days** (in
line with the Payment Methods policy). The retry schedule is:

- **Retry 1:** 1 day after the initial failure
- **Retry 2:** 3 days after the initial failure
- **Retry 3:** 5 days after the initial failure

The account admin receives an email notification after each failed attempt,
with a link to update the payment method in the dashboard.

## Grace Period

If all 3 retries fail, a **14-day grace period** begins from the date of the
final failed retry. During the grace period, the account remains fully active.
Dunning emails are sent in parallel with the grace period (see the Late Fee &
Dunning policy for the dunning schedule).

## Downgrade to Read-Only

If payment is not received by the end of the 14-day grace period, the account
is **downgraded to read-only**. In read-only mode, users can view existing
data, download invoices, and export records, but cannot create, edit, or delete
data, add seats, or use integrations.

## Restoring Full Access

To restore full access from read-only status, the account admin must provide a
valid payment method and pay the outstanding balance, including any accrued late
fees. Full access is restored within one business day of a successful payment.
For assistance, contact billing@northwind.example.

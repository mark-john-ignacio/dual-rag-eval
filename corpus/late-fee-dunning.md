# Late Fee and Dunning Policy

## Late Fee

When a Northwind invoice is not paid within the net-30 payment window, a
**1.5% monthly late fee** is applied to the outstanding balance starting on day
31. The late fee compounds monthly until the balance is cleared. For example, a
$100 invoice unpaid for 60 days would accrue $1.50 in the first month and an
additional $1.52 in the second.

## Dunning Schedule

Northwind sends automated dunning emails to the billing contact on file
according to the following schedule, counted from the original invoice date:

| Day | Action |
|-----|--------|
| **Day 31** | First dunning email — payment overdue reminder |
| **Day 45** | Second dunning email — escalation notice with late-fee summary |
| **Day 60** | Third dunning email — final notice before suspension |
| **Day 75** | Account suspended |

Dunning emails are sent on **day 31**, **day 45**, and **day 60**. If payment
is not received by **day 75**, the account is suspended and access to all
Northwind services is restricted until the outstanding balance, including all
accrued late fees, is paid in full.

## Resuming Service

To resume a suspended account, the account admin must pay the full outstanding
balance (original invoice amount plus all accrued late fees). Once payment
clears, access is restored within one business day. Questions about a
suspension or outstanding balance should be directed to billing@northwind.example.

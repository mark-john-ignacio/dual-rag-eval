# Data Retention — Billing Records

## Invoice Retention

Northwind retains all invoice records for a period of **7 years** from the
invoice date, in compliance with financial record-keeping obligations under
applicable accounting and tax regulations. Invoices are stored in a tamper-evident
archive and are available to account admins on request via billing@northwind.example
for the full retention period, even if the account has been cancelled.

## Payment Data

**Payment data is tokenized and kept within PCI-DSS scope.** Northwind does not
store raw card numbers, CVV codes, or full bank account details on its own
systems. All payment credentials are handled by Northwind's PCI-DSS Level 1
certified payment processor. What Northwind retains is a payment token — a
non-reversible reference that allows recurring charges to be processed without
re-entering card details.

Payment tokens are stored only for the duration that a payment method is active
on an account. When a payment method is removed or replaced, the associated
token is deleted within 30 days.

## Personal Data in Billing Records

Billing records may contain personal data such as name, address, and email
address. This data is retained as part of the invoice for the full 7-year
retention period and is processed in accordance with Northwind's Privacy Policy.

## Data Requests

Customers may request a copy of their billing data at any time by contacting
billing@northwind.example. Deletion requests for personal data within billing
records are subject to legal retention requirements; Northwind will advise on
what can be deleted versus what must be retained for compliance purposes.

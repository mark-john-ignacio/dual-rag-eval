# Invoicing Policy

## Invoice Schedule

Northwind issues invoices on the **1st of each month** for all active
subscriptions. Invoices cover the upcoming billing period (i.e., the month
beginning on that date). If the 1st falls on a weekend or a public holiday,
the invoice is still dated the 1st but the charge processes on the next
business day.

## Payment Terms

All invoices carry **net-30 payment terms** — payment is due within 30 calendar
days of the invoice date. For enterprise customers on purchase orders, separate
net-45 terms may apply; see the Enterprise Billing policy for details.

## Invoice Number Format

Every invoice issued by Northwind uses the format **`INV-YYYY-NNNN`**, where
`YYYY` is the four-digit calendar year and `NNNN` is a zero-padded sequential
number that resets each January 1. For example, the third invoice raised in
2025 would be `INV-2025-0003`.

## Accessing Invoices

Account admins can download PDF copies of all past invoices from the Billing
section of the Northwind dashboard. Invoices are also emailed to the billing
contact address on file at the time of issue. If you need a copy re-sent,
contact billing@northwind.example with the relevant invoice number.

## Invoice Corrections

If an invoice contains an error, the account admin must notify
billing@northwind.example within 10 business days of the invoice date. Verified
errors are resolved by issuing a credit note (see the Credit Note policy) or a
corrected invoice, depending on the nature of the error.

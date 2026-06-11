# Credit Note Policy

## What Is a Credit Note?

A credit note is a document issued by Northwind that reduces the amount owed
by a customer, or provides a balance that can be applied to future invoices.
Credit notes are the standard mechanism for resolving billing errors, disputed
amounts, and other adjustments that do not qualify for a direct refund.

## When Credit Notes Are Issued

**Credit notes are issued for billing errors.** Common scenarios include:

- An invoice was generated for the wrong amount due to a pricing configuration
  error.
- A customer was charged for a feature or seat they did not use.
- A prorated charge was calculated incorrectly.
- An adjustment is owed following a successful dispute resolution.

Credit notes are not issued for voluntary downgrades, cancellations, or charges
that are outside the 30-day refund window (unless a billing error is confirmed).

## Expiration

**Credit notes expire 12 months from the date of issue.** Any unused credit
note balance that has not been applied to an invoice by the expiration date is
forfeited. Northwind will send a reminder email 30 days before a credit note
is due to expire.

## Applying Credit Notes

Credit notes are applied automatically to the next invoice that falls due after
the credit note is issued. Partial application is possible if the credit note
balance exceeds the invoice amount. To request that a credit note be applied
to a specific invoice, contact billing@northwind.example with the credit note
reference and the invoice number in format `INV-YYYY-NNNN`.

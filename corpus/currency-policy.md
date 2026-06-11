# Currency Policy

## Default Billing Currency

The **default billing currency for all Northwind accounts is USD** (US dollars).
All published subscription prices — Starter at $29/mo, Growth at $99/mo, and
Scale at $299/mo — are denominated in USD.

## Available Currencies

In addition to USD, Northwind supports billing in **EUR** (euros) and
**GBP** (British pounds sterling). Customers who wish to be billed in EUR or
GBP should contact billing@northwind.example before their next invoice date to
request a currency change.

Currency selection applies at the account level and affects all invoices going
forward. Northwind does not support mid-cycle currency changes; the new
currency takes effect starting with the next invoice.

## Foreign Exchange Rate Lock

When an invoice is denominated in EUR or GBP, the **FX rate is locked at the
invoice date**. The exchange rate applied is sourced from Northwind's banking
partner at the time the invoice is generated, and that rate is fixed for the
life of that invoice. Fluctuations in the exchange rate after the invoice date
do not change the amount owed.

The locked rate and the equivalent USD amount are disclosed as a footnote on
each non-USD invoice for transparency.

## Currency Limitations

- Mixing currencies within a single account is not supported.
- Refunds and credit notes are always issued in the same currency as the
  original charge.
- ACH bank transfers are available for USD accounts only.

For currency-related questions, contact billing@northwind.example.

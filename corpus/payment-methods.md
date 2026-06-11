# Payment Methods

## Accepted Payment Methods

Northwind accepts the following payment methods:

- **Visa** (credit and debit)
- **Mastercard** (credit and debit)
- **American Express (Amex)**
- **ACH bank transfer** (US bank accounts only)

Payment details are stored securely within Northwind's PCI-DSS-compliant payment
infrastructure. Card numbers are tokenized and never stored in plain text on
Northwind systems.

## Unsupported Payment Methods

Northwind **does not accept cryptocurrency** in any form, including Bitcoin,
Ethereum, stablecoins, or any other digital asset. Invoices cannot be settled
with cryptocurrency payments.

Northwind also does not currently accept PayPal, wire transfers, or cheques
for standard subscription accounts. Enterprise customers on annual contracts
may request purchase order billing — see the Enterprise Billing policy.

## Failed Payment Retry Logic

When a card payment fails, Northwind automatically retries the charge
**3 times over 5 days**. The retry schedule is approximately:

- Retry 1: 1 day after the initial failure
- Retry 2: 3 days after the initial failure
- Retry 3: 5 days after the initial failure

If all 3 retries fail, the account enters the dunning process (see the Failed
Payment policy). The account admin is notified by email after each failed
attempt.

## Updating Payment Details

To add or replace a payment method, the account admin navigates to **Billing >
Payment Methods** in the Northwind dashboard. Changes take effect on the next
invoice. For urgent payment updates, contact billing@northwind.example.

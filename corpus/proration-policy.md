# Proration Policy

Northwind uses proration to ensure customers pay only for the portion of the
billing cycle they actually use when changing subscription tiers mid-cycle.

## Mid-Cycle Upgrades

**Mid-cycle upgrades are prorated daily.** When an account admin upgrades to a
higher tier before the end of the current billing cycle, Northwind calculates
the number of days remaining in the cycle and charges the difference between
the old and new tier price for that fraction of the month. The prorated amount
appears as a separate line item on the same invoice or as an immediate charge,
depending on the account's billing settings.

For example, upgrading from Growth ($99/mo) to Scale ($299/mo) with 15 days
remaining in a 30-day cycle would produce a prorated upgrade charge of
approximately $100 (half the $200 monthly difference).

## Mid-Cycle Downgrades

**Downgrades take effect on the next billing cycle.** When an account admin
selects a lower tier, the current tier remains active through the end of the
current billing period. The lower-tier pricing applies starting on the next
invoice date. No credit or refund is issued for the remaining days at the
higher tier — use the Refund policy for billing errors rather than intentional
downgrades.

## Seat Changes

Seat additions and removals follow the same proration rules — see the Seat
Management policy for specifics.

## Questions

For questions about a prorated charge on your invoice, contact
billing@northwind.example with the invoice number in format `INV-YYYY-NNNN`.

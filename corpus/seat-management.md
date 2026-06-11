# Seat Management

## What Is a Seat?

A seat is a licensed user slot on a Northwind account. Each user who accesses
Northwind occupies one seat. The number of available seats is determined by
the subscription tier: Starter allows **3 seats**, Growth allows **10 seats**,
and Scale allows **unlimited seats**.

## Adding Seats Mid-Cycle

**Seats added mid-cycle are prorated daily.** When an admin provisions a new
seat partway through a billing cycle, Northwind calculates the number of days
remaining in the cycle and charges the per-seat daily rate for those days. The
prorated charge appears as a line item on the current or next invoice, depending
on account billing settings.

## Removing Seats

**Seat removals take effect on the next billing cycle.** Removing a seat does
not reduce the current month's invoice. The seat remains provisioned and the
user retains access through the end of the current billing period. The reduced
seat count and corresponding lower charge apply starting from the next invoice
date.

## Seat Management Permissions

**Seat management is admin-only.** Only users with the Admin role on a Northwind
account can add or remove seats, invite new users, or deactivate existing users.
Regular users and billing contacts do not have permission to modify seat counts.

## Seat Limits and Upgrades

If an account reaches its tier seat limit, the admin is prompted to upgrade to
the next tier before a new user can be invited. There are no automatic overage
charges. For questions about seat limits or tier upgrades, contact
billing@northwind.example.

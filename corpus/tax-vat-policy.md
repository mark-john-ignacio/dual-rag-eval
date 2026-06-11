# Tax and VAT Policy

## United States — Sales Tax

Northwind charges **US sales tax by ship-to state**. Tax applicability and rates
vary by state and are determined by the billing address on the account. States
that impose a software-as-a-service tax will see the applicable rate added to
their invoice automatically. Northwind updates its tax rate tables quarterly to
reflect legislative changes.

Tax-exempt US customers must submit a valid exemption certificate to
billing@northwind.example before their next invoice date. Approved exemptions
are applied prospectively; retroactive tax refunds for unclaimed exemptions
are not issued after 60 days.

## European Union — VAT

For EU customers, Northwind applies the standard VAT rate of the customer's
member state. However, **EU VAT uses the reverse-charge mechanism when a valid
VAT ID is provided.** Business customers with a registered VAT ID should enter
it in the Billing section of the dashboard. When a valid VAT ID is on file,
Northwind issues invoices with €0 VAT and the notation "Reverse charge — VAT
to be accounted for by the customer."

Without a valid VAT ID, the applicable local VAT rate is added to the invoice.
It is the customer's responsibility to ensure their VAT ID is current and
correctly entered.

## Other Regions

Customers outside the US and EU may be subject to applicable local taxes.
Northwind will notify affected customers via email if a new tax obligation
applies to their region. All questions about tax treatment should be directed
to billing@northwind.example.

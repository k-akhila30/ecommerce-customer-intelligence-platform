# Data notes

## Source and license

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
DOI: 10.24432/C5CG6D. License: Creative Commons Attribution 4.0
International (CC BY 4.0) — sharing and adaptation allowed with credit.

Download: `https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`
(two Excel sheets, "Year 2009-2010" and "Year 2010-2011").
Raw files land in `data/raw/` via `scripts/download_data.py` /
the pipeline and are git-ignored; they are never committed.

## Contents

All invoice lines of a UK-based, registered non-store online retailer
(mainly unique all-occasion gift-ware; many customers are wholesalers),
1 Dec 2009 – 9 Dec 2011. Fields: invoice, stock code, description,
quantity, invoice date, unit price (GBP), customer id, country.

## Cleaning (src/customer_intelligence/data.py)

1. Concatenate both yearly sheets (1,067,371 lines).
2. Keep rows with a customer id — anonymous lines cannot be attributed
   to a customer (this is the largest exclusion).
3. Drop exact duplicate lines.
4. Drop non-product stock codes (POST, DOT, M, AMAZONFEE, BANK CHARGES,
   etc. — postage, fees, manual adjustments).
5. Require unit price > 0.
6. Flag cancellations (invoice id starting with `C`) as `is_cancelled`;
   they are excluded from revenue/purchase features but used for the
   return-rate feature.

Result: 794,179 cleaned lines; 776,589 purchase lines across 36,604
orders and 5,852 customers.

## Caveats

- December 2011 ends on the 9th (partial month in monthly charts).
- Customer-level revenue excludes anonymous transactions, so it
  understates total store revenue.
- Wholesale-heavy baskets (mean order value £466) — do not read these
  as typical consumer e-commerce values.
- Customer ids in the committed sample file are SHA-256 hashed
  (first 12 hex chars); no raw customer ids are published in aggregates.

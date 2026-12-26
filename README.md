# Generator commitment and dispatch in ERCOT

This is a simplified version of the dispatch model I use in my dissertation. I use ridge regression to estimate how much natural gas capacity is online each hour, then solve for least-cost dispatch using HiGHS.

I included five weeks of hourly ERCOT data from July and August 2018. I fit the model on the first four weeks and use the last week to see how much dispatch costs change when I use estimated rather than observed commitment.

For this example, I split ERCOT into two regions (the Coast weather zone and the rest of ERCOT) and used illustrative offer prices and a hypothetical transmission limit.

```sh
python -m pip install -r requirements.txt
python example.py
python -m pytest
```

Data from ERCOT’s [SCED disclosures](https://www.ercot.com/mp/data-products/data-product-details?id=NP3-965-ER) and [hourly load archives](https://www.ercot.com/gridinfo/load/load_hist).

# Assumptions of the synthetic world

Every number below is a choice of the simulation, set in `configs/world.yaml`.

1. Take probability of an add-on is a logistic function of the log of a price index. For the
   damage waiver and liability the index is the add-on price divided by the daily base rate, so
   the same ratio gives the same take rate. For the fuel plan it is the price divided by the value
   of a full tank, and for roadside assistance and the child seat it is the price itself. The
   ratio rule therefore holds for two add-ons and fails for three.
2. Leisure customers are more price sensitive than business customers. The segment is not
   observed; lead time, day of week, rental length and a corporate code hint at it.
3. Stores differ in taste and price sensitivity; half of that difference is shared by the region.
4. The base rate follows a market index (the BLS CPI for car and truck rental, rebased to January
   2023) and steps up by 12% and 25% when forecast utilisation
   passes 70% and 85%.
5. Busy days bring customers more willing to buy add-ons. This makes a naive regression of take
   rate on price biased.
6. The customer may abandon at the add-on screen; the chance rises with the add-on total relative
   to the base rate.
7. A six-week demand shock in spring 2024 raises demand by 50% and willingness to pay; nothing in
   the observed data announces it.
8. Damage claims follow a Poisson count per rental day by car class, season and region, with
   gamma-distributed cost proportional to the value of the car.
9. Daily demand follows the shape of TSA checkpoint counts, each year scaled to mean one; the
   level per store is synthetic. On a day with at least 0.5 in of rain or 1 in of snow at the
   region's airport, demand drops to 85%. Each of the 12 regions is tied to one airport station.
10. The refuelling value uses the weekly US regular gasoline price.
11. Abandonment depends on the add-on prices relative to the base rate and on nothing else. Given
    that index the lost offers are missing at random, which is why weighting by the abandonment
    model recovers them. Had abandonment also depended on unobserved taste for cover, no method
    using these data could tell, and only bounds would be honest.
12. The universe the estimates are carried to has 60% of offers at airports and 40% downtown; the
    sample has about 95% at airports. The universe share stands in for a public total (airport
    passengers against neighbourhood rentals) and is a choice, not a measurement.
13. Whether a customer buys the damage waiver does not change the chance of a claim: no adverse
    selection and no moral hazard. A real book of rentals would need to test this before pricing
    the waiver off claim costs.
14. The base rate contributes 30% of its value after fleet and staff costs; add-on revenue is
    counted in full, less the claims the waiver covers. Prices may move between 80% and 130% of
    today's, at most 10% per change.

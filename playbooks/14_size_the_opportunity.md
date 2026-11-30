# Stage 14: Size the opportunity

Goal: put numbers on a market, a competitive position and an investment, as ranges, so the decision in Stage 13 rests on how big, how sure and what it hangs on.
Inputs: the framing (Stage 11), market and internal data, the people who own each assumption

1. How big is it?
   Measure: a build-up from drivers (buyers x reachable share x purchases x price), each with a low, likely and high value
   Rule: check it against an estimate reached another way; if the two disagree, find what one counts and the other doesn't
   Recipe: market_size_range
2. Is the money comparable across years and places?
   Recipe: nominal_to_real
3. Did we grow, or did the market?
   Measure: the change split into a market effect and a share effect, per segment before the total
   Recipe: share_growth_decomposition
4. Was the change price, volume or mix?
   Rule: never read a higher average price as pricing power before this split
   Recipe: price_volume_mix, mix_rate_decomposition
5. Where is the growth: which segments are large, growing and winnable?
   Measure: per segment: size, growth, our share, the leader's share, margin
   Rule: a large, growing segment still needs a stated reason we'd win there (Stage 12, question 3c)
   Recipe: none
6. What is the investment worth, and how often does it lose?
   Measure: value on likely numbers, the range, the chance of a loss, the payback year
   Rule: years of one initiative share their luck; never simulate them as independent
   Recipe: business_case_range
7. Which assumption does the answer hang on?
   Measure: the swing in the result as each assumption moves through its range
   Rule: research the top 3; say out loud that the rest don't matter
   Recipe: sensitivity_tornado
8. What would the forecast have said last time?
   Measure: the same method applied to a past period, against what happened
   Rule: a sizing method that has never been checked against an outcome is an opinion with decimals
   Recipe: forecast_backtest, goal_from_forecast

Output: one page of numbers: the size as a range, where the growth is, the value of acting, and the 3 assumptions that could change the answer
Gate: no single-point estimate leaves this stage without its range

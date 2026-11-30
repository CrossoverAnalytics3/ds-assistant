# Second look: both cases through the strategy track

I had two finished cases and a set of ideas from decision theory and the philosophy of science: independence errors, ergodicity, falsification, stocks and flows, strategic interaction. So I ran the cases against the ideas to see what broke.

Two things broke in a recommendation I'd already published. Fixing them added 6 recipes and 4 playbooks (stages 10 to 13).

## What the review changed

| Idea | Where it hit | What changed |
|---|---|---|
| Probabilities multiplied or added as if independent (the Sally Clark error) | INN Hotels: "overbook by the expected number of cancellations" | Backtest on 550 arrival dates; new recipe `clumped_outcome_simulation`; new notebook section; deck slides 2, 19 and 20 reworded |
| A score trained to rank isn't a rate you can add up | Same recommendation | The notebook now adds leaf cancellation rates; the model's own score overstated cancellations by 25% |
| Ergodicity: the average across many players differs from one player's path | `business_impact`, `value_capture`, `threshold_from_cost` all sum probability x value and never said when that's safe | New recipe `ensemble_vs_time_average`; a precheck on each card; Stage 5 question 11b; a Scope line in the case template |
| A dashboard metric is a stand-in for something nobody measures directly | Cookie Cats: is day-1 retention a fair stand-in for day-7? | New recipe `proxy_metric_validation`; section C5 |
| Stocks, flows and delays | Online Retail: did April's customers leave or pause? | New recipes `growth_accounting` (with SQL) and `response_lag`; section B7 |
| Define terms, state assumptions, say what would prove you wrong | The case template had a decision contract and nowhere to write assumptions | A definitions-and-assumptions table and a "what would change the decision" line |
| Audit the data, then the model, then the motive | Nothing in the library reviewed someone else's claim | Stage 10 playbook, routing to recipes from every other stage |
| Nominal vs real money | Online Retail compares revenue across 2 years in raw pounds | New recipe `nominal_to_real`. Not applied to the case: I had no UK price index to hand, so this one is flagged and open |

## INN Hotels

### The audit (Stage 10) of my own recommendation

The claim: "On a given night, the expected number of cancellations is the sum of the predicted probabilities. Overbook slightly below that."

**Question 9, were things added as if independent?** Yes, and the notebook had already shown they aren't: 37% of rooms sit in group bookings and 96% of groups share one outcome. I'd used that fact to fix the train/test split and then ignored it in the recommendation.

The backtest, on every arrival date in the data:

| Plan (built to fall short on 5% of nights) | All 550 dates | July to December 2018 |
|---|---|---|
| Bookings decide alone | short on 18.4% | short on 11.4% |
| Rooms of a group decide together | short on 10.5% | short on 4.9% |

The group-aware plan costs about 2 rooms a night (27.9 cancellations planned on, against 29.9) and keeps its promise in a steady period.

**Question 7, what turns the data into the claim?** A tree trained with balanced class weights. That's right for finding cancellations and wrong for counting them: its probabilities sum to 14,831 against 11,885 real cancellations.

**What neither fix covers.** From September 2017 to January 2018, cancellations ran at 18% to 68% of the expected count. On 2 October 2017 the model expected 106 cancellations from 154 bookings and 12 came, which would have left an overbooked hotel 90 rooms short. A shared cause that moves a whole month sits outside any booking-level model. The defense is a tripwire (Stage 13, question 6): pause overbooking when a month's cancellations run well under plan.

### Who reacts to a deposit policy (Stage 12)

Everything in this section is reasoning. The data shows how guests behaved under the old rules and can't show how they'd behave under new ones.

- **Guests.** Bookings made 151+ days ahead at over 100 euros (arriving January to November) cancel 98% of the time. My guess at why: free cancellation lets a guest hold a room at no cost while they keep shopping. A deposit takes that away, and some of those guests won't book at all. So the deposit's effect on cancellations says little about its effect on revenue.
- **The team being measured.** If reservations is judged on cancellation rate, the cheapest way to hit the number is to turn long-lead bookings away. The goal needs revenue per available room as a guardrail.
- **Competitors and booking sites.** 64% of bookings come through the Online channel, where a guest sees this hotel's terms next to others'. If rivals keep free cancellation, a deposit may move bookings to them. I can't size that from this data.

What follows: test the deposit on a random share of long-lead bookings before rolling it out, with realized revenue per room-night as the primary metric and booking volume as a guardrail. The original recommendation skipped the test.

### Sizing each decision (Stage 13)

- **Reminders and re-confirmation requests** are thousands of small, reversible decisions. Expected value is the right guide and the model's score is enough.
- **Overbooking** is a count decision with clumped risk and an uneven cost (a walked guest against an empty room; the hotel has to price both). It gets the group-aware plan and the tripwire.
- **A deposit policy** can be undone, so test it and decide on the result.

## Product case

### Cookie Cats

- **The proxy check (C5).** Day-1 retention predicts day-7 retention player by player: 32.8% against 7.2%. In the experiment it moved -1.3% (p = 0.074) while day-7 moved -4.3% (p = 0.002). A team judging on the faster metric could have called it flat and shipped a change that loses players.
- **Will the metric survive becoming a goal (Stage 12, question 4)?** A team rewarded on day-7 retention can buy it with a day-7 reward or a push notification that brings players back once. Rounds played and a later retention point belong next to it as guardrails.
- **Both framings (Stage 13, question 5).** "18.2% still playing against 19.0%" and "81.8% gone against 81.0%" describe the same result. The call (keep the gate at level 30) holds either way, because it rests on the interval sitting wholly below zero.
- **Scope.** The gate setting is cheap to change back. That's a small reversible bet, so deciding on the experiment's expected effect is fine.

### Online Retail

- **Flows (B7).** A typical month keeps 38% of last month's customers, and 47% of active customers are back after a gap. So a monthly "churned" count overstates loss in this business. April 2011 had the lowest retention of any full month (30.9%), and April's skippers came back a little faster than the year before (33.0% ordered in May, against 28.0%).
- **The tempting first answer was wrong.** The naive count pointed at a collapse in new customers, which was an artifact of where the log starts (B6). Stage 11 now asks for a written guess before the data is opened, so a first belief like that is on the record when the charts arrive.
- **Open item.** Revenue across 2010 and 2011 is compared in raw pounds.

## Limits of this review

- **The strategy playbooks aren't tested the way recipes are.** A recipe has a known answer on synthetic data. A list of questions doesn't. The evidence for stages 10 to 13 is this review: 2 cases, 1 reviewer, who also wrote the cases.
- **The reaction maps are untested guesses**, labeled as such above.
- **The ideas reached me through lecture summaries, and the summaries had errors.** One slide's Simpson's paradox chart contradicted its own title, a power-law curve was drawn the wrong way up, and a detection-accuracy figure of 85% turned out to come from one lab study that a later replication didn't match. Each idea was checked against arithmetic, the original source or the case data before it became a card.

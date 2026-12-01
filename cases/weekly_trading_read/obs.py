OBS = {
"summary": """## The read in four lines

1. **NBV was $324M last week, up 4.1% on last year, down from +9.7% the week before.**
2. **About 5.8 points of the slowdown is a US app checkout failure since Thursday's release**, about $17.9M of NBV over 4 days. Act today: fix or roll back.
3. **About 3.3 points is last year's comparison week**: autumn school holidays in Germany, France and Spain fell 2 weeks earlier this year. Nothing to fix; tell finance.
4. **Extra paid-search spend added about 3.0 points** ($9.2M of NBV for $1.1M more spend), about break-even after cost. Keep it only if the real take rate clears 12.1%.

Underlying demand held: what's left after those three is +0.5 points.""",

"table": """**Observations:**
- The headline: NBV $324M, **+4.1% on last year, 5.6 points slower than the week before**.
- Rest of world hotels slowed most (from +3.5% to −5.8%), then US hotels (−3.3 points), then vacation rentals (−2.0).
- Visits grew faster (+7.5%) while **conversion fell** (−0.46 points on last year): more people came and fewer booked.
- Paid-search spend jumped (+26.8% on last year, 20.2 points faster than the week before). Booking value and cancellations barely moved.
- So the questions are: is the drop real, where is the conversion loss, why is rest of world down, and did the spend pay?""",

"real": """**Observations:**
- Every day has its full 96 rows, so no feed is missing.
- Total NBV sits about 3 to 4 robust z below its own normal **from Thursday 22 Oct on** (2.8 on the Saturday), and normal Monday to Wednesday.
- Split by segment and platform, **only the app moves, and only from Thursday**: US hotels app at −8 to −10, vacation rentals app at −5 to −8. Every web line and the rest-of-world app are normal.
- The drop is real, it started on a specific day, and it lives in the app. Rest of world shows no daily anomaly, so its weak growth comes from the comparison, not from this week.""",

"compare": """**Observations:**
- Total growth ran at about 9% to 10% for 9 weeks (13% in the week of 5 Oct, see rest of world below), then fell to 4.1%.
- **US hotels** ran 9.4% to 11.3% and fell to 6.9%.
- **Rest of world hotels** ran about 3% to 4%, except a spike to 13.7% two weeks ago, then −5.8% last week. A spike followed by a drop in the same segment is the signature of a calendar shift.
- **Vacation rentals** held 22% to 24% and dipped to 21.3%.""",

"tree": """**Observations:**
- The week before, growth came from visits (+6.4%) and booking value (+3.1%), with conversion flat.
- Last week **conversion swung to −6.7% on last year** and took $22.1M off the YoY change. Visits grew faster (+7.5%), adding $23.0M.
- Booking value and the kept share (after cancellations) didn't change the story.
- So the slowdown is a conversion problem, and visits got slightly better.""",

"split": """**Observations:**
- The YoY gap shrank by $16.6M week on week.
- **By platform, the app accounts for 98% of it.** Web barely moved.
- By market, the US accounts for 39%, then Germany (25%), France (20%) and Spain (17%). The UK and Australia don't appear.
- By channel, paid search went the other way (+$5.6M); every other channel fell.
- The biggest single cell is **US app (−$11.2M)**, then the 3 European markets on both platforms. Two separate stories: something in the US app, something in Germany, France and Spain that hits app and web alike.""",

"app": """**Observations:**
- US app conversion ran at about 7.8% to 8.2% and dropped to **about 5.5% on Thursday 22 Oct**, the release day, and stayed there. Web held at about 5.8%.
- App visits didn't fall (about 666K a day after, 613K before), so shoppers kept coming and stopped completing.
- The before-and-after check ranks Thursday's change first among 23 possible split dates.
- Ledger: **a checkout broken in the release is the leading explanation at 89%**, broken tracking 8%. Bookings are counted in the booking system, which argues against tracking.
- The next test is payment-failure logs since release. It's worth asking for before the fix, so the team confirms the cause along with the symptom.""",

"row": """**Observations:**
- Last year's comparison week ($116.5M) sits well above the weeks around it ($104.8M to $110.0M). Every day of it ran about 2 robust z above its own normal.
- This year, the high week came 2 weeks earlier ($123.3M in the week of 5 Oct), and last week ($109.7M) looks ordinary.
- Germany, France and Spain are down 11% to 13% on last year, and **up 2.0% to 3.5% against last year's neighbouring weeks**. The UK and Australia show the same growth either way.
- **This is a base effect**, consistent with school holidays that moved. Rest of world demand is growing at its usual low single digits. (Holiday calendars would confirm it; the data shows the pattern, not the reason.)""",

"sem": """**Observations:**
- On US web, conversion fell by about 0.19 points week on week. **Nearly all of it is mix (−0.16 points)**: paid search went from 25.1% of visits to 31.2%, and paid search books below other channels. Rates within each channel barely moved (−0.03).
- So the conversion drop on web is the paid traffic, not a page problem.
- The extra spend (about $1.1M) brought about $9.2M of extra NBV, about $8.28 per extra dollar.
- At an assumed 13% take rate that's about $1.20M of revenue for $1.11M of spend. **Break-even needs a take rate of 12.1%.** Close enough that the real take rate and a holdout test decide it.
- The gain is measured against the prior 3 weeks, so part of it may be bookings that would have come through other channels anyway.""",

"size": """**Observations:**
- From +9.7% the week before to +4.1% last week:
  - **US app checkout:** −5.8 points (about $17.9M of NBV in 4 days).
  - **Last year's holiday week in Germany, France and Spain:** −3.3 points (about $10.2M).
  - **Extra paid-search bookings:** +3.0 points (about $9.2M).
  - **Everything else:** +0.5 points.
- The named causes leave very little unexplained, so the read doesn't need a "general softness" story.""",

"route": """| Finding | Call | Owner | Size | By when |
|---|---|---|---|---|
| US app checkout failing since Thursday's release | **Act:** roll back or hotfix; confirm with payment-failure logs | App product team | about $17.9M of NBV over 4 days | Today |
| Last year's school-holiday week in Germany, France and Spain | **Account for it:** note it in the read; it reverses when this year's comparison weeks line up | Finance (reforecast) | about $10.2M, 3.3 points | This week's reforecast |
| Paid-search step-up | **Decide with a test:** keep it if the real take rate clears 12.1%; check with a geo holdout | Performance marketing | +$9.2M of NBV for +$1.1M of spend | Next week |
| Everything else | **Let it go:** +0.5 points, inside normal weekly noise | none | none | none |

What leadership hears in 10 seconds: *"Growth slowed to 4% because the app broke on Thursday and last year's comparison week had school holidays. Product is fixing the app today; the holiday effect needs no action; paid search is about break-even and we're testing it."*""",

"limits": """- **The data is synthetic.** It shows the method, and says nothing about any real company.
- **Sizes are estimates against a baseline.** The app loss uses each channel's app conversion from the prior 3 weeks on the same weekdays. The base effect uses last year's neighbouring weeks. A different baseline moves each number by a little.
- **The holiday explanation is inferred** from a spike that moved 2 weeks; a holiday calendar would confirm it.
- **Paid search incrementality isn't proven.** Some extra bookings may have come through other channels anyway. A geo holdout would settle it.
- **The 13% take rate is an assumption.** The break-even rate (12.1%) is the number to compare with the real one.
- **The ledger's likelihoods are judgments**, written down so they can be disputed.""",

"key": """| Planted | Found? | Where |
|---|---|---|
| US app checkout broken from the Thursday release | Yes, from the day it started, sized at about $17.9M | Steps 1, 4, 5a, 6 |
| US paid-search spend up about 40%, lower-intent visits | Yes, as a mix effect on conversion and a break-even spend question | Steps 3, 4, 5c, 6 |
| Last year's comparison week had school holidays in Germany, France and Spain | Yes, as a base effect, with this year's holiday week visible 2 weeks earlier | Steps 2, 5b, 6 |
| Vacation rentals growing about 23% | Yes, and the read didn't chase it: its dip last week came from the US app problem (the VR app line is the only other anomaly) | Steps 1, 2 |

The read found all four. It also caught a detail the plan didn't state: the app checkout problem hit US vacation rentals too, so a VR team looking only at its own number would have chased a slowdown it didn't cause.""",
}

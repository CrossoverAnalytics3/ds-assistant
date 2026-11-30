# Role map: product analytics data scientist

What senior product analytics postings ask for, where this repo covers it, the evidence, and what's still missing. The left column paraphrases a typical posting.

## The work

| The role asks you to | Where it lives here | Evidence in a case | Still missing |
|---|---|---|---|
| Define success and set goals; forecast and monitor key metrics | Stage 6 (metric spec, north star, guardrails, `goal_from_forecast`), Stage 9 (`metric_anomaly_flag`) | Product case A2 to A5: a metric tree that multiplies out exactly; a Q4 2011 baseline of 3.06M against an actual of 3.08M | A live dashboard. The spec and SQL exist; nothing refreshes |
| Understand the product's ecosystem | Stage 11 question 4 (stocks, flows, delays), `growth_accounting`, `response_lag`, Stage 12 (who reacts) | Product case B7: 47% of a month's active customers are back after a gap, so "churn" means something different in this business | A two-sided or networked product. Both cases have one kind of user |
| Develop hypotheses and test them with a range of methods | Stage 11 (three explanations before any test), Stages 3, 7 and 8 | Product case Part B: calendar, mix, input and segment explanations each tested; the tempting one (new customers collapsed) ruled out | A Stage 8 method on real data. Diff-in-diff, synthetic control and matching are tested on synthetic data only |
| Run and read experiments | Stage 7 (power, CUPED, sequential looks, ratio metrics, cluster designs, scorecard with guardrails) | Cookie Cats: 7-day retention -4.3% (95% CI -7.0% to -1.6%), sample ratio check, decision "don't ship" | A test with pre-period data (for CUPED) or daily data (for novelty) |
| Find and size levers; shape the roadmap | Stage 9 (`metric_tree_decomposition`, `metric_drop_drilldown`), Stage 13 (size of the bet, good enough, tripwire) | April 2011: customers 38% of the drop, orders per customer 19%, order value 43% | A roadmap. The cases end at recommendations |
| Work with large, complex data | SQL versions of the core product metrics, tested against the Python | 1.07M order lines; 90k players; 36k bookings | Warehouse scale. Everything here fits in memory |
| Inform and influence product and investment decisions | Stage 12 (reaction map, commitments before the readout), Stage 13 (decision memo: recommendation first, what we don't know, the tripwire), Stage 10 (audit your own memo first) | `cases/strategy_review.md`: an audit that reversed part of a published recommendation; the INN Hotels deck (20 slides) | Evidence of influence. A repo can show the memo and can't show the meeting |
| Tell the story with structure and clarity | Every card's "Report as" line; the deck pattern (one script produces every number and chart) | INN Hotels deck; product case summary table | A product-case deck |

## Working with AI

| The role asks for | Where it lives here | Evidence | Still missing |
|---|---|---|---|
| AI tools that change the workflow, with measured impact | The design of the whole library: the model fills arguments into tested code and never writes the method | 106 recipes, 129 tests; two cases where running the library on real data found its bugs | A measurement. No timing or error-rate comparison of work with and without the library |
| Responsible practice: risk, bias, quality and accuracy review | `segment_performance` (who the model fails), `leakage_scan`, locked test evaluation; the text recipes verify every citation and guard generated SQL; Stage 10 for claims | INN Hotels: the model catches 17% of Corporate cancellations, reported as a limit. The source material for the strategy track was itself AI-summarized, and errors in it were caught before use | The live loop. The Claude adapter is tested offline only |
| Ongoing skill development: prompt and context design, agent orchestration | Recipe cards as context (the card is the prompt's ground truth); playbooks as the routing layer | The card format and checker in `dsa/library.py` | The app loop that drives it is designed and unbuilt |

## How to use this before an interview

1. Pick the row the question falls in.
2. Open the case evidence and reread the numbers.
3. Say what's missing before the interviewer finds it.

# Data science assistant: 115 tested recipes and the playbooks that route to them

LLMs write analysis code fast, and get the method wrong quietly: a test set used twice, a split that leaks, a p-value with no effect size. This project takes the other route. Each technique is a **recipe card** with tested code, each stage of an analysis is a **playbook** that says which question comes next and which recipe answers it, and the LLM's job shrinks to filling in a recipe's arguments.

**Status:** the library and the loop that drives it with an LLM are built and tested offline. Any model can drive it: Claude, an OpenAI-style company gateway, a command-line client, or a chat window by copy and paste. Coding agents use it as command-line tools. None of these routes has been run against a live model in this repo yet; `dsa.evaluate` is how you'd check one.

## What's here

- **115 recipes in three tracks.** Two are analytical: modeling (stages 1 to 5: context, EDA, hypothesis tests, build, validate) and product analytics (stages 6 to 9: metrics, experiments, causal inference without an experiment, diagnosing a metric movement).
- **The third is a strategy track** (stages 10 to 15): audit a claim, frame the problem, read the game, decide and commit, size the opportunity, tell it to an executive. These are the questions around the numbers: is the comparison fair, who reacts to the decision, how big is it as a range, what does the reader need in the first sentence.
- **162 tests.** Every recipe runs on synthetic data with a known answer. The SQL versions of the core product metrics run in SQLite and must match the Python.
- **Two real cases that each fixed the library, and a synthetic one with an answer key:**
  - [INN Hotels](cases/inn_hotels/README.md) (hotel cancellations, modeling track): found 2 bugs and 9 gaps. The headline finding: 37% of bookings are rooms of group bookings that cancel together, so a random train/test split overstates tree models.
  - [Product case](cases/product_case/README.md) (Online Retail II and Cookie Cats): a goal-setting recipe failed on real seasonal data and was rebuilt; the diagnosis of a 22% revenue drop showed a third of it was the calendar, and an apparent collapse in new customers was an artifact of the log's start date.
  - [Weekly trading read](cases/weekly_trading_read/README.md) (synthetic lodging business): net booking growth slowed 5.6 points in a week; the read checks it's real, splits it, holds rival explanations, and sizes 3 causes (a broken app checkout, a holiday that moved, a paid-search step-up) that leave 0.5 points unexplained. An answer key checks the read against what was planted.

```
playbooks/   the process: questions in order, the measure, the rule, the gate
recipes/     one card per technique
  eda/ tests/ prep/ models/ forecast/ validate/ text/ product/ audit/ strategy/ judgment/
cases/       inn_hotels/ and product_case/: full analyses, and the library run on real data
             strategy_review.md: both cases re-examined through stages 10 to 13
dsa/         loader and checker, runner (run.py), agent tools (tool.py), model adapters (llm.py), scoring (evaluate.py)
prompts/     the analyst rules every model gets
workstreams/ a template for describing a piece of work to the runner
tests/       every recipe exercised on data with a known answer
CATALOG.md   generated index of all recipes, by stage
```

## How to think with it

[`THINKING.md`](THINKING.md) is the routine that comes before any recipe: listen without judging, sort what you hear, ask questions that walk a conclusion back to what was seen, and keep rival hypotheses alive until the evidence separates them. The `hypothesis_ledger` recipe keeps the odds, and [`workstreams/conversation_read.md`](workstreams/conversation_read.md) captures a conversation in a form the runner can read.

## Driving it with any model

**A model behind an API** (an OpenAI-style gateway shown; `--provider claude`, `command` and `manual` also work):

```
export LLM_API_KEY=...            # if your gateway uses a bearer token
python -m dsa.run --provider openai --base-url https://your-gateway/v1 --model your-model \
    --question "Did attach really rise after the site change?" --data weeks=weekly.csv --context @workstreams/mine.md
```

The model plans, picks recipes and fills arguments as JSON. The library checks the arguments against the card, runs the recipe, logs the result under a run ID, and checks every number in the model's write-up against the log. Bad arguments go back to the model with the error, up to 2 retries. A precheck the model marks as not met skips the recipe. The report and full transcript land in `./runs`.

**A chat-only model:** `--provider manual` prints each prompt to paste into the chat and reads the reply back.

**A coding agent** (Devin and similar): see [`AGENTS.md`](AGENTS.md). The agent reasons; `python -m dsa.tool` lists, shows and runs recipes, and `check` verifies the numbers in its report.

**What carries over to another model, and what doesn't.** The method does: the recipes, the playbooks, the rules in `prompts/analyst_rules.md`, argument checking, the run log and the number check. Judgment depends on the model. A weaker model will pick the wrong recipe more often or miss a question worth asking. So measure it before trusting it:

```
python -m dsa.evaluate --provider openai --base-url ... --model ...   # 8 tasks with planted answers, 32 points
python -m dsa.evaluate --export tasks/ ; python -m dsa.evaluate --grade tasks/   # the same tasks for an agent
```

A script that answers every task correctly scores 32 of 32 in the tests, and one that invents a number or picks the wrong recipe loses the matching points.

**Data handling.** The runner sends the model column names, types, ranges and up to 5 example values per column; `--no-samples` sends names and types only. Run results go to the model in the explain step. Use a model your organization has approved for the data, and keep `runs/` out of version control.

## How the app uses it

For every question in a stage:

1. **Read** the playbook step: the question, the measure, the rule, the recipe.
2. **Match** the recipe card.
3. **Fill in** the blanks. The blanks are the entry function's parameters, and every one is listed under `inputs` on the card, so the LLM only fills arguments into code that's already tested.
4. **Check** the card's `prechecks` before running (split done, test untouched).
5. **Run** it in the sandbox and log the output with a run ID.
6. **Explain** it with the card's "Read it" and "Report as" sections.

```python
from dsa import load_library

lib = load_library()
lib.check()                          # [] means every card and playbook is consistent
fn = lib.load("threshold_from_cost") # the card's entry function
print(lib.signature("threshold_from_cost"))
# pick_threshold(y_val, p_val, cost_fn, cost_fp)
```

## What's in it

| Stage | Recipes | Covers |
|---|---|---|
| 1 Context | (case file) | decision, unit, costs, baseline policy; uses `power_sample_size` and `business_impact` |
| 2 EDA | 14 | overview, missing, duplicate groups, balance, domain rules, profiles, target links, correlation, leakage scan, time coverage, cohorts, RFM, tiered fees |
| 3 Tests | 11 | Welch t, paired t, two-proportion z, chi-square, ANOVA + Tukey, Mann-Whitney, assumptions, bootstrap CI, power, multiple testing, A/B readout with SRM |
| 4 Build | 36 | splits (plain or grouped), imputing, transforms, encoding, VIF, resampling; OLS, lasso/ridge, logistic odds with p-value elimination and a linearity check, pruned trees with rules, ensembles, tuning, stacking, Poisson, K-means, hierarchical, PCA, isolation forest, Kaplan-Meier, Cox, basket pairs; 3 forecasters; text baseline, LLM extraction, RAG, text-to-SQL |
| 5 Validate | 20 | metrics, cost or curve-based threshold, value captured, overfit gap, CV stability, business-unit error, calibration, lift and KS, permutation importance, segment fairness, cluster stability, drift (PSI), dummy baselines, locked test eval, money impact, forecast backtest, LLM eval; whether expected value is a safe guide (ensemble vs time average), and the spread of a count when outcomes arrive together |
| 6 Product metrics | 7 | DAU/WAU/MAU and stickiness, ordered funnels, day-N retention (all three with SQL), new vs returning with a fixed lookback, growth accounting (new, retained, resurrected, churned; with SQL), proxy metric validation, goals set against a year-over-year or simulated baseline |
| 7 Experiments | 8 | power for mean metrics, delta-method ratio metrics, CUPED, sequential boundaries, novelty check, segment effects with an interaction test, cluster-randomized readout, decision scorecard with guardrails |
| 8 Causal, no experiment | 3 | difference-in-differences with a pre-trend check, synthetic control with placebos, propensity matching with a balance check |
| 9 Diagnose a movement | 6 | anomaly flag against the same weekday, calendar adjustment, drill-down by segment, mix vs rate decomposition with a Simpson's check, metric tree contributions, response lag between a driver and the metric |
| 10 Audit a claim | 1 | three layers (data, model, motive) that route to recipes from every other stage; price adjustment for money compared across years |
| 11 Frame the problem | (questions) | open intake and stakeholder interviews, defined terms, an issue tree, a pre-answer, stocks and flows, extreme cases, three competing explanations, what would have to be true |
| 12 Read the game | (questions) | who reacts and how, whether waiting is the other side's best move, where a competitor's advantage comes from, metrics that survive becoming goals, commitments made before the readout |
| 13 Decide and commit | (questions) | size of the bet, values that don't share a scale, good enough, both framings, a tripwire, and a one-page memo: answer, findings, moves, cost, return as a range |
| 14 Size the opportunity | 5 | market size as a range with a second route to check it, market effect vs share effect, price-volume-mix, a business case with the chance of a loss, the assumptions the answer hangs on |
| 15 Tell it to an executive | (questions) | the answer in one sentence, situation and complication, 3 reasons, page titles that tell the story alone, the hardest questions answered first, who hears it before the meeting |
| 16 Hold rival hypotheses | 1 | the favorite, the antagonist, "nothing happened" and "something else" on one page; odds updated by each conversation and run; the next test chosen by how well it separates them |

Stage 1 routes a product question (a metric, a launch, an experiment, a metric that moved) to stages 6 to 9 instead of the modeling track.

### The strategy track

Stages 10 to 13 and 15 hold questions more than code; stage 14 holds the sizing recipes. They came from testing the library's own cases against a set of ideas from decision theory and the philosophy of science: ergodicity (Peters), independence errors (the Sally Clark case), falsification (Popper), stocks and flows (Meadows), model construction (Clement), strategic interaction (Dixit and Nalebuff) and the limits of expected-utility reasoning (Schwartz and Schuldenfrei). My route to those ideas was a set of lecture summaries, so each one was checked (against arithmetic, the original source or the case data) before it became a card.

The test changed published work. [`cases/strategy_review.md`](cases/strategy_review.md) has the details: the INN Hotels overbooking recommendation assumed bookings cancel independently and that the model's score adds up to a count, and neither held.

### Using it to train a new analyst

The playbooks are a written method, so they work as a training kit. One sequence that uses the cases here:

1. **Frame before data (Stage 11).** Hand over the one-line ask from the product case ("revenue fell 22% in April, why?") and nothing else. They write definitions, an issue tree, a guess and 3 explanations. Compare with Part B of the case.
2. **Audit a finished piece (Stage 10).** Give them the first INN Hotels overbooking recommendation and ask which of the 14 questions it fails. The answer is in [`cases/strategy_review.md`](cases/strategy_review.md).
3. **Size it as a range (Stage 14).** Any market they know, built from 4 drivers with low, likely and high values, then checked against a figure found another way.
4. **One page, answer first (Stages 13 and 15).** They write the memo for the Cookie Cats decision, then read only their page titles aloud. If the titles don't tell the story, the page isn't done.

Each step has something concrete to check their work against, which is the point of writing the method down.

[`ROLE_MAP.md`](ROLE_MAP.md) lines the library up against what a product analytics role asks for: where each ask is covered, the evidence, and what's still missing.

## Card format

```
---
id: threshold_from_cost          # matches the file name
title: Pick the threshold from business costs
stage: 5                         # its stage's playbook must reference it
category: validate               # matches the folder
use_when: ...
entry: pick_threshold            # function defined in the code block
inputs:                          # must equal the entry's parameters
  - y_val: true 0/1 labels on validation
returns: ...
prechecks: [...]
requires: [numpy, scikit-learn]
source: [ReneWind, INN Hotels]
---
## Read it
## Report as
## Common mistakes
## Code
(one python block; product metric cards also carry a ```sql block, tested against the Python)
```

`lib.check()` enforces all of that, and the test suite runs it.

## Where the source tags come from

The `source` field names the course project where each technique was first practiced (FoodHub, E-news Express, ReCell, INN Hotels, EasyVisa, ReneWind, Trade&Ahead and two text projects). The recipe code was written fresh from standard practice and tested here; it isn't copied from those notebooks. Cards tagged "general practice" cover techniques the course projects didn't reach but business work needs: forecasting, survival analysis, power analysis, calibration, drift, leakage checks, fairness by segment, and the whole product analytics track.

## Known limits

- `cox_ph`'s proportional-hazards check is an approximation. In 200 simulations it raised false alarms about 8% of the time at alpha 0.05 (nominal 5%) and caught a clear violation every time. lifelines wouldn't install in this environment, so there's no cross-check against it.
- `dsa/llm_claude.py` is tested offline against a fake client. It hasn't been run against the live API.
- `market_basket_pairs` does pairs only; 3+ item sets need an association-rules library.
- Thresholds on the cards (20% imbalance, |skew| over 1, PSI 0.25, silhouette guides) are conventions or example rules. Set your own in the case file.

## Run the tests

```
pip install -r requirements.txt
python -m pytest tests -q
python -m dsa.catalog   # after adding or editing a card
```

## Related projects

The course projects where these techniques were first practiced, each with its own write-up:

- [FoodHub](https://github.com/CrossoverAnalytics3/FoodHub-Analysis-Project): exploratory analysis of food delivery orders
- [E-news Express](https://github.com/CrossoverAnalytics3/ENews-Express-Business-Statistics): hypothesis tests on a landing page A/B test
- [ReCell](https://github.com/CrossoverAnalytics3/ReCell-Linear-Regression-Project): linear regression for used device prices
- [INN Hotels](https://github.com/CrossoverAnalytics3/INN-Hotels-Project-Supervised-Learning-Classification): cancellation prediction, with the 2026 revisit
- [EasyVisa](https://github.com/CrossoverAnalytics3/EasyVisa-Project-Ensemble-Techniques): ensemble classifiers for visa certification
- [Trade&Ahead](https://github.com/CrossoverAnalytics3/Trade-Ahead): clustering NYSE stocks
- [Document Q&A and text-to-SQL assistant](https://github.com/CrossoverAnalytics3/Langchain_Assistant): two of the text recipes as a small working app

## How this was built

With AI assistance (Claude Code); the commits are co-authored accordingly. The working rule throughout: no number goes in a write-up unless executed code produced it, and every recipe ships with a test.

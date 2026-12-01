# A thinking system: from what you hear to what you can defend

Most analysis goes wrong before any data is opened. Someone states a cause in a meeting, it becomes the question, and every chart after that gets read as support. This is the routine that keeps the question open long enough for the evidence to answer it.

The loop:

1. **Listen** without judging, and write down what was said.
2. **Sort** each statement: what someone saw, what they think it means, what they want.
3. **Ask** questions that walk a conclusion back to what was seen.
4. **Frame rivals**: the favorite, the strongest case against it, "nothing happened" and "something else".
5. **Test** whichever analysis separates them best.
6. **Update** the odds, and say how sure you are in words that match.
7. **Decide**, and write down what would reopen it.

The tools: [`workstreams/conversation_read.md`](workstreams/conversation_read.md) for steps 1 to 3, the Stage 16 playbook and the `hypothesis_ledger` recipe for steps 4 to 6, and the rest of the library for step 5.

## 1. Listen without judging

Everyone in the room is reporting from where they sit. A sales lead sees deals, a finance partner sees the ledger, a merchandiser sees the page. Each account is data about something: what they observed, what they're measured on, what worries them. Your first job is to collect those vantage points, before deciding who's right.

Three habits:

- **Their words first.** Write what they said before your reading of it. "Conversion is up since the new placement" is the record; "placement works" is already an interpretation.
- **The strongest version.** Before you question a view, write it the way its holder would on their best day. If you can't, you haven't understood it yet.
- **Feelings are information.** "This is a disaster" tells you about pressure and stakes. It isn't evidence about cause, and it doesn't need to be argued with.

## 2. Sort what you heard

Tag each line of the conversation read:

| Type | Example | What to do with it |
|---|---|---|
| Observation | "Orders dropped in the second half of the quarter" | Find the data behind it |
| Interpretation | "The site change confused shoppers" | Turn it into a hypothesis, with rivals |
| Opinion | "We should roll it back" | Park it until the cause is known |
| Ask | "Can you size the damage?" | That's the deliverable; confirm the decision it serves |
| Feeling | "Leadership is furious" | Note the stakes and the deadline |

Most meetings run on interpretations stated as observations. Sorting them is the single most useful thing you'll do.

**Walk down the ladder.** A conclusion sits on assumptions, which sit on a selection of what someone saw. (Chris Argyris called this the ladder of inference.) When someone states a conclusion, ask your way down: what did you see, which part of it stood out, and what did you take it to mean?

## 3. Ask questions that open

The aim is to understand what the other person sees, with the same rigor for every claim, whoever makes it.

**What they saw**
- "Walk me through what you noticed, and when."
- "Where does that number come from? Who pulls it?"
- "What did you see first?"

**The mechanism**
- "How do you picture X leading to Y?"
- "What would have to be true for that to work?"

**The size**
- "Compared with what: last year, another region, the plan?"
- "How often does a swing like this happen in a normal quarter?"
- "Is it everywhere, or in a few places?"

**The definitions**
- "When you say *active*, *conversion* or *churn*, what exactly gets counted?"
- "Did the definition or the data source change around then?"

**The rivals**
- "What else could produce the same pattern?"
- "Who sees this differently, and what might they be seeing?"
- "If you turned out to be wrong, what would you expect we'd find?"

**The decision**
- "What would you do differently if this is true? If it isn't?"
- "By when does it need deciding?"

**Rules for asking**
- **Ask about the claim, never the person.** "What did you see that made it look that way?" lands better than "why do you think that?"
- **Use neutral words.** "Did the redesign hurt it?" plants the redesign in every answer that follows. "What changed around that time?" doesn't.
- **Same rigor up and down.** The VP's theory and the analyst's get the same questions.
- **Your own idea gets the hardest questions.** Ask them out loud: "I might be wrong about this, so let me poke at my own view first."
- **Thank disagreement.** The person who pushes back is often the one who saw something you didn't.

## 4. Frame rival hypotheses

Every question gets at least 5 candidates on the page:

1. **Yours.**
2. **Each stakeholder's**, in their strongest form.
3. **The antagonist:** the best case against the favorite. If nobody in the room holds it, build it yourself, and argue it as if you believed it.
4. **Nothing real happened:** noise, measurement, calendar, a changed denominator, a mix shift.
5. **Something else:** what nobody has named yet. It keeps the odds honest.

For each, write a rough prior from base rates (how often has this kind of thing been the cause before?). The favorite starts no higher than 60%, and nothing starts at 0.

Then the most useful step: for each hypothesis, write 2 or 3 things you'd expect to see if it were true, and 1 thing that would embarrass it. Predictions that every hypothesis shares can't separate them, so they don't belong in the test plan.

## 5. Test what separates them

Pick the analysis whose result would move the odds most. The ledger scores candidate tests by expected information against today's odds.

Many rival pairs come up again and again, and the library has a recipe for each:

| Rival explanations | Recipe that separates them |
|---|---|
| Behavior changed / the base changed | `untied_numerator_check` |
| The launch did it / ordinary drift | `before_after_placebo`, then `diff_in_diff` or `synthetic_control` |
| This group is better / small sample | `pooled_group_rates` |
| Rates changed / the mix changed | `mix_rate_decomposition` |
| We grew / the market grew | `share_growth_decomposition` |
| Prices rose / the product mix shifted | `price_volume_mix` |
| A real drop / the calendar | `calendar_adjusted_change` |
| The metric means its name / it's a label | `proxy_metric_validation` |
| A safe bet / the average hides ruin | `ensemble_vs_time_average` |
| Independent outcomes / outcomes that arrive together | `clumped_outcome_simulation` |
| It causes it / they move together | an experiment (Stage 7), or Stage 8 when you can't run one |

## 6. Update the odds

After each conversation and each analysis, score the new item once per hypothesis: if this one were true, how likely would we be to see this? The ledger does the arithmetic. Two things it makes visible:

- **Evidence that fits everything moves nothing.** In the example below, the lead's account fits all 5 hypotheses about equally and barely moves the odds. Worth hearing for what they've seen, and weak as proof.
- **One contradiction outweighs several agreements.** A result that's very unlikely under the favorite does more work than any number of results that fit it.

Then say how sure you are in words that match the numbers:

| Ledger | Say |
|---|---|
| Leader under 60%, or ahead by under 20 points | "The evidence leans toward X; Y is still live" |
| Leader 60% to 80% | "The evidence favors X" |
| Leader over 80% and ahead by over 40 points | "The evidence strongly favors X" |

Always name the runner-up.

## 7. Decide, and stay open

- Write the single result that would flip the leader, and when it could arrive.
- Set a tripwire: the metric, the threshold and the date that would reopen the decision.
- Keep a short log of calls you made and how they turned out. Over a year, it tells you whether your 80% calls come true about 80% of the time.

## Worked example

A product lead says checkout conversion is up since a new page placement. The traffic report shows visits a week fell by half over the same weeks. Conversion counts subscription renewals processed at checkout, which don't need a visit. Five hypotheses, with priors:

| Hypothesis | Prior | After the conversation | After the traffic report | After the untied check |
|---|---|---|---|---|
| Placement lifted conversion (the lead's view) | 35% | 39% | 24% | 2% |
| Visits shrank; renewals held the numerator up | 25% | 26% | 47% | 81% |
| Visitor mix changed | 15% | 14% | 14% | 6% |
| Nothing real: noise or calendar | 15% | 13% | 8% | 8% |
| Something else | 10% | 9% | 7% | 4% |

What moved it:

- **The lead's statement** separates the hypotheses by a ratio of only 1.28 (scored 0.6 to 0.9, then discounted because it's one person's account), and the ledger flags it as barely separating. It nudged the lead's own view up 4 points.
- **The traffic report** separates them by a ratio of 3.
- **The untied check** (conversion of visits was flat; the whole rise came from renewals, which need no visit) separates them by a ratio of 18. One analysis that contradicted the favorite did most of the work.

Next test, by expected information: visits by traffic source (0.115 bits), then visitor mix (0.093). "Ask the lead for their favorite example" scores 0. A vivid story is equally likely under every hypothesis.

What the team hears: "The evidence strongly favors arithmetic over behavior: visits fell while renewals held up. The placement may still matter; these weeks can't show it. The next check is where the missing visits went."

And to the lead: "You were right that the number went up. Here's what's underneath it, and here's the test that would show your placement's effect cleanly."

## Feeding the tool

- **A conversation read** goes in as context: `python -m dsa.run --context @read.md --question "..." --data ...`
- **The ledger** runs like any recipe: `python -m dsa.tool run hypothesis_ledger --args @ledger.json`. Keep `ledger.json` beside the work and add to it after every conversation and every run.
- **The runner** asks every model to name rival hypotheses before it picks recipes, and puts them at the top of the report.

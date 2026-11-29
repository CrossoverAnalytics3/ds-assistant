# Stage 11: Frame the problem

Goal: turn a vague ask ("engagement is down", "should we build this?", "what should our goal be?") into a question that data can answer, with competing explanations on the table before any of them is tested.
Inputs: the ask, the person asking, an hour without a dashboard open

1. What did they see, in their words?
   Measure: an open account from the person asking ("walk me through what you noticed and when"), before you show data or offer a theory
   Rule: no leading questions; "did it drop after the redesign?" plants the redesign in every answer that follows
   Recipe: none
2. What exactly is the question?
   Measure: the ask rewritten with every term defined, each one finished as "by this I mean specifically ..."
   Rule: two people in the room define a term differently -> settle it now; it's cheaper than two analyses
   Recipe: none
3. What's my answer before looking?
   Measure: your best guess, written down with a rough number, and what result would prove it wrong
   Rule: skip this and every chart will look like it confirms what you came to believe afterwards
   Recipe: none
4. What does the system look like?
   Measure: the stocks (users, inventory, backlog), the flows that fill and drain them, the loops, and how long each takes to respond
   Rule: a change is judged only after its delay has passed
   Recipe: metric_tree_decomposition, growth_accounting, response_lag
5. What happens at the extremes?
   Measure: the outcome if the key input went to zero, or to everyone, or to ten times today
   Rule: an explanation that gives nonsense at the extremes is missing a piece
   Recipe: none
6. Where has something like this happened before?
   Measure: a closer, known case that sits halfway between this problem and one you understand (a past launch, another market, another product)
   Recipe: none
7. What are at least three explanations (or options)?
   Measure: a list made without judging, then one line each on what you'd see in the data if it were true
   Rule: one explanation only -> you have a belief, keep going
   Recipe: none
8. Which ones can today's data already rule out?
   Recipe: metric_drop_drilldown, mix_rate_decomposition
9. What's the cheapest test that separates the rest?
   Rule: can randomize -> Stage 7; can't -> Stage 8; a metric moved -> Stage 9
   Recipe: power_sample_size

Output: a one-page framing: the question, definitions, ranked explanations, the evidence that would separate them, and the first test
Gate: two competing explanations and your own pre-answer are written before the data is opened

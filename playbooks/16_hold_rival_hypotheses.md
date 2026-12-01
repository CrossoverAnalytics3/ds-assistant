# Stage 16: Hold rival hypotheses

Goal: keep every serious explanation alive, including the ones you don't like, until the evidence separates them. Use it from the first conversation to the final memo, alongside whichever stage you're in.
Inputs: conversation reads (THINKING.md), the question, any analyses already run

1. What explanations are on the table?
   Measure: one line each: yours, each stakeholder's, the strongest skeptic's, "nothing real happened (noise, measurement, calendar)", and "something else"
   Rule: fewer than 3 plus "something else" -> keep listening and asking
   Rule: write each one in the form its strongest supporter would sign
   Recipe: none
2. How likely does each look before the data?
   Measure: a rough prior per hypothesis, from base rates (how often has this kind of thing been the cause before?)
   Rule: no hypothesis starts at 0; the one you favor starts no higher than 60%
   Recipe: none
3. What would each one predict that the others don't?
   Measure: for each hypothesis, 2 or 3 things you'd expect to see if it were true, and 1 thing that would embarrass it
   Rule: a prediction every hypothesis shares can't separate them; drop it from the test plan
   Recipe: none
4. Which analysis separates them best?
   Measure: candidate tests scored by expected information against today's odds
   Recipe: hypothesis_ledger
5. Run it.
   Rule: the analysis comes from its stage's playbook; record the run ID
   Recipe: none
6. How did the result move the odds?
   Measure: each result and each new statement scored once per hypothesis (how likely is this if that were true?), with a reliability for sources you can't check
   Rule: score likelihoods before looking at which hypothesis they help
   Rule: the same fact repeated by two people counts once
   Recipe: hypothesis_ledger
7. Is the leader clear enough to act on?
   Rule: leader under 60%, or ahead by under 20 points -> say "the evidence leans", name the runner-up, and run the next best test
   Rule: leader over 80% and ahead by over 40 points -> act, and write down what would reopen the question
   Recipe: none
8. What would change our mind?
   Measure: the single result that would flip the leader, and how soon it could arrive
   Recipe: none

Output: the ledger (hypotheses, odds, the evidence that moved them, the next test), updated as the work goes
Gate: no recommendation goes out with only one hypothesis on the page

# Instructions for coding agents

You're working in a library of tested data science recipes. Your job is the reasoning: which question comes next, which recipe answers it, what the result means. The library does the computing and keeps the record.

## Setup

```
pip install -r requirements.txt
python -m pytest tests -q          # everything should pass before you start
```

## The loop

1. Read the question. If a definition, a date or the decision is missing, ask before computing.
   Then follow THINKING.md: write the rival hypotheses (Stage 16 playbook) before running anything, and keep a `hypothesis_ledger` as results come in.
2. Find the stage: `python -m dsa.tool playbook 1` routes questions to stages 2 to 15. Read that stage's playbook.
3. Profile the data: `python -m dsa.tool profile --data name=path.csv`
4. For each playbook question that applies:
   - pick the recipe: `python -m dsa.tool list --stage N`, then `python -m dsa.tool show <id>`
   - check its prechecks against the data, and say which you couldn't confirm
   - run it: `python -m dsa.tool run <id> --data name=path.csv --args '<json>'`
   - arguments reference data as `{"$data": "name"}`, a column as `{"$column": ["name", "col"]}`, an earlier result as `{"$result": ["<run_id>", "<key>"]}`
   - on an error, read the message, fix the arguments, run again
5. Write the answer the way `prompts/analyst_rules.md` says: the answer first, findings with run IDs, what it doesn't prove, the next test.
6. Check it: `python -m dsa.tool check report.md --allow "<the question>"`. Every number has to match a logged result. Fix anything it flags.

## Rules

- Follow `prompts/analyst_rules.md`. It holds the checks that catch the usual mistakes: moving denominators, before-and-after reads, small groups, run rates, expected value on one-off bets.
- Never compute a reported number in your own head or in ad hoc code when a recipe exists. If no recipe fits, say so, write the code, and label the number as outside the library.
- Never write data files, results or reports into the repository. Use a working folder outside it.
- Adding a recipe: copy an existing card's format, add a test with a known answer, reference it from its stage's playbook, run `python -m dsa.catalog`, and keep `python -m pytest tests -q` green.

## Scoring yourself

```
python -m dsa.evaluate --export /tmp/ds-tasks     # 8 tasks with planted answers
# solve each folder with the loop above; write answer.json there
python -m dsa.evaluate --grade /tmp/ds-tasks      # 4 points a task, 32 in all
```

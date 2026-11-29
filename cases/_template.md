# Case: <name>

Owner: <who makes the decision>
Date agreed: <yyyy-mm-dd>

## Decision contract

- **Decision:** <who does what, when, based on the prediction>
- **Unit:** <one booking / machine / customer>
- **Target:** <exact definition, and when it becomes known>
- **Prediction moment:** <when the score is produced>
- **Banned fields:** <anything recorded after the prediction moment>
- **Cost of a miss (FN):** <money>
- **Cost of a false alarm (FP):** <money>
- **Value of a catch (TP):** <money>
- **Current rule (baseline):** <what happens today, and its results>
- **Volume:** <cases per month, used to scale business_impact>
- **Capacity:** <how many cases the team can act on per period, if limited>
- **Success:** <the number that would make this worth shipping>
- **Scope:** <repeated how often / one-off; share of the budget at stake each time; can it be undone; do outcomes share a cause (groups, one event)>

## Definitions and assumptions (written before the data is opened)

| Term or assumption | By this we mean specifically | How it could be wrong | Checked by |
|---|---|---|---|
| <"active user"> | <did X at least once in 28 days> | <bots, test accounts> | <recipe or query> |
| <rows are independent> | <one row = one decision by one customer> | <group bookings, households> | <duplicate_groups> |

**What would change the decision:** <the result that would reverse the recommendation; if none, say so>

## Rules (set once, used by the playbooks)

- Imbalance flag: minority share under <0.20>
- Skew flag: |skew| over <1.0>
- Overfit flag: train - val gap over <0.05>
- Alpha: <0.05>

## Data dictionary

| Column | Meaning | Type | Known at prediction time? | Notes |
|---|---|---|---|---|
| <col> | <plain words> | <numeric / category / date / text> | <yes / no> | <units, allowed values> |

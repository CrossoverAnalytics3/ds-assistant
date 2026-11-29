"""Re-create the low-code template's data and models, then measure two things its own steps can't see:
1. how much choosing the pruning alpha on the test set inflates the post-pruned score;
2. how much of each model's test score comes from rooms of group bookings seen in training.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 10)
pd.set_option("display.max_colwidth", 80)

data = pd.read_csv("INNHotelsGroup.csv").drop(columns="Booking_ID")
q1, q3 = data["avg_price_per_room"].quantile([0.25, 0.75])
data.loc[data["avg_price_per_room"] >= 500, "avg_price_per_room"] = q3 + 1.5 * (q3 - q1)
data["no_of_children"] = data["no_of_children"].replace([9, 10], 3)
data["booking_status"] = (data["booking_status"] == "Canceled").astype(int)
feats = data.drop(columns="booking_status")
group_id = feats.groupby(list(feats.columns), sort=False).ngroup()

X = pd.get_dummies(feats, drop_first=True, dtype=float)
Y = data["booking_status"]
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.30, random_state=1)
seen = group_id.loc[X_test.index].isin(set(group_id.loc[X_train.index])).values
print(f"Template split: {seen.mean():.1%} of test rows have a room from the same group booking in train\n")

# --- template models
dt = DecisionTreeClassifier(random_state=1).fit(X_train, y_train)
pre = DecisionTreeClassifier(random_state=1, class_weight="balanced", max_depth=6, max_leaf_nodes=50,
                             min_samples_split=10).fit(X_train, y_train)
path = DecisionTreeClassifier(random_state=1, class_weight="balanced").cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas[:-1]
grid = np.unique(np.quantile(alphas, np.linspace(0, 1, 60)))
cands = [DecisionTreeClassifier(random_state=1, class_weight="balanced", ccp_alpha=a).fit(X_train, y_train) for a in grid]
test_f1 = [f1_score(y_test, c.predict(X_test)) for c in cands]
post_test_pick = cands[int(np.argmax(test_f1))]

# the same alpha search, but scored with 5-fold CV on train (test untouched)
cv = StratifiedKFold(5, shuffle=True, random_state=1)
cv_f1 = [cross_val_score(DecisionTreeClassifier(random_state=1, class_weight="balanced", ccp_alpha=a),
                         X_train, y_train, scoring="f1", cv=cv, n_jobs=-1).mean() for a in grid]
post_cv_pick = cands[int(np.argmax(cv_f1))]

Xc_tr = sm.add_constant(X_train)
lr = sm.Logit(y_train, Xc_tr).fit(disp=0, maxiter=300)
p_lr = lr.predict(sm.add_constant(X_test, has_constant="add")).values

rows = {}
for name, pred in [("Logistic regression, 0.37", (p_lr >= 0.37).astype(int)),
                   ("Tree, unpruned", dt.predict(X_test)),
                   ("Tree, pre-pruned", pre.predict(X_test)),
                   (f"Tree, post-pruned, alpha picked on TEST ({post_test_pick.get_n_leaves()} leaves)",
                    post_test_pick.predict(X_test)),
                   (f"Tree, post-pruned, alpha picked by CV ({post_cv_pick.get_n_leaves()} leaves)",
                    post_cv_pick.predict(X_test))]:
    rows[name] = {"test F1": f1_score(y_test, pred),
                  "rooms whose group was in train": f1_score(y_test[seen], pred[seen]),
                  "rooms from new groups": f1_score(y_test[~seen], pred[~seen])}
print(pd.DataFrame(rows).T.round(3))

print("\nTemplate EDA filters:")
fam = data[(data["no_of_children"] >= 0) & (data["no_of_adults"] > 1)]
print(f"  'family' rows: {len(fam):,}; of these, with any child: {(fam.no_of_children > 0).sum():,}")
stay = data[(data["no_of_week_nights"] > 0) & (data["no_of_weekend_nights"] > 0)]
one_plus = data[(data["no_of_week_nights"] + data["no_of_weekend_nights"]) > 0]
print(f"  'stayed at least a day' rows: {len(stay):,} of {len(one_plus):,} bookings with at least one night")
print(f"  arrival_year kept in final logistic model: {'arrival_year' in lr.params.index}, "
      f"odds ratio {np.exp(lr.params['arrival_year']):.2f}")

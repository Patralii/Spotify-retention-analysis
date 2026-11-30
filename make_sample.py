"""
make_sample.py

Draws a 20,000-user sample from the original 100,000-user Silent Sliders files.

Why stratified? A plain random sample can drift a little on the things we care
about. Here we sample 20% *inside* every combination of
  retained_30_days x subscription_type x tenure (new vs established),
so the churn rate and the plan / tenure mix stay almost identical to the full file.

The raw (messy) values are kept on purpose. Cleaning is part of the EDA story.
"""
import pandas as pd

SRC = "full_data"   # folder holding the ORIGINAL 100,000-user CSVs (users, listening_activity, engagement_metrics)
OUT = "data"
SEED = 42

users = pd.read_csv(f"{SRC}/users.csv")
listening = pd.read_csv(f"{SRC}/listening_activity.csv")
engagement = pd.read_csv(f"{SRC}/engagement_metrics.csv")

signup = pd.to_datetime(users["signup_date"])
snapshot = signup.max() + pd.Timedelta(days=1)
tenure = (snapshot - signup).dt.days.lt(365).map({True: "new", False: "est"})

strata = (
    users["retained_30_days"].astype(str) + "|" + users["subscription_type"] + "|" + tenure
)
sample_ids = (
    users.assign(_s=strata)
    .groupby("_s", group_keys=False)
    .sample(frac=0.20, random_state=SEED)["user_id"]
)

for name, table in [("users", users), ("listening_activity", listening), ("engagement_metrics", engagement)]:
    out = table[table["user_id"].isin(sample_ids)].sort_values("user_id")
    out.to_csv(f"{OUT}/{name}.csv", index=False)
    print(name, out.shape)

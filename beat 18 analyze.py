
import pandas as pd

df = pd.read_csv("experiment_2c_beat_pairs.csv")

df["ica_change"] = (
    df["after_diff"] - df["before_diff"]
)

# Inspect beat 18 across all five listening trials
print("\n=== BEAT 18 BY TRIAL ===")

columns = [
    "trial",
    "before_beat",
    "before_offbeat",
    "after_beat",
    "after_offbeat",
    "before_diff",
    "after_diff",
    "ica_change"
]

print(
    df.loc[df["beat"] == 18, columns]
    .round(3)
    .to_string(index=False)
)

# Identify the individual measurements most
# affected by ICA cleaning.
print("\n=== TOP 10 LARGEST ICA CHANGES ===")

largest = df.reindex(
    df["ica_change"].abs()
    .sort_values(ascending=False)
    .index
).head(10)

print(
    largest[
        ["trial", "beat", "before_diff",
         "after_diff", "ica_change"]
    ].round(3).to_string(index=False)
)


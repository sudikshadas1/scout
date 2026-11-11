import csv

path = "results/E7_pipeline416/pipeline_sweep.csv"

with open(path) as f:
    rows = list(csv.DictReader(f))

valid = [
    r for r in rows
    if float(r["animal_fpr"]) < 0.05
]

valid.sort(
    key=lambda r: float(r["cat_recall"]),
    reverse=True
)

print(f"Total configurations: {len(rows)}")
print(f"Configurations under 5% animal FPR: {len(valid)}")

for r in valid[:10]:
    print(
        f"Rule: {r['rule']:12s} "
        f"Cat cutoff: {r['cat_cutoff']:5s} "
        f"Noncat cutoff: {r['noncat_cutoff']:5s} "
        f"Recall: {float(r['cat_recall'])*100:.1f}% "
        f"Animal FPR: {float(r['animal_fpr'])*100:.1f}% "
        f"Cats caught: {r['cats_caught']}"
    )

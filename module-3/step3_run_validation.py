# step3_run_validation.py
# requires: pandera>=0.27, pandas>=2.1, numpy>=1.26
# Run after step1 and step2 (or paste all three steps into one script)

import pandas as pd
import numpy as np
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check

# --- Load data ---
df = pd.read_csv("data/california_housing.csv", float_precision="round_trip")
df = df.rename(columns={"MedHouseVal": "median_house_value"})

# --- Define schema (same as step2) ---
housing_schema = DataFrameSchema(
    columns={
        "MedInc": Column(float, checks=[Check.greater_than(0.0), Check.less_than(20.0)], nullable=False),
        "HouseAge": Column(float, checks=[Check.in_range(1.0, 52.0)], nullable=False),
        "AveRooms": Column(
            float,
            checks=[
                Check.greater_than(0.5),
                Check.less_than(150.0),
                Check(lambda s: 4.0 <= s.mean() <= 7.0,
                      error="AveRooms mean outside expected range [4.0, 7.0]"),
            ],
            nullable=False,
        ),
        "AveBedrms": Column(float, checks=[Check.greater_than(0.0), Check.less_than(35.0)], nullable=False),
        "Population": Column(
            float,
            checks=[
                Check.greater_than(0.0),
                Check(lambda s: s.isnull().mean() < 0.01, ignore_na=False,
                      error="Population null rate exceeds 1%"),
                Check(lambda s: s.quantile(0.99) < 40000,
                      error="Population 99th percentile exceeds 40000 — likely data error"),
            ],
            nullable=True,
        ),
        "AveOccup": Column(float, checks=[Check.greater_than(0.0), Check.less_than(1300.0)], nullable=False),
        "Latitude": Column(float, checks=[Check.in_range(32.0, 42.0)], nullable=False),
        "Longitude": Column(float, checks=[Check.in_range(-125.0, -114.0)], nullable=False),
        "median_house_value": Column(float, checks=[Check.greater_than(0.0), Check.less_than(6.0)], nullable=False),
    },
    strict=True,
    coerce=True,
)

# ================================================================
# CASE 1: VALID DATA - should pass without errors
# ================================================================
print("=" * 60)
print("CASE 1: Validating clean dataset")
print("=" * 60)

# TODO 1: inside a try block, validate df with housing_schema and keep the
#         result as validated_df
# TODO 2: print the PASS line with the number of validated rows, then the
#         MedInc range, the HouseAge range and the AveRooms mean of df
# TODO 3: catch pa.errors.SchemaError and print it as an unexpected failure
raise NotImplementedError("Module 3: implement validate_clean - see the lab")

# ================================================================
# CASE 2: CORRUPT DATA - negative income values (upstream ETL bug)
# ================================================================
print()
print("=" * 60)
print("CASE 2: Injecting corrupt data — negative MedInc values")
print("=" * 60)

df_corrupt_1 = df.copy()
# Simulate an ETL bug that produced negative income values for 50 rows
rng = np.random.default_rng(seed=42)
corrupt_indices = rng.choice(df_corrupt_1.index, size=50, replace=False)
df_corrupt_1.loc[corrupt_indices, "MedInc"] = -1.5

print(f"Injected {len(corrupt_indices)} negative MedInc values.")
print(f"Sample corrupt values: {df_corrupt_1.loc[corrupt_indices[:5], 'MedInc'].tolist()}")

# TODO 1: inside a try block, validate df_corrupt_1 with housing_schema; if no
#         error is raised, print that the pass was unexpected
# TODO 2: catch pa.errors.SchemaError; print the HALT line and the name of the
#         error's type
# TODO 3: read the error's failure_cases table and print its first three rows,
#         or the first 200 characters of the error message if the table is empty
raise NotImplementedError("Module 3: implement validate_corrupt - see the lab")

# ================================================================
# CASE 3: STATISTICAL FAILURE - distribution shift
# (passes individual row checks but fails distributional assertion)
# ================================================================
print()
print("=" * 60)
print("CASE 3: Injecting distribution shift — AveRooms systematically low")
print("(All individual values are technically valid, but mean is out of range)")
print("=" * 60)

df_corrupt_2 = df.copy()
# Simulate what happens if AveRooms was computed with a different aggregation
# logic that systematically produces lower values - all values still > 0.5 and < 150,
# but the distribution has shifted dramatically.
df_corrupt_2["AveRooms"] = df_corrupt_2["AveRooms"] * 0.7  # scale down enough to shift the mean while keeping values in range

original_mean = df["AveRooms"].mean()
corrupt_mean = df_corrupt_2["AveRooms"].mean()
print(f"Original AveRooms mean: {original_mean:.2f}")
print(f"Corrupted AveRooms mean: {corrupt_mean:.2f}")
print(f"All values still in range [0.5, 150]: {((df_corrupt_2['AveRooms'] > 0.5) & (df_corrupt_2['AveRooms'] < 150)).all()}")

try:
    housing_schema.validate(df_corrupt_2)
    print("UNEXPECTED PASS: validation should have failed.")
except pa.errors.SchemaError as e:
    print(f"HALT: Statistical validation failed as expected.")
    print(f"  Error: {str(e)[:300]}")
    print()
    print("NOTE: This failure is invisible to schema-only validation.")
    print("It only fires because we added a distributional check (mean in [4.0, 7.0]).")
    print("Without that check, this corrupt batch would have passed and poisoned training.")

# ================================================================
# CASE 4: NULL-RATE FAILURE - Population nulls above the tolerated rate
# (every schema-level check passes; only the aggregate rate check fires)
# ================================================================
print()
print("=" * 60)
print("CASE 4: Injecting nulls — ~2% of Population values set to NaN")
print("(Population is nullable=True, so no single null is a violation)")
print("=" * 60)

df_corrupt_3 = df.copy()
# Simulate a flaky upstream join that drops Population for ~2% of rows -
# double the schema's 1% null-rate gate.
rng = np.random.default_rng(seed=7)
null_indices = rng.choice(df_corrupt_3.index, size=int(len(df_corrupt_3) * 0.02), replace=False)
df_corrupt_3.loc[null_indices, "Population"] = np.nan

null_rate = df_corrupt_3["Population"].isnull().mean()
print(f"Injected {len(null_indices)} nulls. Population null rate: {null_rate:.2%} (gate: < 1%)")

try:
    housing_schema.validate(df_corrupt_3)
    print("UNEXPECTED PASS: validation should have failed.")
except pa.errors.SchemaError as e:
    print(f"HALT: Null-rate validation failed as expected.")
    print(f"  Error: {str(e)[:300]}")
    print()
    print("NOTE: nullable=True means no schema-level check objects to any single null,")
    print("and the range checks skip null positions entirely. Only the aggregate")
    print("null-RATE check catches this batch — the same schema-vs-statistical")
    print("distinction as Case 3, applied to missingness instead of a mean.")

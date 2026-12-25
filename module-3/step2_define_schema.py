# step2_define_schema.py
# requires: pandera>=0.27, pandas>=2.1

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check

# Define the data contract for the California Housing training dataset.
# Each Column definition is an assertion: this is what I expect this data to look like.
# If the data violates any assertion, the pipeline halts with a specific error.

# TODO 1: assign a DataFrameSchema to housing_schema with one Column per dataset
#         column: float type, range checks for the column's documented bounds,
#         and nullable=False on every column except Population
# TODO 2: on AveRooms, add a statistical check that the column mean is between
#         4.0 and 7.0
# TODO 3: on Population, allow nulls (nullable=True) and add two statistical
#         checks: the null rate is below 1% (with ignore_na=False, so the check
#         sees the nulls) and the 99th percentile is below 40000
# TODO 4: make the schema strict (exactly these columns) and let it coerce types
raise NotImplementedError("Module 3: implement housing_schema - see the lab")

print("Schema defined successfully.")
print(f"Schema has {len(housing_schema.columns)} column definitions.")
print("Columns covered:", list(housing_schema.columns.keys()))

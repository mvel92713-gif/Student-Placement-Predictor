import numpy as np
import pandas as pd


class FiveFeatureCleaner:

  def __init__(
      self, input_path="Raw_dataset.csv", output_path="cleaned_dataset.csv"
  ):
    self.input_path = input_path
    self.output_path = output_path
    self.features = [
        "CGPA",
        "Internships",
        "Programming_Foundation",
        "Communication_Skills",
        "Study_Hours_per_Day",
    ]
    self.target = "Placement_Chance"
    self.df = None

  def load_data(self):
    self.df = pd.read_csv(self.input_path)

  def clean(self):
    # 1. Keep only 5 attributes + target
    self.df = self.df[self.features + [self.target]]

    # 2. Impute numerical missing values with median
    num_cols = [
        "CGPA",
        "Internships",
        "Communication_Skills",
        "Study_Hours_per_Day",
    ]
    for col in num_cols:
      if col in self.df.columns:
        self.df[col] = self.df[col].fillna(self.df[col].median())

    # 3. Impute categorical missing values with mode
    self.df["Programming_Foundation"] = self.df[
        "Programming_Foundation"
    ].fillna(self.df["Programming_Foundation"].mode()[0])
    self.df[self.target] = self.df[self.target].fillna(
        self.df[self.target].mode()[0]
    )

    # 4. Drop duplicates
    self.df = self.df.drop_duplicates(keep="first").reset_index(drop=True)

    # 5. Outlier clipping, rounding, and integer conversion
    self.df["CGPA"] = self.df["CGPA"].clip(lower=0.0, upper=10.0).round(2)
    self.df["Internships"] = (
        self.df["Internships"].clip(lower=0, upper=10).astype(int)
    )
    self.df["Communication_Skills"] = (
        self.df["Communication_Skills"].clip(lower=0, upper=100).astype(int)
    )

    # Study Hours strictly constrained as discrete integers from 1 to 12
    self.df["Study_Hours_per_Day"] = (
        self.df["Study_Hours_per_Day"]
        .round()
        .clip(lower=1, upper=12)
        .astype(int)
    )

    # 6. Normalize text formatting
    self.df["Programming_Foundation"] = (
        self.df["Programming_Foundation"].astype(str).str.strip().str.capitalize()
    )
    self.df[self.target] = (
        self.df[self.target].astype(str).str.strip().str.capitalize()
    )

  def save_data(self):
    self.df.to_csv(self.output_path, index=False)

  def run(self):
    self.load_data()
    self.clean()
    self.save_data()
    print(f"Cleaned dataset saved -> {self.output_path}")


if __name__ == "__main__":
  cleaner = FiveFeatureCleaner()
  cleaner.run()
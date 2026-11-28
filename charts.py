import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("cleaned_dataset.csv")

# 2. Map target values to Good, Moderate, Bad
label_map = {"High": "Good", "Medium": "Moderate", "Low": "Bad"}
df["Placement_Status"] = df["Placement_Chance"].map(label_map)

status_order = ["Bad", "Moderate", "Good"]
status_colors = ["#ff4444", "#ffbb33", "#00C851"]  # Red, Amber, Green

# 3. Create 2x2 Dashboard
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
plt.subplots_adjust(hspace=0.35, wspace=0.25)

# Chart 1: Donut Chart - Placement Status Distribution
status_counts = df["Placement_Status"].value_counts()[status_order]
axes[0, 0].pie(
    status_counts,
    labels=status_counts.index,
    autopct="%1.1f%%",
    startangle=140,
    colors=status_colors,
    wedgeprops=dict(width=0.4, edgecolor="white"),
)
axes[0, 0].set_title(
    "1. Overall Placement Status Distribution", fontsize=12, fontweight="bold"
)

# Chart 2: Grouped Bar Chart - Internships vs Placement Status
sns.countplot(
    data=df,
    x="Internships",
    hue="Placement_Status",
    hue_order=status_order,
    palette=status_colors,
    ax=axes[0, 1],
)
axes[0, 1].set_title(
    "2. Internships Impact on Placement", fontsize=12, fontweight="bold"
)
axes[0, 1].set_xlabel("Number of Completed Internships")
axes[0, 1].set_ylabel("Student Count")

# Chart 3: Grouped Bar Chart - Study Hours (1 to 12) vs Placement Status
sns.countplot(
    data=df,
    x="Study_Hours_per_Day",
    hue="Placement_Status",
    hue_order=status_order,
    palette=status_colors,
    ax=axes[1, 0],
)
axes[1, 0].set_title(
    "3. Study Hours Impact on Placement (1 - 12 Hours)",
    fontsize=12,
    fontweight="bold",
)
axes[1, 0].set_xlabel("Study Hours per Day")
axes[1, 0].set_ylabel("Student Count")

# Chart 4: Grouped Bar Chart - Programming Foundation vs Placement Status
prog_order = ["Weak", "Average", "Strong"]
sns.countplot(
    data=df,
    x="Programming_Foundation",
    hue="Placement_Status",
    order=prog_order,
    hue_order=status_order,
    palette=status_colors,
    ax=axes[1, 1],
)
axes[1, 1].set_title(
    "4. Programming Foundation vs Placement", fontsize=12, fontweight="bold"
)
axes[1, 1].set_xlabel("Programming Foundation Level")
axes[1, 1].set_ylabel("Student Count")

plt.tight_layout()
plt.savefig("placement_analysis_charts.png", dpi=300)
plt.show()
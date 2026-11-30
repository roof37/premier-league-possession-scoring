# Library Import
import pandas as pd
import mplcursors
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Loading the csv data into the datagram
df = pd.read_csv("pl_possession_offense_2014-2026.csv")

# Declaring the variables we want to use
X = df[["Poss"]]
y = df["Gls"]

# Creates 3 equal sized classes to choose from and labels the points based on scoring class
df["ScoringClass"] = pd.qcut(df["Gls"], q=3, labels=["Low", "Medium", "High"])
y = df["ScoringClass"]

# Fit/Train/Test split
train_X, test_X, train_Y, test_Y = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(random_state=42)
model.fit(train_X, train_Y)
predictions = model.predict(test_X)

accuracy = accuracy_score(test_Y, predictions)
print(f"Accuracy: {accuracy:.3f}")
print(classification_report(test_Y, predictions))

# Plot
colors = {"Low": "red", "Medium": "orange", "High": "green"}
fig, ax = plt.subplots()

scatter_points = []
for cls in ["Low", "Medium", "High"]:
    mask = (y == cls)
    sc = ax.scatter(X[mask]["Poss"], df.loc[mask, "Gls"],
                     color=colors[cls], label=cls, alpha=0.6)
    scatter_points.append((sc, df.loc[mask, "Squad"].values, df.loc[mask, "Season"].values))

# Line of best fit (simple linear trend across all points, ignoring class)
z = np.polyfit(X["Poss"], df["Gls"], 1)  # degree 1 = straight line
trend_line = np.poly1d(z)
x_range = np.linspace(X["Poss"].min(), X["Poss"].max(), 100)
ax.plot(x_range, trend_line(x_range), color="black", linestyle="--", label="Overall Poss–Goals trend")

ax.set_xlabel("Possession %")
ax.set_ylabel("Goals Scored")
ax.set_title("Premier League: Possession vs Scoring Class (2014-15 to 2025-26)")
ax.legend()

# Hover functionality: show team + season for each point
for sc, squads, seasons in scatter_points:
    cursor = mplcursors.cursor(sc, hover=True)
    cursor.connect("add", lambda sel, squads=squads, seasons=seasons:
                    sel.annotation.set_text(f"{squads[sel.index]} ({seasons[sel.index]})"))

plt.show()
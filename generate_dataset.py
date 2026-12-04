
import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

states = {
    "Delhi": 1800,
    "Haryana": 950,
    "Uttar Pradesh": 3200,
    "Maharashtra": 3800,
    "Karnataka": 3500,
    "Rajasthan": 1400,
    "Gujarat": 1600,
    "Tamil Nadu": 2200,
    "Punjab": 900,
    "West Bengal": 1700,
    "Telangana": 2800,
    "Kerala": 1300,
    "Bihar": 1100,
    "Madhya Pradesh": 1500,
    "Odisha": 1000
}

crime_types = {
    "Online Financial Fraud": 1.0,
    "Phishing": 0.65,
    "Identity Theft": 0.45,
    "Hacking": 0.35,
    "Cyber Bullying": 0.25,
    "Ransomware": 0.15,
    "Social Media Fraud": 0.55,
    "Data Theft": 0.30
}

records = []

for year in range(2015, 2026):
    for state, base in states.items():
        for crime, factor in crime_types.items():
            growth = 1.13 ** (year - 2015)
            variation = rng.uniform(0.85, 1.15)

            cases = int(base * factor * growth * variation)
            solved = int(cases * rng.uniform(0.35, 0.80))
            pending = cases - solved

            records.append({
                "Year": year,
                "State": state,
                "Crime_Type": crime,
                "Reported_Cases": cases,
                "Solved_Cases": solved,
                "Pending_Cases": pending,
                "Financial_Loss_INR": int(
                    cases * rng.uniform(5000, 50000)
                )
            })

df = pd.DataFrame(records)

df.to_csv("cyber_crime_data.csv", index=False)

print("Dataset generated successfully!")
print("Total records:", len(df))
print(df.head())


"""
ISM2411 Capstone — Accounts Payable Ledger Analysis
Author: Danniela Santillan
Date: December 4, 2026

Business Questions:
  1. Which vendors and payment terms get paid late most often?
  2. Which departments spend the most, and on what?
  3. Does spending jump at the start or end of the year?

AI Disclosure: AI was used to help me with understanding Python,
planning my analysis, and debugging code.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_accounting.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())


# Milestone 13: Dataset chosen & inspected
# 1) Some invoice dates are missing.
# 2) Some invoice dates contain invalid values.
# 3) Some departments are missing.
# 4) Some days_to_pay values are missing.
# 5) The Amount column is stored as text with dollar signs and commas instead of numeric values.
# 6) Some amounts are negative, representing credit memos.
# 7) Some expense categories have don't have consistent capitalization, extra spaces, and spelling mistakes.
# 8) There are duplicate invoice rows.
# 9) Some days_to_pay values are unusually high, including 9999.
# 10) The average days to pay could be affected by these unusual values.


# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names reason: lowercase names with underscores make columns easier to reference.
df.columns = df.columns.str.lower().str.replace(" ", "_")

print("\nColumn names after standardizing:")
print(df.columns.tolist())

# Drop rows missing essential invoice dates
# Reason: invoices without dates cannot be included in time based analysis.
df = df.dropna(subset=["invoice_date"])

print("\nShape after dropping missing invoice dates:")
print(df.shape)

# Convert invoice_date into a date format
# Reason: dates have to be valid to analyze monthly and yearly spending.
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

# Remove rows with invalid invoice dates
# Reason: invalid dates cannot be used for time based analysis.
df = df.dropna(subset=["invoice_date"])

print("\nShape after fixing invalid invoice dates:")
print(df.shape)

# Clean amount: remove dollar signs and commas
# Reason: amounts have to be numbers to calculate spending and revenue.
df["amount"] = df["amount"].astype(str).str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False)

# Convert amount into a number column
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

print("\nAmount column after cleaning:")
print(df["amount"].describe())

# Check missing values after initial cleaning
# Reason: find remaining incomplete records before analysis.
print("\nMissing values after initial cleaning:")
print(df.isnull().sum())

# Fill missing departments with "Unknown"
# Reason: keeping these invoices keeps their spending amounts.
df["department"] = df["department"].fillna("Unknown")

print("\nMissing values after filling departments:")
print(df.isnull().sum())

# Investigate missing and unusual payment times
# Reason: we need payment times to find out whether invoices were paid late.

print("\nMissing days to pay:")
print(df["days_to_pay"].isnull().sum())

print("\nDays to pay greater than 365:")
print(df[df["days_to_pay"] > 365][
    ["invoice_number", "vendor", "days_to_pay"]
])

print("\nDays to pay statistics:")
print(df["days_to_pay"].describe())

# Replace impossible payment times
# Reason: 9999 is an invalid placeholder, not a realistic payment time.
df.loc[df["days_to_pay"] == 9999, "days_to_pay"] = float("nan")

print("\nDays to pay after fixing impossible values:")
print(df["days_to_pay"].describe())

print("\nRemaining missing days to pay:")
print(df["days_to_pay"].isnull().sum())

# Standardize expense categories
# Reason: consistent category names make spending comparisons more accurate

df["expense_category"] = df["expense_category"].str.strip().str.title()

print("\nExpense categories:")
print(df["expense_category"].value_counts())

# Fix spelling mistakes
# Reason: misspelled categories would be counted separately and make spending comparisons not accurate.

df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software"
})

print("\nCorrected expense categories:")
print(df["expense_category"].value_counts())

# Standardize department names
# Reason: consistent department names make spending comparisons more accurate

df["department"] = df["department"].str.strip().str.title()

print("\nDepartment names:")
print(df["department"].value_counts())

# Remove duplicate invoice rows
# Reason: duplicate entries can make the same invoice expense to be counted more than once.

duplicates_before = df.duplicated().sum()

print("\nDuplicate rows found:")
print(duplicates_before)

df = df.drop_duplicates()

print("\nShape after removing duplicates:")
print(df.shape)

# Check for repeated invoice numbers
# Reason: an invoice number that appears more than once might show that the same invoice was entered multiple times.

repeated_invoices = df["invoice_number"].duplicated().sum()

print("\nRepeated invoice numbers:")
print(repeated_invoices)

# Final missing-value check
# Reason: review any missing information remaining after cleaning.

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nFinal cleaned dataset shape:")
print(df.shape)

# ── 3. DERIVED COLUMNS ─────────────────────────────────────────

df["year"] = df["invoice_date"].dt.year
df["month"] = df["invoice_date"].dt.month
df["month_name"] = df["invoice_date"].dt.month_name()

print("\nDate range:")
print("First invoice:", df["invoice_date"].min())
print("Last invoice:", df["invoice_date"].max())

print("\nNew date columns:")
print(df[["invoice_date", "year", "month", "month_name"]].head())


# Convert payment terms into the number of days allowed
# Reason: we need a numeric value to determine whether an invoice was late.

df["allowed_days"] = df["payment_terms"].map({
    "Net 15": 15,
    "Net 30": 30,
    "Net 60": 60
})

# Identify invoices that were paid late
# Reason: an invoice is late when days_to_pay exceeds its payment terms.

df["late"] = (
    df["days_to_pay"] > df["allowed_days"]
).where(df["days_to_pay"].notna())

print("\nPayment terms:")
print(df["payment_terms"].value_counts())

print("\nInvoices paid late:")
print(df["late"].value_counts())

print("\nNew payment columns:")
print(df[["payment_terms", "days_to_pay", "allowed_days", "late"]].head(10))


# ── 4. DESCRIPTIVE SUMMARY ─────────────────────────────────────

print("\nInvoice amount summary:")
print(df["amount"].describe())

print("\nTotal net spending:")
print(df["amount"].sum())

print("\nAverage invoice amount:")
print(df["amount"].mean())

print("\nInvoices by department:")
print(df["department"].value_counts())


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which vendors and payment terms get paid late most often?

# Compare late payment rates by vendor
# Missing payment times are automatically excluded from the average.

vendor_late = (
    df.groupby("vendor")["late"]
    .mean()
    .sort_values(ascending=False) * 100
)

# Compare late payment rates by payment terms

print("\nLate payment rate by vendor (%):")
print(vendor_late.round(2))


terms_late = (
    df.groupby("payment_terms")["late"]
    .mean()
    .sort_values(ascending=False) * 100
)

print("\nLate payment rate by payment terms (%):")
print(terms_late.round(2))


# Chart: Late payment rate by vendor

plt.figure(figsize=(12, 7))

vendor_late.sort_values().plot(kind="barh")

plt.title("Late Payment Rate by Vendor")
plt.xlabel("Invoices Paid Late (%)")
plt.ylabel("Vendor")

plt.tight_layout()
plt.savefig("charts/late_payment_by_vendor.png")
#plt.show()
plt.close()


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which departments spend the most, and on what?

# Calculate total spending by department

department_spending = (
    df.groupby("department")["amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\nTotal spending by department:")
print(department_spending.round(2))

# Calculate spending by department and expense category

department_category = (
    df.groupby(["department", "expense_category"])["amount"]
    .sum()
    .sort_values(ascending=False)
)

print("\nSpending by department and expense category:")
print(department_category.round(2))

# Chart: Total spending by department

plt.figure(figsize=(10, 6))

department_spending.sort_values().plot(kind="barh")

plt.title("Total Spending by Department")
plt.xlabel("Total Spending ($)")
plt.ylabel("Department")

plt.tight_layout()
plt.savefig("charts/spending_by_department.png")
plt.close()

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Does spending increase at the beginning or end of the year?

monthly_spending = (
    df.groupby("month")["amount"]
    .sum()
)

print("\nTotal spending by month:")
print(monthly_spending.round(2))

# Chart: Total spending by month

plt.figure(figsize=(10, 6))

monthly_spending.plot(kind="bar")

plt.title("Total Spending by Month in 2025")
plt.xlabel("Month")
plt.ylabel("Total Spending ($)")

plt.xticks(
    ticks=range(12),
    labels=[
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ],
    rotation=0
)

plt.tight_layout()
plt.savefig("charts/monthly_spending.png")
plt.close()

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete. Clean data saved to data/clean_data.csv")
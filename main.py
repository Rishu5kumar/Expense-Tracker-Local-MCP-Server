from fastmcp import FastMCP
import os
import sqlite3
import json
import datetime
from sklearn.linear_model import LinearRegression
import numpy as np

DB_PATH = os.path.join(os.path.dirname(__file__), "expenses.db")
CATEGORIES_PATH = os.path.join(os.path.dirname(__file__), "categories.json")
INCOME_CATEGORIES_PATH = os.path.join(os.path.dirname(__file__), "income_categories.json")

mcp = FastMCP("ExpenseTracker")

# ---------- DATABASE INITIALIZATION ----------
def init_db():
    with sqlite3.connect(DB_PATH) as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS expenses(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT NOT NULL,
                subcategory TEXT DEFAULT '',
                note TEXT DEFAULT ''
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS credits(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                amount REAL NOT NULL,
                source TEXT NOT NULL,
                note TEXT DEFAULT ''
            )
        """)

init_db()


# ---------- TOOLS ----------

@mcp.tool()
def add_expense(date, amount, category, subcategory="", note=""):
    """Add a new expense entry to the database."""
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute(
            "INSERT INTO expenses(date, amount, category, subcategory, note) VALUES (?,?,?,?,?)",
            (date, amount, category, subcategory, note)
        )
        return {"status": "ok", "id": cur.lastrowid}


@mcp.tool()
def edit_expense(expense_id, date=None, amount=None, category=None, subcategory=None, note=None):
    """Edit an existing expense entry."""
    updates, params = [], []
    if date:
        updates.append("date = ?")
        params.append(date)
    if amount:
        updates.append("amount = ?")
        params.append(amount)
    if category:
        updates.append("category = ?")
        params.append(category)
    if subcategory:
        updates.append("subcategory = ?")
        params.append(subcategory)
    if note:
        updates.append("note = ?")
        params.append(note)

    if not updates:
        return {"status": "no changes"}

    params.append(expense_id)
    query = f"UPDATE expenses SET {', '.join(updates)} WHERE id = ?"

    with sqlite3.connect(DB_PATH) as c:
        c.execute(query, params)
        return {"status": "updated", "id": expense_id}


@mcp.tool()
def delete_expense(expense_id):
    """Delete an expense entry."""
    with sqlite3.connect(DB_PATH) as c:
        c.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
        return {"status": "deleted", "id": expense_id}


@mcp.tool()
def list_expenses(start_date, end_date):
    """List expenses within a date range."""
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute("""
            SELECT id, date, amount, category, subcategory, note
            FROM expenses
            WHERE date BETWEEN ? AND ?
            ORDER BY date ASC
        """, (start_date, end_date))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


@mcp.tool()
def add_credit(date, amount, source, note=""):
    """Add a new credit (e.g., salary, refund)."""
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute(
            "INSERT INTO credits(date, amount, source, note) VALUES (?,?,?,?)",
            (date, amount, source, note)
        )
        return {"status": "ok", "id": cur.lastrowid}


@mcp.tool()
def summarize(start_date, end_date):
    """Summarize total expenses by category."""
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute("""
            SELECT category, SUM(amount) AS total_amount
            FROM expenses
            WHERE date BETWEEN ? AND ?
            GROUP BY category
            ORDER BY category ASC
        """, (start_date, end_date))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


# ---------- AI / ML FEATURES ----------

@mcp.tool()
def predict_savings():
    """
    Predict next month's savings using last month's data (credits - expenses).
    Uses simple linear regression.
    """
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute("""
            SELECT date, amount, 'expense' AS type FROM expenses
            UNION ALL
            SELECT date, amount, 'credit' AS type FROM credits
            ORDER BY date ASC
        """)
        data = cur.fetchall()

    if not data:
        return {"error": "No data found"}

    # Convert to month-wise totals
    monthly = {}
    for date, amount, ttype in data:
        month = date[:7]  # YYYY-MM
        if month not in monthly:
            monthly[month] = {"income": 0, "expense": 0}
        if ttype == "credit":
            monthly[month]["income"] += amount
        else:
            monthly[month]["expense"] += amount

    months = sorted(monthly.keys())
    if len(months) < 2:
        return {"error": "Not enough data to predict"}

    X, y = [], []
    for i, m in enumerate(months):
        savings = monthly[m]["income"] - monthly[m]["expense"]
        X.append([i])
        y.append(savings)

    model = LinearRegression()
    model.fit(X, y)

    next_month_index = len(months)
    predicted = model.predict([[next_month_index]])[0]

    return {
        "last_month": months[-1],
        "predicted_next_month_savings": round(predicted, 2)
    }


@mcp.tool()
def generate_budget_plan():
    """
    Suggests a budget plan for next month based on income/expenses trend.
    """
    with sqlite3.connect(DB_PATH) as c:
        cur = c.execute("""
            SELECT date, amount, 'expense' AS type FROM expenses
            UNION ALL
            SELECT date, amount, 'credit' AS type FROM credits
            ORDER BY date ASC
        """)
        data = cur.fetchall()

    if not data:
        return {"error": "No data available"}

    monthly = {}
    for date, amount, ttype in data:
        month = date[:7]
        if month not in monthly:
            monthly[month] = {"income": 0, "expense": 0}
        if ttype == "credit":
            monthly[month]["income"] += amount
        else:
            monthly[month]["expense"] += amount

    latest = monthly[sorted(monthly.keys())[-1]]
    income, expense = latest["income"], latest["expense"]
    savings = income - expense

    suggested = {
        "total_income": income,
        "total_expense": expense,
        "expected_savings": savings,
        "recommended_budget": {
            "needs (50%)": round(income * 0.5, 2),
            "wants (30%)": round(income * 0.3, 2),
            "savings/investment (20%)": round(income * 0.2, 2),
        }
    }

    return suggested


# ---------- RESOURCE ----------
@mcp.resource("expense://categories", mime_type="application/json")
def categories():
    with open(CATEGORIES_PATH, "r", encoding="utf-8") as f:
        return f.read()

@mcp.resource("expense://income_categories", mime_type="application/json")
def income_categories():
    with open(INCOME_CATEGORIES_PATH, "r", encoding="utf-8") as f:
        return f.read()

# ---------- MAIN ----------
if __name__ == "__main__":
    mcp.run()

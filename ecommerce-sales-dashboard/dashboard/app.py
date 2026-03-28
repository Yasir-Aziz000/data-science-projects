"""
dashboard/app.py — Interactive E-commerce Sales Dashboard
==========================================================
Author: Yasir Aziz
Run:    python dashboard/app.py
Open:   http://127.0.0.1:8050
"""

import os
import sys
import pandas as pd
import numpy as np

# ── Dependency check ──────────────────────────────────────────────────────────
try:
    import dash
    from dash import dcc, html, Input, Output, dash_table
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("[ERROR] pip install dash plotly")
    sys.exit(1)

# ── Load Data ─────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sales_data.csv")

if not os.path.exists(DATA_PATH):
    print("[INFO] Data not found. Running generator…")
    import subprocess
    subprocess.run([sys.executable,
                    os.path.join(os.path.dirname(__file__), "..", "data", "generate_data.py")])

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df["month"]     = df["date"].dt.to_period("M").astype(str)
df["month_dt"]  = df["date"].dt.to_period("M").dt.to_timestamp()
df["year"]      = df["date"].dt.year.astype(str)
df["week"]      = df["date"].dt.isocalendar().week

# ── Colour palette ────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#2563EB",
    "success": "#16A34A",
    "warning": "#D97706",
    "danger":  "#DC2626",
    "purple":  "#7C3AED",
    "bg":      "#F8FAFC",
    "card":    "#FFFFFF",
    "text":    "#1E293B",
}

CAT_COLORS = px.colors.qualitative.Bold

# ── Helper: KPI card ──────────────────────────────────────────────────────────
def kpi_card(title, value, icon, color):
    return html.Div([
        html.Div(icon,   style={"fontSize": "2rem"}),
        html.Div(value,  style={"fontSize": "1.8rem", "fontWeight": "700",
                                "color": color}),
        html.Div(title,  style={"fontSize": "0.85rem", "color": "#64748B",
                                "marginTop": "4px"}),
    ], style={
        "background": COLORS["card"],
        "padding": "20px",
        "borderRadius": "12px",
        "boxShadow": "0 1px 6px rgba(0,0,0,0.08)",
        "textAlign": "center",
        "flex": "1",
        "minWidth": "180px",
    })


# ── App ───────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="E-commerce Dashboard | Yasir Aziz")

# Layout
app.layout = html.Div(style={"background": COLORS["bg"], "minHeight": "100vh",
                              "fontFamily": "Segoe UI, sans-serif"}, children=[

    # Header
    html.Div([
        html.H1("📦 E-commerce Sales Dashboard",
                style={"margin": "0", "fontSize": "1.6rem", "color": "#fff"}),
        html.P("2022 – 2023 | Yasir Aziz",
               style={"margin": "4px 0 0", "color": "#93C5FD", "fontSize": "0.85rem"}),
    ], style={
        "background": "linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%)",
        "padding": "20px 32px",
    }),

    # Filters row
    html.Div([
        html.Div([
            html.Label("📅 Date Range", style={"fontWeight": "600", "fontSize": "0.85rem"}),
            dcc.DatePickerRange(
                id="date-range",
                min_date_allowed=df["date"].min(),
                max_date_allowed=df["date"].max(),
                start_date=df["date"].min(),
                end_date=df["date"].max(),
                display_format="YYYY-MM-DD",
            ),
        ], style={"flex": "2"}),

        html.Div([
            html.Label("🏷️ Category", style={"fontWeight": "600", "fontSize": "0.85rem"}),
            dcc.Dropdown(
                id="category-filter",
                options=[{"label": "All", "value": "All"}] +
                        [{"label": c, "value": c} for c in sorted(df["category"].unique())],
                value="All", clearable=False,
            ),
        ], style={"flex": "1", "minWidth": "180px"}),

        html.Div([
            html.Label("🌍 Region", style={"fontWeight": "600", "fontSize": "0.85rem"}),
            dcc.Dropdown(
                id="region-filter",
                options=[{"label": "All", "value": "All"}] +
                        [{"label": r, "value": r} for r in sorted(df["region"].unique())],
                value="All", clearable=False,
            ),
        ], style={"flex": "1", "minWidth": "160px"}),
    ], style={
        "display": "flex", "gap": "24px", "alignItems": "flex-end",
        "padding": "20px 32px", "background": "#fff",
        "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
    }),

    # Main content
    html.Div(style={"padding": "24px 32px"}, children=[

        # KPI row
        html.Div(id="kpi-cards",
                 style={"display": "flex", "gap": "16px", "flexWrap": "wrap",
                        "marginBottom": "24px"}),

        # Revenue trend + Category pie
        html.Div([
            html.Div([
                html.H3("📈 Monthly Revenue", style={"margin": "0 0 12px"}),
                dcc.Graph(id="revenue-trend", style={"height": "320px"}),
            ], style={"flex": "2", "background": "#fff", "padding": "20px",
                      "borderRadius": "12px", "boxShadow": "0 1px 6px rgba(0,0,0,0.07)"}),

            html.Div([
                html.H3("🎯 Revenue by Category", style={"margin": "0 0 12px"}),
                dcc.Graph(id="category-pie", style={"height": "320px"}),
            ], style={"flex": "1", "background": "#fff", "padding": "20px",
                      "borderRadius": "12px", "boxShadow": "0 1px 6px rgba(0,0,0,0.07)"}),
        ], style={"display": "flex", "gap": "20px", "marginBottom": "20px"}),

        # Top products + Region bar
        html.Div([
            html.Div([
                html.H3("🏆 Top 10 Products by Revenue", style={"margin": "0 0 12px"}),
                dcc.Graph(id="top-products", style={"height": "340px"}),
            ], style={"flex": "1", "background": "#fff", "padding": "20px",
                      "borderRadius": "12px", "boxShadow": "0 1px 6px rgba(0,0,0,0.07)"}),

            html.Div([
                html.H3("🌍 Sales by Region & Channel", style={"margin": "0 0 12px"}),
                dcc.Graph(id="region-channel", style={"height": "340px"}),
            ], style={"flex": "1", "background": "#fff", "padding": "20px",
                      "borderRadius": "12px", "boxShadow": "0 1px 6px rgba(0,0,0,0.07)"}),
        ], style={"display": "flex", "gap": "20px", "marginBottom": "20px"}),

        # Profit margin trend
        html.Div([
            html.H3("💰 Profit Margin by Category Over Time", style={"margin": "0 0 12px"}),
            dcc.Graph(id="margin-trend", style={"height": "280px"}),
        ], style={"background": "#fff", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 1px 6px rgba(0,0,0,0.07)", "marginBottom": "20px"}),

        # Data table
        html.Div([
            html.H3("📋 Order Details", style={"margin": "0 0 12px"}),
            html.Div(id="data-table"),
        ], style={"background": "#fff", "padding": "20px", "borderRadius": "12px",
                  "boxShadow": "0 1px 6px rgba(0,0,0,0.07)"}),
    ]),
])


# ── Callback: update all charts ───────────────────────────────────────────────
@app.callback(
    [Output("kpi-cards", "children"),
     Output("revenue-trend", "figure"),
     Output("category-pie",  "figure"),
     Output("top-products",  "figure"),
     Output("region-channel","figure"),
     Output("margin-trend",  "figure"),
     Output("data-table",    "children")],
    [Input("date-range",      "start_date"),
     Input("date-range",      "end_date"),
     Input("category-filter", "value"),
     Input("region-filter",   "value")],
)
def update_dashboard(start_date, end_date, category, region):
    dff = df.copy()
    if start_date:
        dff = dff[dff["date"] >= start_date]
    if end_date:
        dff = dff[dff["date"] <= end_date]
    if category != "All":
        dff = dff[dff["category"] == category]
    if region != "All":
        dff = dff[dff["region"] == region]

    # ── KPIs ──────────────────────────────────────────────────────────────────
    total_rev    = dff["revenue"].sum()
    total_profit = dff["profit"].sum()
    total_orders = len(dff)
    avg_order    = dff["revenue"].mean() if len(dff) else 0
    margin       = (total_profit / total_rev * 100) if total_rev else 0

    kpis = [
        kpi_card("Total Revenue",  f"${total_rev:,.0f}",   "💵", COLORS["primary"]),
        kpi_card("Total Orders",   f"{total_orders:,}",    "📦", COLORS["success"]),
        kpi_card("Avg Order Value",f"${avg_order:.2f}",    "🛒", COLORS["warning"]),
        kpi_card("Total Profit",   f"${total_profit:,.0f}","💰", COLORS["purple"]),
        kpi_card("Profit Margin",  f"{margin:.1f}%",       "📊", COLORS["danger"]),
    ]

    # ── Revenue trend ──────────────────────────────────────────────────────────
    monthly = (dff.groupby("month_dt")["revenue"]
                  .sum().reset_index()
                  .rename(columns={"month_dt": "Month", "revenue": "Revenue"}))
    fig_trend = px.area(monthly, x="Month", y="Revenue",
                        color_discrete_sequence=[COLORS["primary"]])
    fig_trend.update_layout(margin=dict(l=0,r=0,t=0,b=0), plot_bgcolor="#fff",
                            paper_bgcolor="#fff")

    # ── Category pie ──────────────────────────────────────────────────────────
    cat_rev = dff.groupby("category")["revenue"].sum().reset_index()
    fig_pie = px.pie(cat_rev, names="category", values="revenue",
                     color_discrete_sequence=CAT_COLORS, hole=0.4)
    fig_pie.update_layout(margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor="#fff",
                          showlegend=True)

    # ── Top products ──────────────────────────────────────────────────────────
    top_prod = (dff.groupby("product")["revenue"]
                   .sum().nlargest(10).reset_index()
                   .sort_values("revenue"))
    fig_prod = px.bar(top_prod, x="revenue", y="product", orientation="h",
                      color="revenue", color_continuous_scale="Blues")
    fig_prod.update_layout(margin=dict(l=0,r=0,t=0,b=0),
                           plot_bgcolor="#fff", paper_bgcolor="#fff",
                           coloraxis_showscale=False)

    # ── Region × Channel ──────────────────────────────────────────────────────
    rc = dff.groupby(["region","channel"])["revenue"].sum().reset_index()
    fig_rc = px.bar(rc, x="region", y="revenue", color="channel",
                    barmode="group", color_discrete_sequence=CAT_COLORS)
    fig_rc.update_layout(margin=dict(l=0,r=0,t=10,b=0),
                         plot_bgcolor="#fff", paper_bgcolor="#fff",
                         legend=dict(orientation="h", y=-0.25))

    # ── Margin trend ──────────────────────────────────────────────────────────
    margin_m = (dff.groupby(["month_dt","category"])["margin_pct"]
                   .mean().reset_index()
                   .rename(columns={"month_dt":"Month","margin_pct":"Margin"}))
    fig_margin = px.line(margin_m, x="Month", y="Margin", color="category",
                         color_discrete_sequence=CAT_COLORS)
    fig_margin.update_layout(margin=dict(l=0,r=0,t=0,b=0),
                              plot_bgcolor="#fff", paper_bgcolor="#fff",
                              yaxis_title="Margin %",
                              legend=dict(orientation="h", y=-0.35))

    # ── Data table ────────────────────────────────────────────────────────────
    tbl_cols = ["order_id","date","category","product","quantity",
                "unit_price","revenue","profit","region","channel"]
    table = dash_table.DataTable(
        data=dff[tbl_cols].head(100).to_dict("records"),
        columns=[{"name": c.replace("_"," ").title(), "id": c} for c in tbl_cols],
        page_size=10,
        style_table={"overflowX": "auto"},
        style_header={"background": COLORS["primary"], "color": "#fff",
                       "fontWeight": "600", "fontSize": "0.82rem"},
        style_cell={"fontSize": "0.82rem", "padding": "8px"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#F8FAFC"},
        ],
        sort_action="native", filter_action="native",
    )

    return kpis, fig_trend, fig_pie, fig_prod, fig_rc, fig_margin, table


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Dashboard running at: http://127.0.0.1:8050\n")
    app.run(debug=True, port=8050)

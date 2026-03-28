# 📊 E-commerce Sales Data Analysis & Interactive Dashboard

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Pandas](https://img.shields.io/badge/Pandas-1.5+-green.svg)
![Plotly](https://img.shields.io/badge/Plotly-Dash-9B59B6.svg)
![PowerBI](https://img.shields.io/badge/Power_BI-Compatible-F2C811.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end e-commerce sales analytics project featuring data generation, cleaning, analysis, and an **interactive Plotly Dash dashboard** with KPIs, trends, and drill-down capabilities.

---

## 📌 Overview

This project analyzes 2+ years of e-commerce sales data to uncover:
- Revenue trends and seasonal patterns
- Top-performing products and categories
- Customer segmentation (RFM analysis)
- Regional sales distribution
- Profit margin analysis

---

## 📂 Project Structure

```
ecommerce-sales-dashboard/
├── data/
│   ├── generate_data.py          # Synthetic data generator
│   └── sales_data.csv            # Generated after running generate_data.py
├── analysis/
│   ├── eda.py                    # Exploratory data analysis
│   ├── rfm_analysis.py           # Customer segmentation
│   └── insights.py               # Business insights summary
├── dashboard/
│   └── app.py                    # Plotly Dash interactive dashboard
├── notebooks/
│   └── full_analysis.py          # Complete end-to-end analysis
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample data
python data/generate_data.py

# 3. Run full analysis
python analysis/eda.py

# 4. Launch interactive dashboard
python dashboard/app.py
# Open http://127.0.0.1:8050 in your browser
```

---

## 📈 Dashboard Features

| Feature | Description |
|---------|-------------|
| 📦 KPI Cards | Total Revenue, Orders, AOV, Profit Margin |
| 📉 Revenue Trend | Monthly revenue with YoY comparison |
| 🗺️ Regional Map | Sales heatmap by region |
| 🥇 Top Products | Bar chart — top 10 products by revenue |
| 🎯 Category Pie | Revenue share by product category |
| 👥 RFM Segments | Customer segmentation scatter plot |
| 🔎 Filters | Date range, category, region filters |

---

## 📊 Key Insights (Sample)

- **Total Revenue:** $2.4M (2022–2023)
- **Best Month:** December (+34% vs avg)
- **Top Category:** Electronics (38% of revenue)
- **Customer Retention:** 42% repeat buyers
- **Avg Order Value:** $127.50

---

## 🛠 Technologies

| Tool | Purpose |
|------|---------|
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Plotly | Interactive charts |
| Dash | Web dashboard framework |
| Seaborn / Matplotlib | Static visualizations |
| Scikit-learn | RFM clustering |

---

## 👤 Author

**Yasir Aziz** — MSc Data Science, University of Verona  
📧 ahmed.yasir3000@gmail.com | 🔗 [LinkedIn](https://linkedin.com/in/yasir-aziz-a99041235)

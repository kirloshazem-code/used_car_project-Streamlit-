import streamlit as st
import plotly.express as px
import pandas as pd
import numpy as np

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide"
)

# 2. CUSTOM CSS


st.markdown("""
<style>

/* KPI Cards */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff, #f0f4f8);
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce3eb;
    box-shadow: 0 3px 10px rgba(0,0,0,0.06);
}

/* KPI Labels */
[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

/* KPI Values */
[data-testid="stMetricValue"] {
    color: #2563eb !important;
    font-size: 30px !important;
    font-weight: 700 !important;
}

/* KPI Delta */
[data-testid="stMetricDelta"] {
    color: #16a34a !important;
}

</style>
""", unsafe_allow_html=True)

# 3. LOAD DATA

@st.cache_data
def load_data():

    data = pd.read_csv(
        "hf://datasets/Yoad22/craigslist-used-cars-eda/vehicles_clean.csv"
    )

    numeric_cols = data.select_dtypes(
        include=np.number
    ).columns.tolist()

    for col in numeric_cols:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    return data


df = load_data()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()


# 4. DATA VALIDATION


required_columns = [
    'price', 'year', 'manufacturer', 'condition',
    'cylinders', 'fuel', 'odometer', 'title_status',
    'transmission', 'drive', 'type', 'paint_color',
    'state', 'car_age'
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Missing columns: {', '.join(missing_columns)}"
    )

    st.stop()

st.success("Dataset loaded successfully!")


# 5. DATA PREPROCESSING

df = df.copy()

df.columns = df.columns.str.strip().str.lower()

df['price'] = pd.to_numeric(
    df['price'], errors='coerce'
)

df['year'] = pd.to_numeric(
    df['year'], errors='coerce'
)

df['odometer'] = pd.to_numeric(
    df['odometer'], errors='coerce'
)

# Remove invalid prices

df = df[
    (df['price'] > 0) &
    (df['price'] < 200000)
]

df = df[
    (df['odometer'] >= 0)
]

df = df.dropna(subset=['price', 'year'])


# 6. SIDEBAR

st.sidebar.title("AutoValue AI")

st.sidebar.markdown("### Used Cars Analytics")

st.sidebar.caption(
    "Explore the used cars dataset and visualize insights."
)

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Data Overview",
        "Visualizations",
        "Insights"
    ]
)

st.sidebar.markdown("---")

# Manufacturer Filter

manufacturers = sorted(
    df['manufacturer'].dropna().unique().tolist()
)

selected_manufacturers = st.sidebar.multiselect(
    "Select Manufacturer",
    manufacturers,
    default=manufacturers
)

# Fuel Filter

fuel_types = sorted(
    df['fuel'].dropna().unique().tolist()
)

selected_fuel = st.sidebar.multiselect(
    "Select Fuel Type",
    fuel_types,
    default=fuel_types
)

# Condition Filter

conditions = sorted(
    df['condition'].dropna().unique().tolist()
)

selected_condition = st.sidebar.multiselect(
    "Select Condition",
    conditions,
    default=conditions
)

# Price Filter

min_price = int(df['price'].min())
max_price = int(df['price'].max())

price_range = st.sidebar.slider(
    "Price Range",
    min_value=min_price,
    max_value=max_price,
    value=(min_price, max_price)
)


# 7. FILTER DATA

filtered_df = df[
    (df['manufacturer'].isin(selected_manufacturers)) &
    (df['fuel'].isin(selected_fuel)) &
    (df['condition'].isin(selected_condition)) &
    (df['price'].between(price_range[0], price_range[1]))
]


# 8. HOME PAGE

if page == "Home":

    st.title("AutoValue AI")

    st.markdown(
        "### Used Cars Market Analysis Dashboard"
    )

    st.write(
        "An interactive dashboard for exploring used car "
        "market trends, prices, manufacturers and vehicle conditions."
    )

    st.markdown("---")

    # KPIs

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Cars",
            f"{len(filtered_df):,}"
        )

    with col2:

        st.metric(
            "Average Price",
            f"${filtered_df['price'].mean():,.0f}"
            if not filtered_df.empty else "N/A"
        )

    with col3:

        st.metric(
            "Average Mileage",
            f"{filtered_df['odometer'].mean():,.0f}"
            if not filtered_df.empty else "N/A"
        )

    with col4:

        st.metric(
            "Manufacturers",
            filtered_df['manufacturer'].nunique()
        )

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True
    )


# 9. DATA OVERVIEW

elif page == "Data Overview":

    st.title("Data Overview")

    st.markdown(
        "Explore the structure and statistical properties of the dataset."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Columns",
        filtered_df.shape[1]
    )

    col3.metric(
        "Missing Values",
        f"{filtered_df.isnull().sum().sum():,}"
    )

    st.markdown("---")

    st.subheader("Dataset")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Statistical Summary")

    st.dataframe(
        filtered_df.describe(),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Missing Values")

    missing_data = pd.DataFrame({
        "Column": filtered_df.columns,
        "Missing Values": filtered_df.isnull().sum().values,
        "Missing Percentage": (
            filtered_df.isnull().mean().values * 100
        )
    })

    missing_data = missing_data.sort_values(
        by="Missing Percentage",
        ascending=False
    )

    st.dataframe(
        missing_data,
        use_container_width=True
    )


# 10. VISUALIZATIONS

elif page == "Visualizations":

    st.title("Data Visualizations")

    st.markdown(
        "Explore relationships and patterns in the used cars market."
    )

    if filtered_df.empty:

        st.warning("No data available for the selected filters.")

        st.stop()

    # Chart 1: Price Distribution

    st.subheader("Price Distribution")

    fig1 = px.histogram(
        filtered_df,
        x="price",
        nbins=50,
        title="Distribution of Used Car Prices",
        labels={
            "price": "Price ($)"
        }
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # Chart 2: Top Manufacturers

    st.subheader("Top 10 Manufacturers")

    top_manufacturers = (
        filtered_df['manufacturer']
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_manufacturers.columns = [
        "Manufacturer",
        "Count"
    ]

    fig2 = px.bar(
        top_manufacturers,
        x="Count",
        y="Manufacturer",
        orientation="h",
        title="Top 10 Car Manufacturers",
        color="Count"
    )

    fig2.update_layout(
        yaxis={'categoryorder': 'total ascending'}
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # Chart 3: Price vs Year

    st.subheader("Price vs Manufacturing Year")

    fig3 = px.scatter(
        filtered_df,
        x="year",
        y="price",
        color="condition",
        title="Relationship Between Car Year and Price",
        opacity=0.6
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # Chart 4: Fuel Distribution

    st.subheader("Fuel Type Distribution")

    fuel_counts = (
        filtered_df['fuel']
        .value_counts()
        .reset_index()
    )

    fuel_counts.columns = [
        "Fuel",
        "Count"
    ]

    fig4 = px.pie(
        fuel_counts,
        names="Fuel",
        values="Count",
        title="Cars by Fuel Type",
        hole=0.4
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    # Chart 5: Mileage vs Price

    st.subheader("Mileage vs Price")

    fig5 = px.scatter(
        filtered_df,
        x="odometer",
        y="price",
        color="fuel",
        title="Relationship Between Mileage and Price",
        opacity=0.6
    )

    st.plotly_chart(
        fig5,
        use_container_width=True
    )

    # Chart 6: Average Price by Condition

    st.subheader("Average Price by Condition")

    condition_price = (
        filtered_df.groupby('condition')['price']
        .mean()
        .reset_index()
    )

    fig6 = px.bar(
        condition_price,
        x="condition",
        y="price",
        title="Average Car Price by Condition",
        color="price"
    )

    st.plotly_chart(
        fig6,
        use_container_width=True
    )


# 11. INSIGHTS

elif page == "Insights":

    st.title("Business Insights")

    st.markdown(
        "Discover important insights from the used cars market."
    )

    if filtered_df.empty:

        st.warning("No data available for the selected filters.")

        st.stop()

    # Average Price

    avg_price = filtered_df['price'].mean()

    # Most Common Manufacturer

    top_manufacturer = (
        filtered_df['manufacturer'].mode()
    )

    # Most Common Fuel

    top_fuel = filtered_df['fuel'].mode()

    # Most Common Condition

    top_condition = filtered_df['condition'].mode()

    # Cheapest Car

    cheapest_car = filtered_df.loc[
        filtered_df['price'].idxmin()
    ]

    # Most Expensive Car

    expensive_car = filtered_df.loc[
        filtered_df['price'].idxmax()
    ]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Average Market Price",
            f"${avg_price:,.2f}"
        )

        st.metric(
            "Most Common Manufacturer",
            top_manufacturer.iloc[0]
            if not top_manufacturer.empty else "N/A"
        )

        st.metric(
            "Most Common Fuel Type",
            top_fuel.iloc[0]
            if not top_fuel.empty else "N/A"
        )

    with col2:

        st.metric(
            "Most Common Condition",
            top_condition.iloc[0]
            if not top_condition.empty else "N/A"
        )

        st.metric(
            "Cheapest Car",
            f"${cheapest_car['price']:,.0f}"
        )

        st.metric(
            "Most Expensive Car",
            f"${expensive_car['price']:,.0f}"
        )

    st.markdown("---")

    st.subheader("Key Findings")

    st.write(
        f"""
        - The average car price is ${avg_price:,.2f}.
        - The most common manufacturer is
          {top_manufacturer.iloc[0] if not top_manufacturer.empty else 'N/A'}.
        - The most common fuel type is
          {top_fuel.iloc[0] if not top_fuel.empty else 'N/A'}.
        - The most common vehicle condition is
          {top_condition.iloc[0] if not top_condition.empty else 'N/A'}.
        """
    )

    st.markdown("---")

    st.subheader("Manufacturer Price Comparison")

    manufacturer_prices = (
        filtered_df.groupby('manufacturer')['price']
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig7 = px.bar(
        manufacturer_prices,
        x="manufacturer",
        y="price",
        title="Top 10 Manufacturers by Average Price",
        color="price"
    )

    st.plotly_chart(
        fig7,
        use_container_width=True
    )


# 12. FOOTER

st.markdown("---")

st.markdown(
    "<center>AutoValue AI | Used Cars Analytics Dashboard</center>",
    unsafe_allow_html=True
)
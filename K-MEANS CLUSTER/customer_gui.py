
# ==========================================
# CUSTOMER SEGMENTATION - MODERN AI DASHBOARD
# ==========================================

# Import Tkinter
import tkinter as tk
from tkinter import ttk, messagebox

# Import required libraries
import os
import joblib
import pandas as pd

# Import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ==========================================
# LOAD THE SAVED MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

saved_data = joblib.load(
    os.path.join(BASE_DIR, "customer_model.pkl")
)

kmeans = saved_data["model"]
scaler = saved_data["scaler"]
customer_data = saved_data["customers"]


# ==========================================
# COLOURS
# ==========================================

NAVY = "#14213D"
SIDEBAR = "#101B32"
BLUE = "#3478F6"
LIGHT_BLUE = "#EAF1FF"
BACKGROUND = "#F4F7FC"
WHITE = "#FFFFFF"
TEXT = "#202B40"
MUTED = "#7B879B"
BORDER = "#E5EAF2"
GREEN = "#16A36A"


# ==========================================
# MAIN WINDOW
# ==========================================

root = tk.Tk()

root.title("CustomerIQ | AI Segmentation")
root.geometry("1250x780")
root.minsize(1050, 680)
root.configure(bg=BACKGROUND)


# ==========================================
# STYLE SETTINGS
# ==========================================

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "Treeview",
    background=WHITE,
    foreground=TEXT,
    rowheight=35,
    fieldbackground=WHITE,
    font=("Segoe UI", 10)
)

style.configure(
    "Treeview.Heading",
    background="#EDF2FA",
    foreground=NAVY,
    font=("Segoe UI", 10, "bold"),
    relief="flat"
)

style.map(
    "Treeview",
    background=[("selected", LIGHT_BLUE)],
    foreground=[("selected", NAVY)]
)


# ==========================================
# MAIN LAYOUT
# ==========================================

sidebar = tk.Frame(
    root,
    bg=SIDEBAR,
    width=235
)

sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)


main_area = tk.Frame(
    root,
    bg=BACKGROUND
)

main_area.pack(
    side="right",
    fill="both",
    expand=True
)


# ==========================================
# SIDEBAR HEADER
# ==========================================

logo = tk.Label(
    sidebar,
    text="◈  CustomerIQ",
    bg=SIDEBAR,
    fg=WHITE,
    font=("Segoe UI", 20, "bold")
)

logo.pack(
    anchor="w",
    padx=22,
    pady=(30, 5)
)

subtitle = tk.Label(
    sidebar,
    text="AI CUSTOMER ANALYTICS",
    bg=SIDEBAR,
    fg="#8493AD",
    font=("Segoe UI", 8, "bold")
)

subtitle.pack(
    anchor="w",
    padx=25,
    pady=(0, 40)
)


# ==========================================
# PAGE CONTAINER
# ==========================================

pages = {}

for page_name in ["Dashboard", "Predict Customer", "Cluster Analysis"]:

    page = tk.Frame(
        main_area,
        bg=BACKGROUND
    )

    page.place(
        x=0,
        y=0,
        relwidth=1,
        relheight=1
    )

    pages[page_name] = page


# ==========================================
# NAVIGATION
# ==========================================

def show_page(page_name):

    pages[page_name].tkraise()

    for name, button in navigation_buttons.items():

        if name == page_name:

            button.configure(
                bg="#263B60",
                fg=WHITE
            )

        else:

            button.configure(
                bg=SIDEBAR,
                fg="#A9B6CA"
            )


navigation_buttons = {}


def create_navigation_button(name):

    button = tk.Button(
        sidebar,
        text="   " + name,
        bg=SIDEBAR,
        fg="#A9B6CA",
        activebackground="#263B60",
        activeforeground=WHITE,
        font=("Segoe UI", 11),
        anchor="w",
        relief="flat",
        bd=0,
        cursor="hand2",
        padx=12,
        pady=14,
        command=lambda: show_page(name)
    )

    button.pack(
        fill="x",
        padx=12,
        pady=4
    )

    navigation_buttons[name] = button


create_navigation_button("Dashboard")
create_navigation_button("Predict Customer")
create_navigation_button("Cluster Analysis")


# ==========================================
# SIDEBAR FOOTER
# ==========================================

footer = tk.Frame(
    sidebar,
    bg=SIDEBAR
)

footer.pack(
    side="bottom",
    fill="x",
    padx=22,
    pady=25
)

tk.Label(
    footer,
    text="MACHINE LEARNING MODEL",
    bg=SIDEBAR,
    fg="#8493AD",
    font=("Segoe UI", 8, "bold")
).pack(anchor="w")

tk.Label(
    footer,
    text="K-Means  |  3 Clusters",
    bg=SIDEBAR,
    fg=WHITE,
    font=("Segoe UI", 10)
).pack(anchor="w", pady=5)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def create_heading(parent, title, description):

    tk.Label(
        parent,
        text=title,
        bg=BACKGROUND,
        fg=NAVY,
        font=("Segoe UI", 23, "bold")
    ).pack(anchor="w")

    tk.Label(
        parent,
        text=description,
        bg=BACKGROUND,
        fg=MUTED,
        font=("Segoe UI", 10)
    ).pack(anchor="w", pady=(5, 20))


def create_card(parent, title, value, description):

    card = tk.Frame(
        parent,
        bg=WHITE,
        highlightbackground=BORDER,
        highlightthickness=1
    )

    card.pack(
        side="left",
        fill="both",
        expand=True,
        padx=(0, 15)
    )

    tk.Label(
        card,
        text=title.upper(),
        bg=WHITE,
        fg=MUTED,
        font=("Segoe UI", 9, "bold")
    ).pack(anchor="w", padx=20, pady=(20, 8))

    tk.Label(
        card,
        text=value,
        bg=WHITE,
        fg=NAVY,
        font=("Segoe UI", 24, "bold")
    ).pack(anchor="w", padx=20)

    tk.Label(
        card,
        text=description,
        bg=WHITE,
        fg=GREEN,
        font=("Segoe UI", 9)
    ).pack(anchor="w", padx=20, pady=(5, 20))

    return card


def create_chart(parent, figure):

    canvas = FigureCanvasTkAgg(
        figure,
        master=parent
    )

    canvas.draw()

    canvas.get_tk_widget().pack(
        fill="both",
        expand=True
    )

    return canvas


# ==========================================
# DASHBOARD PAGE
# ==========================================

dashboard = pages["Dashboard"]

dashboard_content = tk.Frame(
    dashboard,
    bg=BACKGROUND
)

dashboard_content.pack(
    fill="both",
    expand=True,
    padx=35,
    pady=30
)

create_heading(
    dashboard_content,
    "Dashboard",
    "Overview of your AI-powered customer segmentation."
)


# ------------------------------------------
# STATISTICS
# ------------------------------------------

total_customers = len(customer_data)

total_clusters = customer_data["Cluster"].nunique()

average_spending = customer_data["TotalSpending"].mean()


stats_frame = tk.Frame(
    dashboard_content,
    bg=BACKGROUND
)

stats_frame.pack(
    fill="x",
    pady=(0, 25)
)


create_card(
    stats_frame,
    "Total Customers",
    f"{total_customers:,}",
    "Customers analysed"
)

create_card(
    stats_frame,
    "Customer Groups",
    str(total_clusters),
    "K-Means clusters"
)

create_card(
    stats_frame,
    "Average Spending",
    f"{average_spending:,.2f}",
    "Average customer value"
)


# ------------------------------------------
# DASHBOARD CHARTS
# ------------------------------------------

chart_area = tk.Frame(
    dashboard_content,
    bg=BACKGROUND
)

chart_area.pack(
    fill="both",
    expand=True
)


# Customer distribution

distribution_card = tk.Frame(
    chart_area,
    bg=WHITE,
    highlightbackground=BORDER,
    highlightthickness=1
)

distribution_card.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(0, 10)
)


tk.Label(
    distribution_card,
    text="Customer Distribution",
    bg=WHITE,
    fg=NAVY,
    font=("Segoe UI", 13, "bold")
).pack(anchor="w", padx=20, pady=15)


counts = customer_data["Cluster"].value_counts().sort_index()

fig1 = Figure(
    figsize=(5, 3.5),
    dpi=100,
    facecolor=WHITE
)

ax1 = fig1.add_subplot(111)

ax1.pie(
    counts.values,
    labels=[f"Cluster {i}" for i in counts.index],
    autopct="%1.1f%%",
    startangle=90,
    colors=["#3478F6", "#16A36A", "#F4A340"],
    wedgeprops={"width": 0.45}
)

ax1.set_title("Customers in Each Cluster")

fig1.tight_layout()

create_chart(distribution_card, fig1)


# Spending chart

spending_card = tk.Frame(
    chart_area,
    bg=WHITE,
    highlightbackground=BORDER,
    highlightthickness=1
)

spending_card.pack(
    side="right",
    fill="both",
    expand=True,
    padx=(10, 0)
)


tk.Label(
    spending_card,
    text="Average Spending by Cluster",
    bg=WHITE,
    fg=NAVY,
    font=("Segoe UI", 13, "bold")
).pack(anchor="w", padx=20, pady=15)


cluster_means = customer_data.groupby("Cluster").mean()

fig2 = Figure(
    figsize=(5, 3.5),
    dpi=100,
    facecolor=WHITE
)

ax2 = fig2.add_subplot(111)

ax2.bar(
    cluster_means.index.astype(str),
    cluster_means["TotalSpending"],
    color=["#3478F6", "#16A36A", "#F4A340"]
)

ax2.set_xlabel("Customer Cluster")
ax2.set_ylabel("Average Spending")
ax2.set_title("Spending Comparison")

ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig2.tight_layout()

create_chart(spending_card, fig2)


# ==========================================
# PREDICT CUSTOMER PAGE
# ==========================================

prediction_page = pages["Predict Customer"]

prediction_content = tk.Frame(
    prediction_page,
    bg=BACKGROUND
)

prediction_content.pack(
    fill="both",
    expand=True,
    padx=35,
    pady=30
)

create_heading(
    prediction_content,
    "Predict Customer",
    "Enter customer purchasing information to identify their segment."
)


prediction_card = tk.Frame(
    prediction_content,
    bg=WHITE,
    highlightbackground=BORDER,
    highlightthickness=1
)

prediction_card.pack(
    fill="x",
    padx=5,
    pady=10
)


tk.Label(
    prediction_card,
    text="CUSTOMER INFORMATION",
    bg=WHITE,
    fg=NAVY,
    font=("Segoe UI", 13, "bold")
).pack(anchor="w", padx=25, pady=(25, 5))


tk.Label(
    prediction_card,
    text="Provide the customer's purchasing details below.",
    bg=WHITE,
    fg=MUTED,
    font=("Segoe UI", 10)
).pack(anchor="w", padx=25, pady=(0, 20))


# Input fields

input_entries = {}


def create_input(label, description):

    field = tk.Frame(
        prediction_card,
        bg=WHITE
    )

    field.pack(
        fill="x",
        padx=25,
        pady=9
    )

    tk.Label(
        field,
        text=label,
        bg=WHITE,
        fg=TEXT,
        font=("Segoe UI", 10, "bold")
    ).pack(anchor="w")

    tk.Label(
        field,
        text=description,
        bg=WHITE,
        fg=MUTED,
        font=("Segoe UI", 9)
    ).pack(anchor="w", pady=(2, 5))

    entry = tk.Entry(
        field,
        font=("Segoe UI", 12),
        relief="flat",
        bg="#F1F4F9",
        fg=TEXT,
        insertbackground=TEXT
    )

    entry.pack(
        fill="x",
        ipady=10
    )

    input_entries[label] = entry


create_input(
    "Total Orders",
    "Number of unique orders made by the customer."
)

create_input(
    "Total Quantity",
    "Total number of products purchased."
)

create_input(
    "Total Spending",
    "Total amount spent by the customer."
)


# Prediction result

result_card = tk.Frame(
    prediction_content,
    bg=LIGHT_BLUE
)

result_card.pack(
    fill="x",
    padx=5,
    pady=20
)


result_title = tk.Label(
    result_card,
    text="PREDICTION RESULT",
    bg=LIGHT_BLUE,
    fg=BLUE,
    font=("Segoe UI", 10, "bold")
)

result_title.pack(
    anchor="w",
    padx=20,
    pady=(15, 5)
)


result_label = tk.Label(
    result_card,
    text="Your predicted customer group will appear here.",
    bg=LIGHT_BLUE,
    fg=NAVY,
    font=("Segoe UI", 13, "bold"),
    wraplength=700
)

result_label.pack(
    anchor="w",
    padx=20,
    pady=(0, 15)
)


# ------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------

def predict_customer():

    try:

        orders = float(input_entries["Total Orders"].get())
        quantity = float(input_entries["Total Quantity"].get())
        spending = float(input_entries["Total Spending"].get())

        if orders <= 0 or quantity <= 0 or spending < 0:

            messagebox.showwarning(
                "Invalid Input",
                "Orders and quantity must be greater than zero. Spending cannot be negative."
            )

            return

        # Create input using the original feature names
        input_data = pd.DataFrame(
            [[orders, quantity, spending]],
            columns=[
                "TotalOrders",
                "TotalQuantity",
                "TotalSpending"
            ]
        )

        # Scale the customer information
        scaled_input = scaler.transform(input_data)

        # Predict the customer cluster
        prediction = kmeans.predict(scaled_input)[0]

        # Get the average characteristics of that cluster
        cluster_info = customer_data[
            customer_data["Cluster"] == prediction
        ][[
            "TotalOrders",
            "TotalQuantity",
            "TotalSpending"
        ]].mean()

        result_label.configure(
            text=(
                f"Customer assigned to Cluster {prediction}\n\n"
                f"Average orders: {cluster_info['TotalOrders']:,.2f}\n"
                f"Average quantity: {cluster_info['TotalQuantity']:,.2f}\n"
                f"Average spending: {cluster_info['TotalSpending']:,.2f}"
            )
        )

    except ValueError:

        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numerical values in all fields."
        )


# Predict button

predict_button = tk.Button(
    prediction_card,
    text="Analyse Customer  →",
    command=predict_customer,
    bg=BLUE,
    fg=WHITE,
    activebackground="#245DC5",
    activeforeground=WHITE,
    font=("Segoe UI", 11, "bold"),
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=12
)

predict_button.pack(
    anchor="w",
    padx=25,
    pady=(15, 25)
)


# ==========================================
# CLUSTER ANALYSIS PAGE
# ==========================================

analysis_page = pages["Cluster Analysis"]

analysis_content = tk.Frame(
    analysis_page,
    bg=BACKGROUND
)

analysis_content.pack(
    fill="both",
    expand=True,
    padx=35,
    pady=30
)

create_heading(
    analysis_content,
    "Cluster Analysis",
    "Explore the characteristics of the three customer groups."
)


# ------------------------------------------
# CLUSTER TABLE
# ------------------------------------------

table_card = tk.Frame(
    analysis_content,
    bg=WHITE,
    highlightbackground=BORDER,
    highlightthickness=1
)

table_card.pack(
    fill="x",
    pady=(0, 20)
)


tk.Label(
    table_card,
    text="CUSTOMER GROUP COMPARISON",
    bg=WHITE,
    fg=NAVY,
    font=("Segoe UI", 12, "bold")
).pack(anchor="w", padx=20, pady=15)


table = ttk.Treeview(
    table_card,
    columns=(
        "Cluster",
        "Customers",
        "Orders",
        "Quantity",
        "Spending"
    ),
    show="headings",
    height=4
)


table.heading("Cluster", text="Cluster")
table.heading("Customers", text="Customers")
table.heading("Orders", text="Avg. Orders")
table.heading("Quantity", text="Avg. Quantity")
table.heading("Spending", text="Avg. Spending")


table.column("Cluster", width=100, anchor="center")
table.column("Customers", width=120, anchor="center")
table.column("Orders", width=120, anchor="center")
table.column("Quantity", width=140, anchor="center")
table.column("Spending", width=160, anchor="center")


table.pack(
    fill="x",
    padx=20,
    pady=(0, 20)
)


for cluster in sorted(customer_data["Cluster"].unique()):

    cluster_customers = customer_data[
        customer_data["Cluster"] == cluster
    ]

    averages = cluster_customers[
        ["TotalOrders", "TotalQuantity", "TotalSpending"]
    ].mean()

    table.insert(
        "",
        "end",
        values=(
            f"Cluster {cluster}",
            len(cluster_customers),
            f"{averages['TotalOrders']:,.2f}",
            f"{averages['TotalQuantity']:,.2f}",
            f"{averages['TotalSpending']:,.2f}"
        )
    )


# ------------------------------------------
# CLUSTER SCATTER PLOT
# ------------------------------------------

plot_card = tk.Frame(
    analysis_content,
    bg=WHITE,
    highlightbackground=BORDER,
    highlightthickness=1
)

plot_card.pack(
    fill="both",
    expand=True
)


tk.Label(
    plot_card,
    text="CUSTOMER SEGMENTATION VISUALISATION",
    bg=WHITE,
    fg=NAVY,
    font=("Segoe UI", 12, "bold")
).pack(anchor="w", padx=20, pady=15)


fig3 = Figure(
    figsize=(8, 4),
    dpi=100,
    facecolor=WHITE
)

ax3 = fig3.add_subplot(111)

cluster_colours = ["#3478F6", "#16A36A", "#F4A340"]

for cluster in sorted(customer_data["Cluster"].unique()):

    cluster_points = customer_data[
        customer_data["Cluster"] == cluster
    ]

    ax3.scatter(
        cluster_points["TotalOrders"],
        cluster_points["TotalSpending"],
        label=f"Cluster {cluster}",
        alpha=0.6,
        s=25,
        color=cluster_colours[cluster % len(cluster_colours)]
    )


ax3.set_xscale("log")
ax3.set_yscale("log")

ax3.set_xlabel("Total Orders")
ax3.set_ylabel("Total Spending")

ax3.set_title("Customer Groups by Orders and Spending")

ax3.legend()

ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)

fig3.tight_layout()

create_chart(plot_card, fig3)


# ==========================================
# START APPLICATION
# ==========================================

show_page("Dashboard")

root.mainloop()

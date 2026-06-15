"""
Lab Work 2: Interactive Dashboard - Smart Greenhouse (Variant 6)
Tkinter + Matplotlib + Seaborn + Pandas
New: adaptive label formatting, top-N row limit, sort field selector
"""

import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# ─────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NPY_FILE   = os.path.join(SCRIPT_DIR, "final_data.npy")

plt.rcParams["font.sans-serif"]    = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", palette="muted")

VARIANT_NUMBER = 6

# ─────────────────────────────────────────────────────────
# GLOBALS
# ─────────────────────────────────────────────────────────
df_raw        = None
df_work       = None
fig           = None
canvas        = None
current_chart = "line"

# ── widget handles (set in build_gui) ──
zone_cb      = None
pump_cb      = None
agg_var      = None
soil_min_var = None
soil_max_var = None
status_var   = None
topn_var     = None      # IntVar  – how many rows/groups to show
sort_col_cb  = None      # Combobox – which column to sort by
sort_dir_var = None      # StringVar – "desc" / "asc"

# ─────────────────────────────────────────────────────────
# ADAPTIVE LABEL HELPER
# ─────────────────────────────────────────────────────────
def adaptive_fmt(value, n_bars):
    """
    Return a string label whose precision shrinks as the chart gets crowded.
    - <= 8 bars  : 2 decimal places
    - <= 16 bars : 1 decimal place
    - > 16 bars  : integer only
    """
    if n_bars <= 8:
        return f"{value:.2f}"
    elif n_bars <= 16:
        return f"{value:.1f}"
    else:
        return f"{value:.0f}"


def adaptive_fontsize(n_bars):
    """Font size for bar labels, shrinks with more bars."""
    if n_bars <= 6:
        return 9
    elif n_bars <= 12:
        return 8
    else:
        return 6


def smart_label_bars(ax, patches, n_bars):
    """
    Annotate bars only when they are wide enough to read.
    Skip labels whose bar is narrower than 3% of the axes width.
    """
    ax_width = ax.get_xlim()[1] - ax.get_xlim()[0]
    fs = adaptive_fontsize(n_bars)
    for bar in patches:
        h = bar.get_height()
        if h == 0:
            continue
        bar_w = bar.get_width()
        # skip if bar too narrow (scatter artifacts from seaborn padding)
        if ax_width > 0 and bar_w / ax_width < 0.01:
            continue
        label = adaptive_fmt(h, n_bars)
        ax.annotate(
            label,
            xy=(bar.get_x() + bar_w / 2, h),
            ha="center", va="bottom",
            fontsize=fs, clip_on=True
        )

# ─────────────────────────────────────────────────────────
# STAGE 0: Load + enrich
# ─────────────────────────────────────────────────────────
def load_data():
    global df_raw
    arr    = np.load(NPY_FILE)
    df_raw = pd.DataFrame(arr)

    df_raw["datetime"]    = pd.to_datetime(df_raw["ts"], unit="s")
    df_raw["hour"]        = df_raw["datetime"].dt.hour
    dow_map = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
    df_raw["day_of_week"] = df_raw["datetime"].dt.dayofweek.map(dow_map).astype("category")
    df_raw["soil_level"]  = pd.cut(
        df_raw["soil"], bins=[0,30,60,100], labels=["Dry","Normal","Wet"]
    ).astype("category")
    df_raw["light_cat"]   = pd.qcut(
        df_raw["light"], q=4, labels=["Q1-Low","Q2-Med","Q3-High","Q4-Peak"]
    ).astype("category")
    df_raw["pump_label"]  = df_raw["pump"].map({0:"OFF",1:"ON"}).astype("category")
    df_raw["zone_id"]     = df_raw["zone_id"].astype(int)
    print(f"Loaded {len(df_raw)} rows, {len(df_raw.columns)} columns.")

# ─────────────────────────────────────────────────────────
# STAGE 2: Preprocessing
# ─────────────────────────────────────────────────────────
def preprocess_data(zone_filter="All", pump_filter="All", soil_min=0, soil_max=100):
    global df_work
    df = df_raw.copy()

    if zone_filter != "All":
        df = df.loc[df["zone_id"] == int(zone_filter)].copy()
    if pump_filter == "ON":
        df = df.loc[df["pump"] == 1].copy()
    elif pump_filter == "OFF":
        df = df.loc[df["pump"] == 0].copy()

    df = df.loc[(df["soil"] >= soil_min) & (df["soil"] <= soil_max)].copy()

    for z in df["zone_id"].unique():
        mask = df["zone_id"] == z
        vals = df.loc[mask, "co2"]
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        df.loc[mask, "co2"] = vals.clip(q1 - 1.5*iqr, q3 + 1.5*iqr)

    df["light_smooth"] = df["light"].rolling(window=10, min_periods=1).mean()

    for col in ["day_of_week","soil_level","light_cat","pump_label"]:
        if col in df.columns:
            df[col] = df[col].astype("category")

    df_work = df
    return df_work

# ─────────────────────────────────────────────────────────
# DISPLAY CONTROL HELPERS
# ─────────────────────────────────────────────────────────
def get_agg():
    return agg_var.get()

def get_topn():
    """Return the top-N limit chosen by user (0 = no limit)."""
    try:
        return int(topn_var.get())
    except Exception:
        return 0

def get_sort_col():
    return sort_col_cb.get() if sort_col_cb else "co2"

def get_sort_dir():
    return sort_dir_var.get() if sort_dir_var else "desc"

def apply_topn_sort(df, value_col):
    """
    Sort df by value_col according to current sort direction,
    then keep only top-N rows if a limit is set.
    """
    ascending = (get_sort_dir() == "asc")
    df = df.sort_values(by=value_col, ascending=ascending)
    n = get_topn()
    if n > 0:
        df = df.head(n)
    return df

def clear_figure():
    fig.clear()

# ─────────────────────────────────────────────────────────
# STAGE 4: Chart drawing
# ─────────────────────────────────────────────────────────
def plot_line():
    global current_chart
    current_chart = "line"
    clear_figure()
    if df_work is None or df_work.empty:
        canvas.draw_idle(); return

    ax  = fig.add_subplot(111)
    agg = get_agg()
    sort_col = get_sort_col()   # "co2" or "light"

    grp = df_work.groupby("hour").agg(
        co2=("co2", agg),
        light=("light_smooth", agg),
    ).reset_index()

    # sort + limit
    sort_key = "co2" if sort_col not in ("light",) else "light"
    grp = apply_topn_sort(grp, sort_key)
    grp = grp.sort_values("hour")   # restore time order after slicing

    n_pts   = len(grp)
    c1, c2  = "#2196F3", "#FF9800"
    ms      = max(2, 6 - n_pts // 6)   # adaptive marker size

    ax.plot(grp["hour"], grp["co2"],   marker="o", color=c1,
            linewidth=2, label=f"CO2 ({agg})", markersize=ms)
    ax2 = ax.twinx()
    ax2.plot(grp["hour"], grp["light"], marker="s", color=c2,
             linewidth=2, label=f"Light ({agg})", markersize=ms, linestyle="--")

    # adaptive point labels (only if few enough points)
    if n_pts <= 14:
        fs = adaptive_fontsize(n_pts)
        for _, row in grp.iterrows():
            ax.annotate(adaptive_fmt(row["co2"], n_pts),
                        (row["hour"], row["co2"]),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=fs, color=c1)

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("CO2 (ppm)", color=c1)
    ax2.set_ylabel("Light (lux)", color=c2)
    ax.set_title(f"CO2 & Light by Hour  [{agg}]  (n={n_pts} points)")
    ax.tick_params(axis="y", labelcolor=c1)
    ax2.tick_params(axis="y", labelcolor=c2)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    canvas.draw_idle()


def plot_bar():
    global current_chart
    current_chart = "bar"
    clear_figure()
    if df_work is None or df_work.empty:
        canvas.draw_idle(); return

    ax  = fig.add_subplot(111)
    agg = get_agg()
    sort_col = get_sort_col()

    # numeric columns available for bar grouping
    SORT_COLS = {"soil": "soil", "co2": "co2", "light": "light"}
    val_col = SORT_COLS.get(sort_col, "soil")

    grp = df_work.groupby("zone_id")[val_col].agg(agg).reset_index()
    grp.columns = ["zone_id", "val"]

    # sort + top-N
    grp = apply_topn_sort(grp, "val")
    n_bars = len(grp)

    palette = sns.color_palette("Blues_d", n_bars)
    sns.barplot(data=grp, x="zone_id", y="val", palette=palette, ax=ax, width=0.6)

    ax.set_xlabel("Zone ID")
    ax.set_ylabel(f"{val_col.capitalize()} ({agg})")
    ax.set_title(f"{val_col.capitalize()} by Zone  [{agg}]  (top {n_bars})")

    # adaptive labels on bars
    smart_label_bars(ax, ax.patches, n_bars)

    # rotate x labels when many bars
    if n_bars > 8:
        ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    canvas.draw_idle()


def plot_scatter():
    global current_chart
    current_chart = "scatter"
    clear_figure()
    if df_work is None or df_work.empty:
        canvas.draw_idle(); return

    ax       = fig.add_subplot(111)
    sort_col = get_sort_col()
    n_limit  = get_topn()

    df_s = df_work.copy()

    # sort by chosen column, then take top-N rows if requested
    VALID = {"co2","soil","light","light_smooth"}
    sc = sort_col if sort_col in VALID else "co2"
    ascending = (get_sort_dir() == "asc")
    df_s = df_s.sort_values(sc, ascending=ascending)
    if n_limit > 0:
        df_s = df_s.head(n_limit)

    # never plot more than 1500 points for performance
    df_s = df_s.sample(min(1500, len(df_s)), random_state=42) if len(df_s) > 1500 else df_s

    sns.scatterplot(
        data=df_s, x="co2", y="soil",
        hue="soil_level", style="pump_label",
        palette={"Dry":"#e74c3c","Normal":"#2ecc71","Wet":"#3498db"},
        alpha=0.65, s=35, ax=ax
    )
    ax.set_xlabel("CO2 (ppm)")
    ax.set_ylabel("Soil Moisture (%)")
    ax.set_title(f"CO2 vs Soil  (sorted by {sc}, n={len(df_s)})")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    canvas.draw_idle()


def plot_heatmap():
    global current_chart
    current_chart = "heatmap"
    clear_figure()
    if df_work is None or df_work.empty:
        canvas.draw_idle(); return

    ax       = fig.add_subplot(111)
    sort_col = get_sort_col()
    n_limit  = get_topn()

    df_c = df_work.copy()
    df_c["hour_bin"] = pd.cut(df_c["hour"], bins=6,
                               labels=["0-4","4-8","8-12","12-16","16-20","20-24"])

    # choose pivot value column
    VALID = {"co2","soil","light"}
    val_col = sort_col if sort_col in VALID else "co2"

    pivot = df_c.pivot_table(values=val_col, index="zone_id",
                              columns="hour_bin", aggfunc="mean")

    # sort rows by row-mean, apply top-N
    row_means = pivot.mean(axis=1).sort_values(ascending=(get_sort_dir()=="asc"))
    if n_limit > 0:
        row_means = row_means.head(n_limit)
    pivot = pivot.loc[row_means.index]

    n_rows = len(pivot)
    # adaptive: hide annot if too many rows
    annot  = n_rows <= 20
    fs_ann = adaptive_fontsize(n_rows)

    sns.heatmap(pivot, annot=annot, fmt=".0f", cmap="YlOrRd",
                linewidths=0.5, ax=ax,
                annot_kws={"size": fs_ann},
                cbar_kws={"label": val_col})
    ax.set_title(f"Mean {val_col} by Zone x Time  (top {n_rows} zones)")
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Zone ID")
    fig.tight_layout()
    canvas.draw_idle()


def redraw_current():
    {"line": plot_line, "bar": plot_bar,
     "scatter": plot_scatter, "heatmap": plot_heatmap
     }.get(current_chart, plot_line)()

# ─────────────────────────────────────────────────────────
# STAGE 5: Callbacks
# ─────────────────────────────────────────────────────────
def refresh_data():
    global df_work
    df_work = preprocess_data(
        zone_cb.get(), pump_cb.get(),
        soil_min_var.get(), soil_max_var.get()
    )
    status_var.set(f"Rows after filter: {len(df_work)}")
    redraw_current()


def export_plot():
    fp = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG image","*.png"),("PDF document","*.pdf")]
    )
    if fp:
        fig.savefig(fp, dpi=300, bbox_inches="tight")
        messagebox.showinfo("Export", f"Saved:\n{fp}")


def on_ctrl_change(*_):
    redraw_current()

# ─────────────────────────────────────────────────────────
# STAGE 3: Build GUI
# ─────────────────────────────────────────────────────────
def build_gui():
    global fig, canvas
    global zone_cb, pump_cb, agg_var, soil_min_var, soil_max_var
    global status_var, topn_var, sort_col_cb, sort_dir_var

    root = tk.Tk()
    root.title(f"Dashboard: Smart Greenhouse  (Variant {VARIANT_NUMBER})")
    root.geometry("1150x770")
    root.configure(bg="#f0f2f5")

    # ── Title bar ──
    tk.Label(root, text="Smart Greenhouse Analytics Dashboard",
             font=("Arial",14,"bold"), bg="#1a73e8", fg="white", pady=6
             ).pack(fill=tk.X)

    content = tk.Frame(root, bg="#f0f2f5")
    content.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

    # ── SIDEBAR ──
    sidebar = tk.Frame(content, bg="#e8ecf1", width=210, relief=tk.GROOVE, bd=1)
    sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0,6))
    sidebar.pack_propagate(False)

    def sec(text):
        tk.Label(sidebar, text=text, font=("Arial",9,"bold"),
                 bg="#c5cdd8", anchor="w", padx=6, pady=3).pack(fill=tk.X, pady=(8,2))

    # ── FILTERS ──
    sec("FILTERS")
    tk.Label(sidebar, text="Zone:", bg="#e8ecf1", anchor="w").pack(fill=tk.X, padx=8)
    zone_vals = ["All"] + sorted(df_raw["zone_id"].unique().tolist())
    zone_cb = ttk.Combobox(sidebar, values=[str(v) for v in zone_vals],
                            state="readonly", width=17)
    zone_cb.set("All"); zone_cb.pack(padx=8, pady=2)

    tk.Label(sidebar, text="Pump:", bg="#e8ecf1", anchor="w").pack(fill=tk.X, padx=8)
    pump_cb = ttk.Combobox(sidebar, values=["All","ON","OFF"],
                            state="readonly", width=17)
    pump_cb.set("All"); pump_cb.pack(padx=8, pady=2)

    tk.Label(sidebar, text="Soil min (%):", bg="#e8ecf1", anchor="w").pack(fill=tk.X, padx=8)
    soil_min_var = tk.DoubleVar(value=0)
    tk.Scale(sidebar, from_=0, to=95, orient=tk.HORIZONTAL,
             variable=soil_min_var, bg="#e8ecf1", length=170, resolution=1
             ).pack(padx=4)

    tk.Label(sidebar, text="Soil max (%):", bg="#e8ecf1", anchor="w").pack(fill=tk.X, padx=8)
    soil_max_var = tk.DoubleVar(value=100)
    tk.Scale(sidebar, from_=5, to=100, orient=tk.HORIZONTAL,
             variable=soil_max_var, bg="#e8ecf1", length=170, resolution=1
             ).pack(padx=4)

    # ── DISPLAY CONTROLS ──
    sec("DISPLAY CONTROLS")

    # Top-N
    tk.Label(sidebar, text="Show top N rows (0=all):", bg="#e8ecf1",
             anchor="w", wraplength=170).pack(fill=tk.X, padx=8)
    topn_var = tk.IntVar(value=0)
    topn_spin = tk.Spinbox(sidebar, from_=0, to=500, textvariable=topn_var,
                            width=7, command=on_ctrl_change)
    topn_spin.pack(padx=8, pady=2, anchor="w")

    # Sort column
    tk.Label(sidebar, text="Sort by:", bg="#e8ecf1", anchor="w").pack(fill=tk.X, padx=8)
    SORT_COLS = ["co2", "soil", "light", "zone_id", "hour"]
    sort_col_cb = ttk.Combobox(sidebar, values=SORT_COLS, state="readonly", width=17)
    sort_col_cb.set("co2")
    sort_col_cb.pack(padx=8, pady=2)
    sort_col_cb.bind("<<ComboboxSelected>>", on_ctrl_change)

    # Sort direction
    tk.Label(sidebar, text="Sort direction:", bg="#e8ecf1", anchor="w").pack(fill=tk.X, padx=8)
    sort_dir_var = tk.StringVar(value="desc")
    dir_frame = tk.Frame(sidebar, bg="#e8ecf1")
    dir_frame.pack(anchor="w", padx=10)
    tk.Radiobutton(dir_frame, text="Descending", variable=sort_dir_var,
                   value="desc", command=on_ctrl_change, bg="#e8ecf1").pack(anchor="w")
    tk.Radiobutton(dir_frame, text="Ascending",  variable=sort_dir_var,
                   value="asc",  command=on_ctrl_change, bg="#e8ecf1").pack(anchor="w")

    # ── AGGREGATION ──
    sec("AGGREGATION")
    agg_var = tk.StringVar(value="mean")
    for lbl, val in [("Mean","mean"),("Median","median"),("Sum","sum")]:
        tk.Radiobutton(sidebar, text=lbl, variable=agg_var, value=val,
                       command=on_ctrl_change, bg="#e8ecf1").pack(anchor="w", padx=12)

    # ── CHART TYPE ──
    sec("CHART TYPE")
    for txt, cmd in [
        ("Line  (CO2 / Light)",  plot_line),
        ("Bar   (by Zone)",       plot_bar),
        ("Scatter (CO2 / Soil)",  plot_scatter),
        ("Heatmap (Zone x Time)", plot_heatmap),
    ]:
        tk.Button(sidebar, text=txt, command=cmd, width=21, anchor="w", padx=6,
                  relief=tk.FLAT, bg="#dce3ed",
                  activebackground="#b3c1d4").pack(padx=6, pady=2)

    # ── ACTIONS ──
    sec("ACTIONS")
    tk.Button(sidebar, text="Apply Filters", command=refresh_data,
              bg="#1a73e8", fg="white", width=21, relief=tk.FLAT
              ).pack(padx=6, pady=3)
    tk.Button(sidebar, text="Export Plot", command=export_plot,
              bg="#34a853", fg="white", width=21, relief=tk.FLAT
              ).pack(padx=6, pady=3)

    # ── PLOT AREA ──
    plot_area = tk.Frame(content, bg="white", relief=tk.SUNKEN, bd=1)
    plot_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    fig = plt.Figure(figsize=(8, 5.5), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=plot_area)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    toolbar = NavigationToolbar2Tk(canvas, plot_area)
    toolbar.update()
    toolbar.pack(side=tk.TOP, fill=tk.X)

    # ── STATUS BAR ──
    status_var = tk.StringVar(value="Ready")
    tk.Label(root, textvariable=status_var, bd=1, relief=tk.SUNKEN,
             anchor="w", bg="#e0e0e0", font=("Arial",8)
             ).pack(fill=tk.X, side=tk.BOTTOM)

    return root

# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_data()
    preprocess_data()
    root = build_gui()
    plot_line()
    status_var.set(f"Loaded {len(df_raw)} rows | showing {len(df_work)} after filter")
    root.mainloop()
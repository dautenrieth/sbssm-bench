import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from itertools import product, combinations

import matplotlib as mpl

mpl.rcParams.update({
    # Embed TrueType fonts (Type 42) in PDF/PS(EPS)
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    # Optional: use a serif font closer to IEEE style (if available)
    # "font.family": "serif",
    # "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
})

# Active export formats
export_formats = ["png", "svg"] # ["png", "pdf", "eps", "svg"]

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
})

def plot_3d_surface(df, x_col, y_col, z_col, x_label, y_label, z_label, filename, show_title = False, show_colorbar=False, label_colorbar=False):
    """
    Create and save a 3D surface plot.

    Expects uniquely identifiable (x, y) pairs without aggregation.

    Parameters
    ----------
    df       : pandas.DataFrame
        Filtered DataFrame (one set of fixed parameters).
    x_col    : str
        Column name used for X.
    y_col    : str
        Column name used for Y.
    z_col    : str
        Column name used for Z (surface height).
    x_label  : str
        Display label for X axis (can differ from x_col).
    y_label  : str
        Display label for Y axis (can differ from y_col).
    z_label  : str
        Display label for Z axis (can differ from z_col).
    filename : str
        Output path for the saved plot.
    """
    # Pivot the data into a 2D grid: rows = y values, cols = x values, values = z
    try:
        pivot_df = df.pivot(index=y_col, columns=x_col, values=z_col)
    except ValueError as e:
        print(f"Pivoting failed: {e}")
        print(f"Make sure each combination of {x_col} and {y_col} is unique (no duplicates).")
        return

    if pivot_df.empty:
        print(f"No data for plot {filename}, skipping...")
        return

    # Build meshgrid for surface plotting
    X_vals = pivot_df.columns.values
    Y_vals = pivot_df.index.values
    X, Y = np.meshgrid(X_vals, Y_vals)
    Z = pivot_df.values

    # Create plot
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')

    # Axis labels (custom display labels)
    ax.set_xlabel(x_label, labelpad=10)
    ax.set_ylabel(y_label, labelpad=10)
    ax.set_zlabel(z_label, labelpad=12)
    ax.zaxis.set_tick_params(pad=5)

    # Colorbar uses the same label as Z
    if show_colorbar:
        cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
        if label_colorbar:
            cbar.set_label(z_label)

    # Use display labels in the title, keep raw z_col in case you want to know what was plotted
    if show_title == True:
        plt.title(f"{z_label} Surface Plot: {z_col} as a function of {x_label} and {y_label}")

    plt.tight_layout()
    base = os.path.splitext(filename)[0]  # strip .png
    
    for fmt in export_formats:
        if fmt == "png":
            plt.savefig(filename, dpi=600, bbox_inches="tight", pad_inches=0.5)
        else:
            plt.savefig(base + f".{fmt}", format=fmt, bbox_inches="tight", pad_inches=0.5)
    
    plt.close()
    print(f"Saved plot: {base} ({'/'.join(export_formats)})")


def main():
    folder_path = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(folder_path, "parameters_and_results.csv"))

    input_params = ["os_speed", "ts_speed", "os_maneuverability", "ts_maneuverability"]
    output_params = ["ttc", "metric", "fuzzy"]

    labels = {
        "os_speed": r"Own-ship speed, $v_{\mathrm{OS}}$ (m/s)",
        "ts_speed": r"Target-ship speed, $v_{\mathrm{TS}}$ (m/s)",
        "os_maneuverability": r"Own-ship maneuverability, $m_{\mathrm{OS}}$ (°/min)",
        "ts_maneuverability": r"Target-ship maneuverability, $m_{\mathrm{TS}}$ (°/min)",
        "ttc": r"Time to collision, TTC (s)",
        "metric": r"Ship-domain overlap , $R$ (–)",
        "fuzzy": r"Fuzzy estimate, $\mu$ (–)",
    }

    output_dir = os.path.join(folder_path, "plots")
    os.makedirs(output_dir, exist_ok=True)

    # Loop over all unordered pairs of input parameters
    for x_param, y_param in combinations(input_params, 2):

        # The rest are fixed
        fixed_params = [p for p in input_params if p not in (x_param, y_param)]

        # Unique values for the fixed params
        unique_values = {p: sorted(df[p].unique()) for p in fixed_params}
        fixed_combos = list(product(*[unique_values[p] for p in fixed_params]))

        print(f"\nX: {x_param} | Y: {y_param} | Fixed: {fixed_params} "
              f"| #fixed-combos: {len(fixed_combos)}")

        for combo in fixed_combos:
            fixed_values = dict(zip(fixed_params, combo))

            df_filtered = df
            for p, v in fixed_values.items():
                df_filtered = df_filtered[df_filtered[p] == v]

            if df_filtered.empty:
                continue

            for z_param in output_params:
                x_label = labels.get(x_param, x_param)
                y_label = labels.get(y_param, y_param)
                z_label = labels.get(z_param, z_param)

                suffix = "_".join(f"{p}_{fixed_values[p]}" for p in fixed_params)

                filename = os.path.join(
                    output_dir,
                    f"Example1_plot_{z_param}_{x_param}_{y_param}__{suffix}.png"
                )

                plot_3d_surface(
                    df_filtered,
                    x_param, y_param, z_param,
                    x_label, y_label, z_label,
                    filename
                )


if __name__ == "__main__":
    main()
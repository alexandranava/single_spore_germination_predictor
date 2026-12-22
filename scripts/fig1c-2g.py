import pandas as pd
import yaml
import seaborn as sns
from matplotlib.ticker import FixedLocator
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

def plot_traces_neighboring(
    df,
    box_size=150,
    n_spores=3,
    random_seed=4,
    intensity_col='phc',
    time_col='hour',
    x_col='centroid-1',
    y_col='centroid-0',
    normalize=False
):

    spores = (
        df.sort_values(time_col)
        .groupby('label')[[x_col, y_col]]
        .first()
        .dropna()
    )

    rng = np.random.default_rng(random_seed)
    labels = rng.permutation(spores.index.to_numpy())

    selected_labels = None
    selected_box = None

    # Find a box containing at least n_spores
    for label in labels:
        x, y = spores.loc[label, [x_col, y_col]]

        x_min = x - box_size / 2
        x_max = x + box_size / 2
        y_min = y - box_size / 2
        y_max = y + box_size / 2

        neighbors = spores[
            spores[x_col].between(x_min, x_max)
            & spores[y_col].between(y_min, y_max)
        ].copy()

        if len(neighbors) >= n_spores:
            neighbors['distance'] = np.sqrt(
                (neighbors[x_col] - x)**2
                + (neighbors[y_col] - y)**2
            )

            selected_labels = (
                neighbors.nsmallest(n_spores, 'distance')
                .index.to_numpy()
            )

            # Center the box around the three selected spores
            selected_coords = spores.loc[selected_labels]

            center_x = selected_coords[x_col].mean()
            center_y = selected_coords[y_col].mean()

            x_min = center_x - box_size / 2
            x_max = center_x + box_size / 2

            y_min = center_y - box_size / 2
            y_max = center_y + box_size / 2

            # Make sure all three spores still fit in the centered box
            if (
                selected_coords[x_col].between(x_min, x_max).all()
                and selected_coords[y_col].between(y_min, y_max).all()
            ):
                selected_box = (x_min, x_max, y_min, y_max)
                break

            selected_labels = None

    if selected_labels is None:
        raise ValueError(
            f"No {box_size}x{box_size} box contains "
            f"{n_spores} spores."
        )

    # Filter selected spores
    df_plot = df[
        df['label'].isin(selected_labels)
    ].copy()

    # Get Fiji coordinates
    spore_coords = spores.loc[
        selected_labels, [x_col, y_col]
    ].rename(columns={
        x_col: 'Fiji_X',
        y_col: 'Fiji_Y'
    })

    # Box coordinates
    x_min, x_max, y_min, y_max = selected_box

    # Coordinates relative to box
    spore_coords['Box_X'] = (
        spore_coords['Fiji_X'] - x_min
    )
    spore_coords['Box_Y'] = (
        spore_coords['Fiji_Y'] - y_min
    )


    # Min-max normalize selected spores together
    if normalize:
        phc_min = df_plot[intensity_col].min()
        phc_max = df_plot[intensity_col].max()

        if phc_max > phc_min:
            df_plot['norm_phc'] = (
                (df_plot[intensity_col] - phc_min)
                / (phc_max - phc_min)
            )
        else:
            df_plot['norm_phc'] = 0.0

        plot_col = 'norm_phc'
    else:
        plot_col = intensity_col

    # Plot
    sns.set_style('ticks')
    fig, ax = plt.subplots(figsize=(4.5, 2))

    # Germinant exposures
    exposures = np.sort(
        df.loc[
            df['germinant_given'] == 1,
            time_col
        ].dropna().unique()
    )

    for exposure in exposures:
        ax.axvline(
            exposure,
            color='lightgrey',
            linestyle='--',
            alpha=0.7,
            linewidth=2,
            zorder=0
        )

    colors = sns.color_palette('tab10', n_colors=n_spores)

    color_map = {
        label: colors[i]
        for i, label in enumerate(selected_labels)
    }

    # PhC traces
    for label in selected_labels:
        spore_df = (
            df_plot[df_plot['label'] == label]
            .sort_values(time_col)
        )

        ax.plot(
            spore_df[time_col],
            spore_df[plot_col],
            color=color_map[label],
            linewidth=4,
            label=f'Spore {label}'
        )

    # Axis formatting
    if time_col == 'hour':
        ax.set_xlim(0, 8.3333)
        ax.xaxis.set_major_locator(
            FixedLocator(range(1, 9))
        )
        ax.set_xlabel('Time (h)')

    elif time_col == 'minute':
        ax.set_xlim(0, 500)
        ax.set_xlabel('Time (min)')

    else:
        ax.set_xlabel(time_col)

    ax.set_ylabel(
        'Normalized phase contrast (a.u.)'
        if normalize
        else 'Phase contrast (a.u.)'
    )

    if normalize:
        ax.set_ylim(0, 1.05)

    # Remove top and right axes
    sns.despine(ax=ax)

    ax.tick_params(
        axis='both',
        labelsize=9
    )

    plt.tight_layout()

    return df_plot, selected_box, color_map




def plot_dynamic_tht_trace(df, x_col='hour', y_col='tht', time_col='hour'):

    df = df.sort_values(x_col).copy()

    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    norm = Normalize(vmin=-200, vmax=600, clip=True)

    lc = LineCollection(
        segments,
        cmap="magma",
        norm=norm,
        linewidth=4
    )
    lc.set_array((y[:-1] + y[1:]) / 2)

    fig, ax = plt.subplots(figsize=(6, 2))

    ax.add_collection(lc)
    ax.autoscale()

    # Germinant exposures
    exposures = np.sort(
        df.loc[
            df['germinant_given'] == 1,
            time_col
        ].dropna().unique()
    )

    for exposure in exposures:
        ax.axvline(
            exposure,
            color='lightgrey',
            linestyle='--',
            alpha=0.7,
            linewidth=2,
            zorder=0
        )

    # Colorbar
    cbar = fig.colorbar(lc, ax=ax, label="ThT intensity (a.u.)")
    cbar.ax.set_ylim(y.min(), 550)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("ThT intensity (a.u.)")
    ax.set_xlim(0, 8)
    ax.set_ylim([-10, 550])

    plt.tight_layout()


    return fig, ax


if __name__ == '__main__':
    yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    # input paths 
    data_dir = Path(config["paths"]["data_dir"])
    figure_output_dir = Path(config["paths"]["figures_dir"])
    df = pd.read_csv(f'{data_dir}/test.csv')


    df_plot, box, color_map = plot_traces_neighboring(
        df,
        random_seed=77, box_size=70,n_spores=3,normalize=False)
    plt.tight_layout()

    trace_path = figure_output_dir / f'fig1c.pdf'
    plt.savefig(trace_path,bbox_inches='tight')
    print(f"Saved traces to {trace_path}")

    spore_ids = df_plot['label'].unique()
    first_spore = df_plot[df_plot['label'] == 608]
    plot_dynamic_tht_trace(first_spore)
    plt.savefig(figure_output_dir/f'fig2g.pdf')




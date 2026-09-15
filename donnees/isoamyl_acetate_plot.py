import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from collections import defaultdict

DATA_DIR = "."

ignore_experiment = [5, 24, 27, 28, 33]  # Lista de experimentos a excluir manualmente

columns = ["index", "N0", "timing_add", "N_add", "Temp", "CO2", "pop", "N", "aroma", "S0"]
info_path = os.path.join(DATA_DIR, "Info_dataset.txt")
info_df = pd.read_csv(info_path, sep=r"\s+", names=columns)

group_a = range(1, 16)
group_d = range(76, 82)
anisotermal = range(20, 39)

plot_data_a = []
plot_data_d = []
plot_data_aniso = []
all_temps = []

for _, row in info_df.iterrows():
    idx = int(row["index"])
    if idx in ignore_experiment:
        continue
    if row["aroma"] == 0:
        continue

    aroma_file = os.path.join(DATA_DIR, f"Aromes_{idx}.txt")
    co2_file = os.path.join(DATA_DIR, f"CO2_{idx}.txt")
    if not os.path.exists(aroma_file) or not os.path.exists(co2_file):
        continue

    try:
        df = pd.read_csv(aroma_file, sep=r"\s+", header=None)
        df_co2 = pd.read_csv(co2_file, sep=r"\s+", header=None)

        time = df.iloc[:, 0].values
        isoamyl = df.iloc[:, 4].values

        time_co2 = df_co2.iloc[:, 0].values
        co2 = df_co2.iloc[:, 1].values
        dco2 = np.diff(co2) / np.diff(time_co2)
        time_dco2 = (time_co2[:-1] + time_co2[1:]) / 2

        cutoff_indices = np.where((dco2 < 0.035) & (time_dco2 > 50))[0]
        if len(cutoff_indices) > 0:
            t_cutoff = time_dco2[cutoff_indices[0]]
            mask = time <= t_cutoff
            time = time[mask]
            isoamyl = isoamyl[mask]

        if len(isoamyl) == 0:
            continue

        isoamyl_final = isoamyl[-1]
        nitrogen_total = row["N0"] + row["N_add"]

        if idx in anisotermal:
            tmean = df_co2.iloc[:, 3].mean()
            plot_data_aniso.append({"x": nitrogen_total, "y": isoamyl_final, "Tmean": tmean, "idx": idx})
            all_temps.append(tmean)

        elif idx in group_a:
            temp = row["Temp"]
            plot_data_a.append({"x": nitrogen_total, "y": isoamyl_final, "temp": temp, "idx": idx})
            all_temps.append(temp)

        elif idx in group_d:
            temp = row["Temp"]
            plot_data_d.append({"x": nitrogen_total, "y": isoamyl_final, "temp": temp, "idx": idx})
            all_temps.append(temp)

    except:
        continue

norm = mcolors.Normalize(vmin=min(all_temps), vmax=max(all_temps))
cmap = cm.coolwarm
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

Tmeans = np.array([d["Tmean"] for d in plot_data_aniso])
quantiles = np.quantile(Tmeans, [i / 5 for i in range(1, 5)])


clusters = []
limits = [-np.inf] + list(quantiles) + [np.inf]
for i in range(len(limits) - 1):
    clusters.append(lambda T, low=limits[i], high=limits[i + 1]: low < T <= high)

def on_pick(event):
    ind = event.ind[0]
    d = event.artist.experiment_data[ind]
    idx = d["idx"]
    aroma_file = os.path.join(DATA_DIR, f"Aromes_{idx}.txt")
    try:
        df_aroma = pd.read_csv(aroma_file, sep=r"\s+", header=None)
        # if idx == 1:
        #     df_aroma = df_aroma[df_aroma[0] <= 305]
        # elif idx in [8, 12]:
        #     df_aroma = df_aroma.iloc[:-1, :]
        # elif idx == 69:
        #     df_aroma = df_aroma.iloc[:-5, :]

        time = df_aroma.iloc[:, 0].values
        isoamyl = df_aroma.iloc[:, 4].values

        co2_file = os.path.join(DATA_DIR, f"CO2_{idx}.txt")
        if os.path.exists(co2_file):
            df_co2 = pd.read_csv(co2_file, sep=r"\s+", header=None)
            time_co2 = df_co2.iloc[:, 0].values
            co2 = df_co2.iloc[:, 1].values
            dco2 = np.diff(co2) / np.diff(time_co2)
            time_dco2 = (time_co2[:-1] + time_co2[1:]) / 2

            cutoff_indices = np.where((dco2 < 0.01) & (time_dco2 > 50))[0]
            if len(cutoff_indices) > 0:
                t_cutoff = time_dco2[cutoff_indices[0]]
                mask = time <= t_cutoff
                time = time[mask]
                isoamyl = isoamyl[mask]

            fig2, ax1 = plt.subplots()
            ax1.plot(time, isoamyl, color='tab:blue', label='Isoamyl acetate', marker='o')
            ax1.set_xlabel("Tiempo (h)")
            ax1.set_ylabel("Isoamyl acetate (mg/L)", color='tab:blue')
            ax1.tick_params(axis='y', labelcolor='tab:blue')

            ax2 = ax1.twinx()
            ax2.plot(time_dco2, dco2, color='tab:red', linestyle='--', label='dCO₂')
            ax2.set_ylabel("dCO₂ (mg/L/h)", color='tab:red')
            ax2.tick_params(axis='y', labelcolor='tab:red')

            fig2.suptitle(f"Experimento {idx} — Isoamyl acetate y dCO₂ (cortado)", fontsize=13)
            fig2.tight_layout()
            plt.show()

    except Exception as e:
        print(f"Error al cargar datos del experimento {idx}: {e}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

# Subplot 1 - Grupo A
ax = axes[0]
for data in [plot_data_a]:
    x = [d["x"] for d in data]
    y = [d["y"] for d in data]
    temps = [d["temp"] for d in data]
    idxs = [d["idx"] for d in data]

    sc = ax.scatter(x, y, c=temps, cmap=cmap, norm=norm, s=80, picker=True)
    sc.experiment_data = data
    for xi, yi, ti, idx in zip(x, y, temps, idxs):
        r, g, b = cmap(norm(ti))[:3]
        text_color = "black" if 0.299*r + 0.587*g + 0.114*b > 0.6 else "white"
        ax.text(xi, yi, str(idx), ha='center', va='center', color=text_color, fontsize=8, weight='bold')

    for t in sorted(set(temps)):
        x_t = [d["x"] for d in data if d["temp"] == t]
        y_t = [d["y"] for d in data if d["temp"] == t]
        if len(x_t) >= 2:
            deg = 2 if len(x_t) >= 3 else 1
            poly = np.poly1d(np.polyfit(x_t, y_t, deg))
            xr = np.linspace(min(x_t), max(x_t), 100)
            ax.plot(xr, poly(xr), color=cmap(norm(t)), lw=1.5)

ax.set_title("Grupo A (1–15)")
ax.set_xlabel("N0 + N_add (mg/L)")
ax.grid(True)

# Subplot 2 - Anisotermales con 5 clusters por Tmean
ax = axes[1]
x = [d["x"] for d in plot_data_aniso]
y = [d["y"] for d in plot_data_aniso]
temps = [d["Tmean"] for d in plot_data_aniso]
idxs = [d["idx"] for d in plot_data_aniso]

sc = ax.scatter(x, y, c=temps, cmap=cmap, norm=norm, s=80, picker=True)
sc.experiment_data = plot_data_aniso
for xi, yi, ti, idx in zip(x, y, temps, idxs):
    r, g, b = cmap(norm(ti))[:3]
    text_color = "black" if 0.299*r + 0.587*g + 0.114*b > 0.6 else "white"
    ax.text(xi, yi, str(idx), ha='center', va='center', color=text_color, fontsize=8, weight='bold')

ax.set_title("Experimentos 20–38 (anisotermales)")
ax.set_xlabel("N0 + N_add (mg/L)")
ax.grid(True)

Tmeans = np.array([d["Tmean"] for d in plot_data_aniso])
quantiles = np.quantile(Tmeans, [0.2, 0.4, 0.6, 0.8])
clusters = [
    lambda T: T <= quantiles[0],
    lambda T: quantiles[0] < T <= quantiles[1],
    lambda T: quantiles[1] < T <= quantiles[2],
    lambda T: quantiles[2] < T <= quantiles[3],
    lambda T: T > quantiles[3]
]
for cluster_func in clusters:
    cluster_data = [d for d in plot_data_aniso if cluster_func(d["Tmean"])]
    if len(cluster_data) >= 2:
        x_c = [d["x"] for d in cluster_data]
        y_c = [d["y"] for d in cluster_data]
        tmean_cluster = np.mean([d["Tmean"] for d in cluster_data])
        deg = 2 if len(x_c) >= 3 else 1
        coeffs = np.polyfit(x_c, y_c, deg)
        poly = np.poly1d(coeffs)
        xr = np.linspace(min(x_c), max(x_c), 100)
        ax.plot(xr, poly(xr), color=cmap(norm(tmean_cluster)), lw=1.5)

# Subplot 3 - Grupo D
ax = axes[2]
for data in [plot_data_d]:
    x = [d["x"] for d in data]
    y = [d["y"] for d in data]
    temps = [d["temp"] for d in data]
    idxs = [d["idx"] for d in data]

    sc = ax.scatter(x, y, c=temps, cmap=cmap, norm=norm, s=80, picker=True)
    sc.experiment_data = data
    for xi, yi, ti, idx in zip(x, y, temps, idxs):
        r, g, b = cmap(norm(ti))[:3]
        text_color = "black" if 0.299*r + 0.587*g + 0.114*b > 0.6 else "white"
        ax.text(xi, yi, str(idx), ha='center', va='center', color=text_color, fontsize=8, weight='bold')

    for t in sorted(set(temps)):
        x_t = [d["x"] for d in data if d["temp"] == t]
        y_t = [d["y"] for d in data if d["temp"] == t]
        if len(x_t) >= 2:
            deg = 2 if len(x_t) >= 3 else 1
            poly = np.poly1d(np.polyfit(x_t, y_t, deg))
            xr = np.linspace(min(x_t), max(x_t), 100)
            ax.plot(xr, poly(xr), color=cmap(norm(t)), lw=1.5)

ax.set_title("Grupo D (61–75)")
ax.set_xlabel("N0 + N_add (mg/L)")
ax.grid(True)

axes[0].set_ylabel("Isoamyl acetate final (mg/L)")
fig.subplots_adjust(right=0.88)
cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
fig.colorbar(sm, cax=cbar_ax, label="Temperatura (\u00b0C)")
fig.suptitle("Isoamyl acetate final vs N0 + N_add", fontsize=14)
fig.canvas.mpl_connect('pick_event', on_pick)
plt.show()

#Pour les fermentations avec juste la valeur finale (toutes à 24°C) 
datafinal=pd.read_excel('alcools_esters_BB4.xlsx')

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
n=0
for i in [20,35,50]:
    d=datafinal[datafinal['Timing']==i]
    label=d['Num']
    x=d['N0']+d['Nad']
    y=d['isoamyl_acetate']
    z=d['acetate_isobutyle']
    axes[n].scatter(x,y,color='c',s=80)
    for j in label.index:
        axes[n].text(x[j],y[j],str(label[j]+38),ha='center', va='center',color='k',fontsize=8,weight='bold')
    axes[n].set_title("Timing="+str(i))
    axes[n].set_xlabel("N0 + N_add (mg/L)")
    n+=1
axes[0].set_ylabel('IAA final en (mg/L)')
plt.show()    
    


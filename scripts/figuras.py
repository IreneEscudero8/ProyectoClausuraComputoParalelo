import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

C = {1:"#2a78d6", 2:"#eb6834", 3:"#1baf7a", 4:"#eda100"}        # slots 1-4 de la paleta validada
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":"#bdbcb6","axes.labelcolor":INK2,
    "xtick.color":INK2,"ytick.color":INK2,"axes.facecolor":SURF,"figure.facecolor":SURF,"savefig.facecolor":SURF,
    "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":0.8,
    "axes.axisbelow":True})

d = pd.read_csv("resultados/resultados_experimento.csv")
d["mb"] = d.bytes/1e6
g = d.groupby(["k","q"]).agg(mb=("mb","first"),ts=("t_serial_s","median"),tp=("t_paralelo_s","median"),
        sp=("speedup","median"),lo=("speedup","min"),hi=("speedup","max")).reset_index()
g["ef"] = g.sp/g.q
g.to_csv("resultados/resumen_experimento.csv", index=False)
ks = [3,6,12,18]; col = {k:C[i+1] for i,k in enumerate(ks)}; mk = {3:"o",6:"s",12:"^",18:"D"}
qs4 = [1,2,4,8]

# ---- Figura 1: speed-up vs procesos, una linea por k
fig, ax = plt.subplots(figsize=(6.6,3.7), dpi=200)
ax.axhline(1.2, color="#8a8984", lw=1.2, ls=(0,(4,3)))
ax.text(1.03, 1.2, "meta: 1.2", color=INK2, va="bottom", ha="left", fontsize=8.5, transform=ax.get_yaxis_transform())
for k in ks:
    s = g[(g.k==k)&(g.q.isin(qs4))].sort_values("q"); x = np.arange(len(s))
    ax.fill_between(x, s.lo, s.hi, color=col[k], alpha=0.15, lw=0)
    ax.plot(x, s.sp, color=col[k], lw=2, marker=mk[k], ms=6, mec=SURF, mew=1.2, label=f"{k} libros")
    ax.text(x[-1]+0.08, s.sp.iloc[-1], f"{k} libros", color=INK, fontsize=8.5, va="center")
ax.set_xticks(range(len(qs4))); ax.set_xticklabels(qs4); ax.set_xlim(-0.2,3.65); ax.set_ylim(0.8,3.0)
ax.set_xlabel("Procesos (q)"); ax.set_ylabel("Speed-up (serial / paralelo)")
ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=2)
fig.tight_layout(); fig.savefig("imagenes/f1_speedup_vs_procesos.png"); plt.close(fig)

# ---- Figura 2: tiempos serial vs paralelo, k=18, todos los q (incluye 16)
s = g[g.k==18].sort_values("q"); x = np.arange(len(s)); w = 0.36
fig, ax = plt.subplots(figsize=(6.6,3.6), dpi=200)
b1 = ax.bar(x-w/2-0.01, s.ts*1e3, w-0.02, color=C[1], label="Serial", zorder=3)
b2 = ax.bar(x+w/2+0.01, s.tp*1e3, w-0.02, color=C[2], label="Paralelo (MPI)", zorder=3)
for r,v in list(zip(b1,s.ts*1e3))+list(zip(b2,s.tp*1e3)):
    ax.text(r.get_x()+r.get_width()/2, v+8, f"{v:.0f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(x); ax.set_xticklabels(s.q); ax.set_xlabel("Procesos (q)"); ax.set_ylabel("Tiempo (ms)")
ax.set_ylim(0, 560); ax.legend(frameon=False, loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig("imagenes/f2_tiempos_k18.png"); plt.close(fig)

# ---- Figura 3: speed-up vs tamano del corpus, una linea por q
fig, ax = plt.subplots(figsize=(6.6,3.7), dpi=200)
cq = {2:C[1],4:C[2],8:C[3]}; mq = {2:"o",4:"s",8:"D"}
ax.axhline(1.2, color="#8a8984", lw=1.2, ls=(0,(4,3)))
for q in (2,4,8):
    s = g[g.q==q].sort_values("mb")
    ax.plot(s.mb, s.sp, color=cq[q], lw=2, marker=mq[q], ms=6, mec=SURF, mew=1.2, label=f"{q} procesos")
    ax.text(s.mb.iloc[-1]+0.04, s.sp.iloc[-1], f"{q} procesos", color=INK, fontsize=8.5, va="center")
ax.text(0.40, 1.23, "meta: 1.2", color=INK2, fontsize=8.5, va="bottom")
ax.set_xlim(0.35, 3.0); ax.set_ylim(1.0,3.0)
ax.set_xlabel("Tamaño del corpus (MB de texto; 3, 6, 12 y 18 libros)"); ax.set_ylabel("Speed-up")
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig("imagenes/f3_speedup_vs_tamano.png"); plt.close(fig)

# ---- Figura 4: eficiencia vs procesos
fig, ax = plt.subplots(figsize=(6.6,3.6), dpi=200)
for k in ks:
    s = g[(g.k==k)&(g.q.isin(qs4))].sort_values("q"); x = np.arange(len(s))
    ax.plot(x, s.ef, color=col[k], lw=2, marker=mk[k], ms=6, mec=SURF, mew=1.2)
    ax.text(x[-1]+0.08, s.ef.iloc[-1], f"{k} libros", color=INK, fontsize=8.5, va="center")
ax.set_xticks(range(len(qs4))); ax.set_xticklabels(qs4); ax.set_xlim(-0.2,3.65); ax.set_ylim(0,1.1)
ax.set_xlabel("Procesos (q)"); ax.set_ylabel("Eficiencia (speed-up / q)")
fig.tight_layout(); fig.savefig("imagenes/f4_eficiencia.png"); plt.close(fig)

# ---- Figura 5: desglose por fases (k=18). Mismo color = misma tarea.
p = pd.read_csv("resultados/perfil_fases.csv"); p18 = p[p.k==18]
ser = p18[p18.q.isin([2,4,8])][["s_cuenta","s_une"]].median()
etiqs = ["Serial"]; segs = {"Contar palabras":[ser.s_cuenta], "Unir y ordenar":[ser.s_une], "Repartir palabras (MPI)":[0.0], "Juntar en el proceso 0":[0.0]}
for q in (2,4,8):
    m = p18[p18.q==q].median()
    etiqs.append(f"{q} procesos")
    segs["Contar palabras"].append(m["reparto"]+m["cuenta"])
    segs["Repartir palabras (MPI)"].append(m["hist"]+m["empaca"]+m["alltoall"])
    segs["Unir y ordenar"].append(m["une"])
    segs["Juntar en el proceso 0"].append(m["junta"])
orden = ["Contar palabras","Repartir palabras (MPI)","Unir y ordenar","Juntar en el proceso 0"]
cc = {"Contar palabras":C[1],"Repartir palabras (MPI)":C[3],"Unir y ordenar":C[2],"Juntar en el proceso 0":C[4]}
fig, ax = plt.subplots(figsize=(6.6,3.9), dpi=200)
bottom = np.zeros(len(etiqs))
for nom in orden:
    v = np.array(segs[nom]); ax.bar(etiqs, v, 0.55, bottom=bottom, color=cc[nom], label=nom, edgecolor=SURF, linewidth=1.5, zorder=3)
    for i,(b,h) in enumerate(zip(bottom,v)):
        if h>=3.2: ax.text(i, b+h/2, f"{h:.1f}", ha="center", va="center", fontsize=8, color="#ffffff" if nom!="Juntar en el proceso 0" else INK)
    bottom += v
for i,t in enumerate(bottom): ax.text(i, t+1, f"{t:.1f} ms", ha="center", fontsize=8.5, color=INK)
ax.set_ylabel("Tiempo por fase (ms)"); ax.set_ylim(0, bottom.max()*1.15)
ax.legend(frameon=False, fontsize=8.2, loc="upper right")
fig.tight_layout(); fig.savefig("imagenes/f5_fases_k18.png"); plt.close(fig)
pd.DataFrame(segs, index=etiqs).round(2).to_csv("resultados/fases_k18.csv")
print(pd.DataFrame(segs, index=etiqs).round(2))
print(g.round(4).to_string())

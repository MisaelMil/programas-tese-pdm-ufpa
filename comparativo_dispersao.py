#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparativo de dispersão: Timoshenko (xi = 0) sobre Nesterenko (xi > 0)
Misael Miléo - UFPA - PDM 2026.2 (Editado 2022)

Objetivo
    Resolver numericamente a equação de dispersão do sistema com amortecimento
    (full damping), as raízes omega(gamma) do polinômio de grau 4
        -rho1 M w^4 + i[mu1 M + mu2 rho1] w^3
        + [rho1 (b g^2 + kappa) + kappa g^2 M + mu1 mu2] w^2
        - i[mu1 (b g^2 + kappa) + mu2 kappa g^2] w - b kappa g^4 = 0,
    com M = rho2 + xi g^2 (g = gamma). Para xi = 0 recupera-se o sistema de
    Timoshenko amortecido.
Uso
    python comparativo_dispersao.py
Requer: numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

# ___________ Parâmetros da Viga_____________

kt = 5/6                   # fator de correção de cisalhamento (Viga Retangular)
E = 21e12
I = 5.6241e-8
v = 0.29                   # coeficiente de Poisson do aço
G = E/(2 + 2*v)
A = 3e-3
rho = 7860

rho1 = rho*A
rho2 = rho*I
b = E*I
kappa = G*A*kt
xi = 2.803333333e-8        # Coeficiente de Nesterenko

MU1, MU2 = 2.5, 2.5        # full damping
#__________________________________________________________
COR1, COR2 = "blue", "red"   # 1º e 2º espectro

def dispersao(g, mu1, mu2, xi):
    """Devolve (velocidade de fase, taxa de decaimento) dos dois espectros.
    xi = 0 reduz ao modelo de Timoshenko."""
    c = np.zeros((len(g), 2))
    d = np.zeros((len(g), 2))
    for k, gk in enumerate(g):
        m = gk**2*xi + rho2
        coef = [
            -rho1*m,
            1j*(mu1*m + mu2*rho1),
            gk**2*b*rho1 + gk**4*kappa*xi + kappa*rho1 + gk**2*kappa*rho2 + mu1*mu2,
            -1j*(mu1*(gk**2*b + kappa) + mu2*gk**2*kappa),
            -gk**4*b*kappa,]
        
        w = np.roots(coef)
        w = w[np.argsort(w.real)][2:]
        c[k] = np.abs(w.real)/gk
        d[k] = w.imag
    return c, d
#____________________________________________________________

def figura_comparativo(mu1=MU1, mu2=MU2, arquivo="fig_comparativo_timo_nest.png"):
    gama = np.arange(100, 2001, 100, dtype=float)          # Nesterenko (marcadores)
    gf = np.linspace(gama.min(), gama.max(), 400)          # curvas guia e Timoshenko
    cN, _ = dispersao(gama, mu1, mu2, xi)
    cT, _ = dispersao(gf, mu1, mu2, 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    # velocidades assintóticas__________________________________
    ax.plot(gf, np.full_like(gf, np.sqrt(b/rho2)), color="red", lw=1, label=r"$\sqrt{b/\rho_2}$")
    ax.plot(gf, np.full_like(gf, np.sqrt(kappa/rho1)), color="blue", lw=1,label=r"$\sqrt{\kappa/\rho_1}$")
    ax.plot(gf, np.sqrt(b/xi)/gf, color="black", lw=1, label=r"$\sqrt{b/\xi}\,/\,\gamma$")
    
    # _________ Nesterenko - continuous, hollow markers________
    ax.plot(gama, cN[:, 0], "-*", color=COR1, mfc="none", ms=11, mew=1.2, label="Nesterenko, 1st spectrum")
    ax.plot(gama, cN[:, 1], "-o", color=COR2, mfc="none", label="Nesterenko, 2nd spectrum")
    # _________ Timoshenko - dashed, filled markers___
    # colocados nos pontos médios da malha de gama para não cobrir os de Nesterenko
    gm = gama[:-1] + 50.0
    cTm, _ = dispersao(gm, mu1, mu2, 0.0)
    ax.plot(gf, cT[:, 0], "--", color=COR1, lw=2)
    ax.plot(gf, cT[:, 1], "--", color=COR2, lw=2)
    ax.plot(gm, cTm[:, 0], "*", color=COR1, ms=10, ls="none")
    ax.plot(gm, cTm[:, 1], "o", color=COR2, ms=6, ls="none")
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], color=COR1, ls="--", lw=2, marker="*", ms=10, label="Timoshenko, 1st spectrum"),
             Line2D([], [], color=COR2, ls="--", lw=2, marker="o", ms=6, label="Timoshenko, 2nd spectrum")]
    ax.set_ylim(0, 1.0e5)
    ax.set_xlim(0, gama.max())
    ax.set_xticks(np.arange(0, gama.max() + 1, 200))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel("Phase speed")
    ax.set_title(rf"Timoshenko ($\xi=0$) $\times$ Nesterenko ($\xi={xi:.3e}$),  $\mu_1={mu1:g}$,  $\mu_2={mu2:g}$")
    ax.grid(True, alpha=0.4)
    h_, l_ = ax.get_legend_handles_labels()
    ax.legend(h_ + extra, l_ + [e.get_label() for e in extra], loc="upper right", ncol=2, fontsize=8, frameon=True, framealpha=1.0, edgecolor="0.4")
    fig.tight_layout()
    fig.savefig(arquivo, dpi=200)
    return gama, cN, gf, cT
#_______________________________________________________________________________________

if __name__ == "__main__":
    gama, cN, gf, cT = figura_comparativo()
    print("Timoshenko, gama=2000: ", cT[-1], " guias:", np.sqrt(kappa/rho1), np.sqrt(b/rho2))
    print("Nesterenko, gama=2000: ", cN[-1])
    print("max Timoshenko 1º/2º:", cT.max(axis=0))
    print("Programa executado com sucesso.")
    plt.show()
    

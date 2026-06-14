"""
Retrato de fase para sistemas lineares 2D: X' = A·X

Uso:
    uv run main.py a11 a12 a21 a22
"""

import argparse
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def carregar_matriz(argv: list[str]) -> np.ndarray:
    """Lê a11 a12 a21 a22 da CLI."""
    parser = argparse.ArgumentParser(
        description="Retrato de fase para X' = A·X",
        epilog="exemplo: uv run main.py 5 3 -1 1",
    )
    parser.add_argument("a11", type=float, help="elemento a₁₁")
    parser.add_argument("a12", type=float, help="elemento a₁₂")
    parser.add_argument("a21", type=float, help="elemento a₂₁")
    parser.add_argument("a22", type=float, help="elemento a₂₂")
    args = parser.parse_args(argv)

    return np.array([[args.a11, args.a12], [args.a21, args.a22]], dtype=float)


def analisar_sistema(A: np.ndarray) -> None:
    """Imprime autovalores, autovetores e classificação do equilíbrio."""
    autovalores, autovetores = np.linalg.eig(A)

    traco = np.trace(A)
    determinante = np.linalg.det(A)
    discriminante = traco**2 - 4 * determinante

    print("=" * 50)
    print("Sistema: X' = A·X")
    print("=" * 50)
    print(f"\nA =\n{A}\n")
    print(f"Traço (τ)        = {traco:.4f}")
    print(f"Determinante (Δ) = {determinante:.4f}")
    print(f"Discriminante    = {discriminante:.4f}")

    print("\n--- Autovalores ---")
    for i, lam in enumerate(autovalores):
        parte_real = lam.real
        parte_imag = lam.imag
        if abs(parte_imag) < 1e-10:
            print(f"  λ{i + 1} = {parte_real:.4f}")
        else:
            sinal = "+" if parte_imag >= 0 else "-"
            print(f"  λ{i + 1} = {parte_real:.4f} {sinal} {abs(parte_imag):.4f}i")

    print("\n--- Autovetores (colunas) ---")
    for i in range(2):
        v = autovetores[:, i]
        print(f"  v{i + 1} = [{v[0].real:.4f}, {v[1].real:.4f}]")

    print("\n--- Classificação do equilíbrio (origem) ---")
    print(classificar_equilibrio(autovalores, traco, determinante, discriminante))


def classificar_equilibrio(
    autovalores: np.ndarray,
    traco: float,
    determinante: float,
    discriminante: float,
) -> str:
    if abs(determinante) < 1e-10:
        if abs(traco) < 1e-10:
            return "Centro degenerado / reta de equilíbrios"
        return "Estrela degenerada ou linha de equilíbrios"

    reais = autovalores.real
    imaginarios = autovalores.imag

    if np.all(np.abs(imaginarios) < 1e-10):
        if discriminante > 0:
            if reais[0] > 0 and reais[1] > 0:
                return "Nó instável (autovalores reais positivos)"
            if reais[0] < 0 and reais[1] < 0:
                return "Nó estável (autovalores reais negativos)"
            return "Ponto de sela (autovalores reais de sinais opostos)"
        if reais[0] > 0:
            return "Estrela instável (autovalor repetido)"
        return "Estrela estável (autovalor repetido)"

    if discriminante < 0:
        if traco > 0:
            return "Espiral instável (autovalores complexos, Re(λ) > 0)"
        if traco < 0:
            return "Espiral estável (autovalores complexos, Re(λ) < 0)"
        return "Centro (autovalores puramente imaginários)"

    return "Casos especiais / degenerado"


def campo_vetorial(A: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Calcula (x', y') em cada ponto da malha."""
    u = A[0, 0] * x + A[0, 1] * y
    v = A[1, 0] * x + A[1, 1] * y
    return u, v


def desenhar_retrato_fase(A: np.ndarray) -> None:
    """Abre o retrato de fase; o script encerra ao fechar a janela."""
    limite = 3.0
    n = 25
    x = np.linspace(-limite, limite, n)
    y = np.linspace(-limite, limite, n)
    X, Y = np.meshgrid(x, y)
    U, V = campo_vetorial(A, X, Y)

    magnitude = np.sqrt(U**2 + V**2)
    U_norm = U / (magnitude + 1e-10)
    V_norm = V / (magnitude + 1e-10)

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.quiver(X, Y, U_norm, V_norm, magnitude, cmap="viridis", alpha=0.6)
    ax.streamplot(
        X, Y, U, V,
        color="steelblue",
        linewidth=0.8,
        density=1.2,
        arrowsize=1.0,
    )

    # Nulclinas: x' = 0 e y' = 0
    xx = np.linspace(-limite, limite, 200)
    if abs(A[0, 1]) > 1e-10:
        yy_x = -(A[0, 0] / A[0, 1]) * xx
        ax.plot(xx, yy_x, "r--", linewidth=1.5, label="nulclina x' = 0")
    elif abs(A[0, 0]) > 1e-10:
        ax.axvline(0, color="r", linestyle="--", linewidth=1.5, label="nulclina x' = 0")

    if abs(A[1, 1]) > 1e-10:
        yy_y = -(A[1, 0] / A[1, 1]) * xx
        ax.plot(xx, yy_y, "g--", linewidth=1.5, label="nulclina y' = 0")
    elif abs(A[1, 0]) > 1e-10:
        ax.axvline(0, color="g", linestyle="--", linewidth=1.5, label="nulclina y' = 0")

    # Trajetórias a partir de condições iniciais variadas
    condicoes = [
        (2, 2), (-2, 2), (2, -2), (-2, -2),
        (0.5, 2), (-1.5, 0.5), (1, -1.5), (-0.5, -2),
        (3, 0), (0, 3), (-3, 1), (1, -3),
    ]
    t_span = (0, 5)
    t_eval = np.linspace(0, 5, 300)

    def sistema(t, estado):
        return A @ estado

    for x0, y0 in condicoes:
        sol = solve_ivp(
            sistema,
            t_span,
            [x0, y0],
            t_eval=t_eval,
            rtol=1e-9,
            atol=1e-12,
        )
        ax.plot(sol.y[0], sol.y[1], "k-", linewidth=1.2, alpha=0.7)
        ax.plot(x0, y0, "ko", markersize=4)

        sol_rev = solve_ivp(
            sistema,
            (0, -5),
            [x0, y0],
            t_eval=np.linspace(0, -5, 300),
            rtol=1e-9,
            atol=1e-12,
        )
        ax.plot(sol_rev.y[0], sol_rev.y[1], "k-", linewidth=1.2, alpha=0.7)

    # Autovetores como setas na origem
    autovalores, autovetores = np.linalg.eig(A)
    escala = 1.5
    for i in range(2):
        v = autovetores[:, i].real
        v = v / np.linalg.norm(v) * escala
        ax.annotate(
            "",
            xy=(v[0], v[1]),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="orange", lw=2),
        )
        ax.text(
            v[0] * 1.15, v[1] * 1.15,
            f"v{i + 1} (λ={autovalores[i].real:.2f})",
            color="darkorange",
            fontsize=9,
            ha="center",
        )

    ax.plot(0, 0, "ro", markersize=8, zorder=5, label="equilíbrio (0,0)")
    ax.set_xlim(-limite, limite)
    ax.set_ylim(-limite, limite)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(r"Retrato de fase: $X' = A \cdot X$")
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    print("\nJanela aberta. Feche-a para encerrar o script.")
    plt.show()


def main():
    A = carregar_matriz(sys.argv[1:])
    analisar_sistema(A)
    desenhar_retrato_fase(A)


if __name__ == "__main__":
    main()

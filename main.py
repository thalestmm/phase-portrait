"""
Phase portrait for 2D linear systems: X' = A·X

Usage:
    uv run main.py
    uv run main.py a11 a12 a21 a22
    uv run main.py a11 a12 a21 a22 --export output.png
"""

import argparse
import signal
import sys

import numpy as np

if "--export" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def parse_args(argv: list[str]) -> tuple[np.ndarray, str | None]:
    """Read matrix coefficients and optional export path from the CLI."""
    parser = argparse.ArgumentParser(
        description="Phase portrait for X' = A·X",
        epilog="example: uv run main.py 5 3 -1 1 --export portrait.png",
    )
    parser.add_argument("a11", type=float, help="element a11")
    parser.add_argument("a12", type=float, help="element a12")
    parser.add_argument("a21", type=float, help="element a21")
    parser.add_argument("a22", type=float, help="element a22")
    parser.add_argument(
        "--export",
        metavar="FILENAME",
        help="save the plot to a PNG file instead of opening a window",
    )
    args = parser.parse_args(argv)

    matrix = np.array([[args.a11, args.a12], [args.a21, args.a22]], dtype=float)
    return matrix, args.export


def prompt_float(label: str) -> float:
    """Read a single matrix coefficient from stdin."""
    while True:
        raw = input(f"  {label}: ").strip()
        try:
            return float(raw)
        except ValueError:
            print("    Please enter a valid number.")


def prompt_interactive() -> tuple[np.ndarray, str | None]:
    """Prompt for matrix coefficients and an optional export path."""
    print("Enter the 2×2 matrix A for X' = A·X:")
    print("  A = [ a11  a12 ]")
    print("      [ a21  a22 ]")
    print()
    a11 = prompt_float("a11")
    a12 = prompt_float("a12")
    a21 = prompt_float("a21")
    a22 = prompt_float("a22")

    export_path = input("\nExport to PNG (leave blank to open a window): ").strip() or None

    matrix = np.array([[a11, a12], [a21, a22]], dtype=float)
    return matrix, export_path


def analyze_system(A: np.ndarray) -> None:
    """Print eigenvalues, eigenvectors, and equilibrium classification."""
    eigenvalues, eigenvectors = np.linalg.eig(A)

    trace = np.trace(A)
    determinant = np.linalg.det(A)
    discriminant = trace**2 - 4 * determinant

    print("=" * 50)
    print("System: X' = A·X")
    print("=" * 50)
    print(f"\nA =\n{A}\n")
    print(f"Trace (τ)        = {trace:.4f}")
    print(f"Determinant (Δ)  = {determinant:.4f}")
    print(f"Discriminant     = {discriminant:.4f}")

    print("\n--- Eigenvalues ---")
    for i, lam in enumerate(eigenvalues):
        real_part = lam.real
        imag_part = lam.imag
        if abs(imag_part) < 1e-10:
            print(f"  λ{i + 1} = {real_part:.4f}")
        else:
            sign_char = "+" if imag_part >= 0 else "-"
            print(f"  λ{i + 1} = {real_part:.4f} {sign_char} {abs(imag_part):.4f}i")

    print("\n--- Eigenvectors (columns) ---")
    for i in range(2):
        v = eigenvectors[:, i]
        print(f"  v{i + 1} = [{v[0].real:.4f}, {v[1].real:.4f}]")

    print("\n--- Equilibrium classification (origin) ---")
    print(classify_equilibrium(eigenvalues, trace, determinant, discriminant))


def classify_equilibrium(
    eigenvalues: np.ndarray,
    trace: float,
    determinant: float,
    discriminant: float,
) -> str:
    if abs(determinant) < 1e-10:
        if abs(trace) < 1e-10:
            return "Degenerate center / line of equilibria"
        return "Degenerate star or line of equilibria"

    real_parts = eigenvalues.real
    imaginary_parts = eigenvalues.imag

    if np.all(np.abs(imaginary_parts) < 1e-10):
        if discriminant > 0:
            if real_parts[0] > 0 and real_parts[1] > 0:
                return "Unstable node (positive real eigenvalues)"
            if real_parts[0] < 0 and real_parts[1] < 0:
                return "Stable node (negative real eigenvalues)"
            return "Saddle point (real eigenvalues with opposite signs)"
        if real_parts[0] > 0:
            return "Unstable star (repeated eigenvalue)"
        return "Stable star (repeated eigenvalue)"

    if discriminant < 0:
        if trace > 0:
            return "Unstable spiral (complex eigenvalues, Re(λ) > 0)"
        if trace < 0:
            return "Stable spiral (complex eigenvalues, Re(λ) < 0)"
        return "Center (purely imaginary eigenvalues)"

    return "Special / degenerate case"


def vector_field(A: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Compute (x', y') at each grid point."""
    u = A[0, 0] * x + A[0, 1] * y
    v = A[1, 0] * x + A[1, 1] * y
    return u, v


def plot_phase_portrait(A: np.ndarray, export_path: str | None = None) -> None:
    """Show the phase portrait, or save it to a PNG file."""
    limit = 3.0
    n = 25
    x = np.linspace(-limit, limit, n)
    y = np.linspace(-limit, limit, n)
    X, Y = np.meshgrid(x, y)
    U, V = vector_field(A, X, Y)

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

    # Nullclines: x' = 0 and y' = 0
    xx = np.linspace(-limit, limit, 200)
    if abs(A[0, 1]) > 1e-10:
        yy_x = -(A[0, 0] / A[0, 1]) * xx
        ax.plot(xx, yy_x, "r--", linewidth=1.5, label="nullcline x' = 0")
    elif abs(A[0, 0]) > 1e-10:
        ax.axvline(0, color="r", linestyle="--", linewidth=1.5, label="nullcline x' = 0")

    if abs(A[1, 1]) > 1e-10:
        yy_y = -(A[1, 0] / A[1, 1]) * xx
        ax.plot(xx, yy_y, "g--", linewidth=1.5, label="nullcline y' = 0")
    elif abs(A[1, 0]) > 1e-10:
        ax.axvline(0, color="g", linestyle="--", linewidth=1.5, label="nullcline y' = 0")

    # Trajectories from varied initial conditions
    initial_conditions = [
        (2, 2), (-2, 2), (2, -2), (-2, -2),
        (0.5, 2), (-1.5, 0.5), (1, -1.5), (-0.5, -2),
        (3, 0), (0, 3), (-3, 1), (1, -3),
    ]
    t_span = (0, 5)
    t_eval = np.linspace(0, 5, 300)

    def system(t, state):
        return A @ state

    for x0, y0 in initial_conditions:
        sol = solve_ivp(
            system,
            t_span,
            [x0, y0],
            t_eval=t_eval,
            rtol=1e-9,
            atol=1e-12,
        )
        ax.plot(sol.y[0], sol.y[1], "k-", linewidth=1.2, alpha=0.7)
        ax.plot(x0, y0, "ko", markersize=4)

        sol_backward = solve_ivp(
            system,
            (0, -5),
            [x0, y0],
            t_eval=np.linspace(0, -5, 300),
            rtol=1e-9,
            atol=1e-12,
        )
        ax.plot(sol_backward.y[0], sol_backward.y[1], "k-", linewidth=1.2, alpha=0.7)

    # Eigenvectors as arrows at the origin
    eigenvalues, eigenvectors = np.linalg.eig(A)
    scale = 1.5
    for i in range(2):
        v = eigenvectors[:, i].real
        v = v / np.linalg.norm(v) * scale
        ax.annotate(
            "",
            xy=(v[0], v[1]),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="orange", lw=2),
        )
        ax.text(
            v[0] * 1.15, v[1] * 1.15,
            f"v{i + 1} (λ={eigenvalues[i].real:.2f})",
            color="darkorange",
            fontsize=9,
            ha="center",
        )

    ax.plot(0, 0, "ro", markersize=8, zorder=5, label="equilibrium (0,0)")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(r"Phase portrait: $X' = A \cdot X$")
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()

    if export_path:
        plt.savefig(export_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved to: {export_path}")
        plt.close()
    else:
        show_plot_window()


def show_plot_window() -> None:
    """Open the plot window and exit cleanly on Ctrl+C."""
    print("\nWindow open. Close it or press Ctrl+C to exit.")

    def on_sigint(_signum, _frame):
        plt.close("all")
        raise KeyboardInterrupt

    previous_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, on_sigint)
    try:
        plt.show()
    except KeyboardInterrupt:
        print("\nExited.")
        sys.exit(0)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        plt.close("all")


def main():
    argv = sys.argv[1:]
    if not argv:
        A, export_path = prompt_interactive()
    else:
        A, export_path = parse_args(argv)
    analyze_system(A)
    plot_phase_portrait(A, export_path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExited.")
        sys.exit(0)

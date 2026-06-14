# Phase Portrait

Interactive phase portrait plotter for 2D linear ODE systems:

```
X' = A·X
```

where `A` is a 2×2 matrix.

## Requirements

- [uv](https://docs.astral.sh/uv/)

Dependencies (`numpy`, `matplotlib`, `scipy`) are installed automatically by `uv`.

## Usage

```bash
uv run main.py a11 a12 a21 a22
uv run main.py a11 a12 a21 a22 --export output.png
```

Matrix layout:

```
A = [ a11  a12 ]
    [ a21  a22 ]
```

The `--export` flag saves the plot to a PNG file and exits without opening a window.

## Example

```bash
uv run main.py 5 3 -1 1
```

This plots the system:

```
x₁' = 5x₁ + 3x₂
x₂' = -x₁ + x₂
```

Eigenvalues: λ₁ = 4, λ₂ = 2 → **unstable node** at the origin.

![Unstable node phase portrait for A = [[5, 3], [-1, 1]]](examples/unstable-node.png)

To regenerate the sample image:

```bash
uv run main.py 5 3 -1 1 --export examples/unstable-node.png
```

## Output

The script prints to the terminal:

- trace, determinant, and discriminant
- eigenvalues and eigenvectors
- equilibrium classification at the origin

By default, it then opens an interactive plot with:

- vector field and streamlines
- nullclines (`x₁' = 0` and `x₂' = 0`)
- sample trajectories
- eigenvector directions

Close the plot window to exit the script.

## Help

```bash
uv run main.py --help
```

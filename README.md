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
```

Matrix layout:

```
A = [ a11  a12 ]
    [ a21  a22 ]
```

### Example

```bash
uv run main.py 5 3 -1 1
```

This plots the system:

```
x₁' = 5x₁ + 3x₂
x₂' = -x₁ + x₂
```

## Output

The script prints to the terminal:

- trace, determinant, and discriminant
- eigenvalues and eigenvectors
- equilibrium classification at the origin

It then opens an interactive plot with:

- vector field and streamlines
- nullclines (`x₁' = 0` and `x₂' = 0`)
- sample trajectories
- eigenvector directions

Close the plot window to exit the script.

## Help

```bash
uv run main.py --help
```

"""Paired DOT generation at the recorded pose, before any position refinement."""

# Each row specifies the observation surface, the normal source and the collider.
ARMS = {
    "A": ("hull", "hull", "hull"),
    "B": ("mesh", "parts", "standard"),
    "C": ("mesh", "mesh", "standard"),
    "D": ("mesh", "mesh", "fine"),
}

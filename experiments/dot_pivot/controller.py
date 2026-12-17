"""Apply the missing vertical component of L's rotation about the DOT centroid."""

from scipy.spatial.transform import Rotation

from experiments.lift_support.controller import LiftStart, SupportController


def pivot_z(start: LiftStart, turn) -> float:
    """Signed wrist translation. The lever runs from the centroid to the wrist.

    With Q the change in commanded orientation, the vertical component of
    wrist - Q @ arm must advance by exactly the recorded rise. Using the
    bounded commanded turn here avoids feeding vertical object slip back in.
    """
    delta = Rotation.from_rotvec(turn) * Rotation.from_rotvec(start.turn).inv()
    return float(delta.apply(start.arm)[2] - start.arm[2])


class PivotController(SupportController):
    """Keep L's measured forces, finger controller, filtered rotation and XY state."""

    def observe(self, model, data, frame):
        super().observe(model, data, frame)
        # Each observation precedes the next command. The final sample has no
        # subsequent wrist_filter call, so retain the last held value there.
        values = self.trace["L_pivot_z_m"]
        values.append(values[-1] if values else 0.0)

    def wrist_filter(self, model, data, wrist, t, phase):
        command = super().wrist_filter(model, data, wrist, t, phase)
        if phase in ("lift", "hold"):
            dz = pivot_z(self.lift_start, self.turn)
            # Never feed the pivot arc into L's offset state or XY limiter.
            command[2, 3] += dz
            self.trace["L_pivot_z_m"][-1] = dz
        return command

    def finalize(self):
        super().finalize()
        for name in list(self.trace):
            if name.startswith("L_"):
                self.trace["M_" + name[2:]] = self.trace.pop(name)
        for offset, dz in zip(self.trace["M_wrist_delta_m"], self.trace["M_pivot_z_m"], strict=True):
            offset[2] += dz

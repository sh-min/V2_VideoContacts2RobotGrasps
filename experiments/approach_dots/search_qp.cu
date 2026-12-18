// One strongly convex QP per thread. Coordinates are (normal, tangent 1,
// tangent 2) per DOT, matching video_grasps.gpu_lift.force_qp.plan_forces.
constexpr int D = 15;
double chol[D][D] = {}, basis[D][D], diag[D];
double x[D] = {}, target[D] = {};
int active[D], rank = 0;
for (int i = 0; i < d; ++i) {
    if (i % 3 == 0) x[i] = preload;
    target[i] = required * wp::index(A, slot, 2, i) + penalty*x[i];
    // Whiten the Hessian H = A' A + penalty*I = L L'.
    for (int j = 0; j <= i; ++j) {
        double t = (i == j) ? penalty : 0.;
        for (int k = 0; k < 6; ++k)
            t += wp::index(A,slot,k,i)*wp::index(A,slot,k,j);
        for (int k = 0; k < j; ++k) t -= chol[i][k]*chol[j][k];
        chol[i][j] = (i == j) ? sqrt(t) : t/chol[j][j];
    }
}
auto forward = [&](double *v) {
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < i; ++j) v[i] -= chol[i][j]*v[j];
        v[i] /= chol[i][i];
    }
};
auto dot = [&](const double *p, const double *q) {
    double v = 0.;
    for (int j = 0; j < d; ++j) v += p[j]*q[j];
    return v;
};
auto project = [&](double *v) {
    for (int repeat = 0; repeat < 2; ++repeat)
        for (int j = 0; j < rank; ++j) {
            double a = dot(v,basis[j]);
            for (int i = 0; i < d; ++i) v[i] -= a*basis[j][i];
        }
};
// Each inequality touches a single digit. Its whitened normal is L^-1 c.
auto row = [&](int code, double *v) {
    for (int i = 0; i < d; ++i) v[i] = 0.;
    for (int i = 0; i < 3; ++i) v[3*(code/10)+i] = wp::index(faces, code%10, i);
    forward(v);
};
auto append = [&](int code) {
    if (rank >= d) return false;
    double *v = basis[rank];
    row(code,v);
    project(v);
    double norm = sqrt(dot(v,v));
    if (!(norm > 1.e-10)) return false;
    for (int i = 0; i < d; ++i) v[i] /= norm;
    diag[rank] = norm;
    active[rank++] = code;
    return true;
};
forward(target);
int pivots = 0;
for (int iter = 1; iter <= 256; ++iter) {
    // In y = L' x coordinates, the objective is ||y - target||^2 / 2.
    double step[D], residual[D];
    for (int i = 0; i < d; ++i) {
        double v = target[i];
        for (int j = i; j < d; ++j) v -= chol[j][i] * x[j];
        residual[i] = step[i] = v;
    }
    project(step);
    for (int i = d-1; i >= 0; --i) {
        for (int j = i+1; j < d; ++j) step[i] -= chol[j][i]*step[j];
        step[i] /= chol[i][i];
    }
    // Move along the equality-constrained minimizer until the first face.
    double alpha = 1., eps = 1.e-11*(1. + sqrt(dot(step,step)));
    int block = -1;
    for (int k = 0; k < d; k += 3) {
        for (int j = 0; j < 10; ++j) {
            double speed = 0., slack = wp::index(faces,j,3);
            for (int i = 0; i < 3; ++i) {
                double a = wp::index(faces,j,i);
                speed += a*step[k+i];
                slack -= a*x[k+i];
            }
            if (speed > eps && slack < alpha*speed) {
                alpha = fmax(0.,slack/speed);
                block = (k/3)*10 + j;
            }
        }
    }
    for (int i = 0; i < d; ++i) x[i] += alpha*step[i];
    if (block >= 0) {
        if (!append(block)) break;
        continue;
    }
    // The residual projected onto the active normals gives their KKT
    // multipliers. Remove a face with a negative multiplier and pivot again.
    double worst = -1.e-9, c[D];
    int drop = -1;
    for (int j = rank-1; j >= 0; --j) {
        double lambda = dot(residual,basis[j])/diag[j];
        if (lambda < worst) { worst = lambda; drop = j; }
        row(active[j],c);
        for (int i = 0; i < d; ++i) residual[i] -= lambda*c[i];
    }
    if (drop < 0) { pivots = iter; break; }
    int end = rank;
    rank = drop;
    for (int j = drop+1; j < end; ++j)
        if (!append(active[j])) return;
}
for (int i = 0; i < d; ++i) wp::index(solution,slot,i) = x[i];
wp::index(iterations,slot) = pivots;
return;

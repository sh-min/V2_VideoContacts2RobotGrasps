// Body of the Warp device function solve(). Each thread owns one tiny HQP.
// Inactive contacts have no variables. Local coordinates are normal, upward
// tangent and lateral tangent. Internal double precision protects the locks.
constexpr int D = 15, K = @SIDES@, MAX_IT = @PIVOTS@;
constexpr double PI = 3.141592653589793;
auto &out = wp::index(logs, depth-1, index);
int id[5], m = 0;
for (int i = 0; i < n; ++i)
    if (hi[i] > 0) id[m++] = i;
if (!m) return;
const int d = 3 * m;
double A[7][D] = {}, old[D] = {};
// A rows: normal budget, Fz, Fx, Fy, Mx/L, My/L, Mz/L.
for (int j = 0; j < m; ++j) {
    int i = id[j], k = 3*j;
    double x = axes.data[i][0], y = axes.data[i][1], z = axes.data[i][2];
    double norm = sqrt(x*x+y*y+z*z);
    x /= norm; y /= norm; z /= norm;
    double r = sqrt(x*x+y*y);
    double u = r > 1.e-14 ? x/r : 1., v = r > 1.e-14 ? y/r : 0.;
    A[0][k] = 1.;
    A[1][k] = z; A[2][k] = x; A[3][k] = y;
    A[1][k+1] = r; A[2][k+1] = -z*u; A[3][k+1] = -z*v;
    A[2][k+2] = v; A[3][k+2] = -u;
    for (int a = k; a < k+3; ++a) {
        double X = A[2][a], Y = A[3][a], Z = A[1][a];
        A[4][a] = arms.data[i][1]*Z - arms.data[i][2]*Y;
        A[5][a] = arms.data[i][2]*X - arms.data[i][0]*Z;
        A[6][a] = arms.data[i][0]*Y - arms.data[i][1]*X;
        old[a] = X*prior.data[i][0] + Y*prior.data[i][1] + Z*prior.data[i][2];
    }
}
auto dot = [&](const double *a, const double *b) {
    double s = 0.;
    for (int i = 0; i < d; ++i) s += a[i]*b[i];
    return s;
};
double x[D] = {};
auto save = [&](int level) {
    for (int j = 0; j < m; ++j) {
        int row = level*5 + id[j], k = 3*j;
        for (int a = 0; a < 3; ++a) {
            const double *p = A[a == 2 ? 1 : a+2];
            out.data[row][a] = static_cast<float>(p[k]*x[k]+p[k+1]*x[k+1]+p[k+2]*x[k+2]);
        }
        out.data[row][3] = static_cast<float>(x[k]);
    }
};

// P1. The +/- vertical tangent is a vertex of every inscribed polygon.
// Extreme Fz at fixed total normal load is a continuous knapsack problem.
// Interpolation attains every value in the closed interval, including the
// nearest feasible Fz if the requested lift is outside that interval.
double extreme[2][D] = {}, bound[2];
for (int h = 0; h < 2; ++h) {
    const double sign = h ? 1. : -1.;
    double remaining = budget, score[5];
    for (int j = 0; j < m; ++j) {
        score[j] = sign*A[1][3*j] + mu*A[1][3*j+1];
        extreme[h][3*j] = lo[id[j]];
        remaining -= lo[id[j]];
    }
    for (int p = 0; p < m; ++p) {
        int j = 0;
        for (int l = 1; l < m; ++l) if (score[l] > score[j]) j = l;
        int k = 3*j;
        double inc = fmax(0., fmin(remaining, double(hi[id[j]]) - extreme[h][k]));
        extreme[h][k] += inc;
        remaining -= inc;
        extreme[h][k+1] = sign*mu*extreme[h][k];
        score[j] = -1.e10;
    }
    bound[h] = dot(A[1], extreme[h]);
    out.data[20][h] = static_cast<float>(bound[h]);
}
double f = fmin(1., fmax(0., (double(up) - bound[0])/fmax(1.e-14, bound[1]-bound[0])));
for (int k = 0; k < d; ++k) x[k] = (1.-f)*extreme[0][k] + f*extreme[1][k];
save(0);
if (depth == 1) return;

// Each inequality involves a single finger. The first two faces are normal
// bounds, then K inward approximations of the circular Coulomb cone.
double face[K+2][3] = {};
face[0][0] = -1.; face[1][0] = 1.;
for (int l = 0; l < K; ++l) {
    double angle = (2*l+1)*PI/K;
    face[l+2][0] = -mu*cos(PI/K);
    face[l+2][1] = cos(angle);
    face[l+2][2] = sin(angle);
}
double desired[7] = {0., up, 0., 0., moment[0], moment[1], moment[2]};
for (int level = 1; level < depth; ++level) {
    // P2: XY. P3: torque. P4: distance to the previous world force.
    // Keep the entire output vector of each higher-priority task fixed.
    int start = level == 1 ? 2 : (level == 2 ? 4 : 7);
    int tasks = level == 1 ? 2 : (level == 2 ? 3 : 0);
    double q[D][D], diag[D];
    int work[D], rank = 0;
    auto project = [&](double *p, int count) {
        // A second pass keeps nearly dependent rows orthogonal.
        for (int repeat = 0; repeat < 2; ++repeat)
            for (int i = 0; i < count; ++i) {
                double a = dot(q[i],p);
                for (int j = 0; j < d; ++j) p[j] -= a*q[i][j];
            }
    };
    auto append = [&](const double *row, int index) {
        if (rank >= d) return false;
        double *p = q[rank];
        for (int j = 0; j < d; ++j) p[j] = row[j];
        project(p,rank);
        double length = sqrt(dot(p,p));
        if (length < 1.e-10) return false;
        for (int j = 0; j < d; ++j) p[j] /= length;
        diag[rank] = length;
        work[rank++] = index;
        return true;
    };
    // At an endpoint Fz fixes the tangential direction of every tilted
    // contact and fixes normal loads outside ties in the knapsack ordering.
    // Include these equalities explicitly. This avoids pivoting repeatedly
    // on a vertex when several nearly vertical normals are present.
    double min_sum = 0., max_sum = 0.;
    for (int j = 0; j < m; ++j) {
        min_sum += lo[id[j]];
        max_sum += hi[id[j]];
    }
    if (budget <= min_sum || budget >= max_sum) {
        for (int j = 0; j < m; ++j) {
            double row[D] = {};
            row[3*j] = 1.;
            append(row,-1);
        }
    }
    if (f == 0. || f == 1.) {
        double sign = f == 1. ? 1. : -1.;
        for (int j = 0; j < m; ++j) {
            int k = 3*j;
            double row[D] = {};
            bool tied = false;
            for (int i = 0; i < m; ++i) {
                if (i != j && sign*(A[1][k]-A[1][3*i])+mu*(A[1][k+1]-A[1][3*i+1]) == 0.)
                    tied = true;
            }
            if (!tied) {
                row[k] = 1.;
                append(row,-1);
            }
            if (A[1][k+1] > 0.) {
                row[k] = -sign*mu; row[k+1] = 1.;
                append(row,-1);
                row[k] = row[k+1] = 0.; row[k+2] = 1.;
                append(row,-1);
            }
        }
    }
    for (int i = 0; i < start; ++i) append(A[i],-1);
    int locked = rank;
    auto add_face = [&](int code) {
        int k = 3*(code/(K+2)), l = code%(K+2);
        double row[D] = {};
        for (int j = 0; j < 3; ++j) row[k+j] = face[l][j];
        return append(row,code);
    };
    // A feasible primal active-set QP. Move to the constrained least-squares
    // minimum or to the first blocking face. Remove faces with a negative
    // KKT multiplier. No penalty weights and no relaxation of prior levels.
    int count = -MAX_IT;
    for (int iter = 1; iter <= MAX_IT; ++iter) {
        double step[D] = {};
        if (level == 3) {
            for (int k = 0; k < d; ++k) step[k] = old[k]-x[k];
            project(step,rank);
        } else {
            // Orthogonalize the task images of the projected rows. This
            // solves the small least-squares system even if rank deficient.
            double v[3][D], image[3][3], residual[3];
            int nv = 0;
            for (int j = 0; j < tasks; ++j)
                residual[j] = desired[start+j]-dot(A[start+j],x);
            for (int j = 0; j < tasks; ++j) {
                double *p = v[nv], *b = image[nv];
                for (int k = 0; k < d; ++k) p[k] = A[start+j][k];
                project(p,rank);
                for (int h = 0; h < tasks; ++h) b[h] = dot(A[start+h],p);
                for (int rep = 0; rep < 2; ++rep)
                    for (int i = 0; i < nv; ++i) {
                        double a = 0.;
                        for (int h = 0; h < tasks; ++h) a += b[h]*image[i][h];
                        for (int h = 0; h < tasks; ++h) b[h] -= a*image[i][h];
                        for (int k = 0; k < d; ++k) p[k] -= a*v[i][k];
                    }
                double norm = 0., coeff = 0.;
                for (int h = 0; h < tasks; ++h) {
                    norm += b[h]*b[h];
                    coeff += b[h]*residual[h];
                }
                if (norm < 1.e-24) continue;
                norm = sqrt(norm);
                for (int h = 0; h < tasks; ++h) b[h] /= norm;
                for (int k = 0; k < d; ++k) {
                    p[k] /= norm;
                    step[k] += (coeff/norm)*p[k];
                }
                ++nv;
            }
            project(step,rank);
        }
        double alpha = 1., eps = 1.e-10 * (1.+sqrt(dot(step,step)));
        int block = -1;
        for (int j = 0; j < m; ++j) {
            int k = 3*j;
            for (int l = 0; l < K+2; ++l) {
                const double *c = face[l];
                double speed = c[0]*step[k]+c[1]*step[k+1]+c[2]*step[k+2];
                if (speed <= eps) continue;
                double rhs = l == 0 ? -lo[id[j]] : (l == 1 ? hi[id[j]] : 0.);
                double slack = rhs - c[0]*x[k]-c[1]*x[k+1]-c[2]*x[k+2];
                if (slack < alpha*speed) {
                    alpha = fmax(0.,slack/speed);
                    block = j*(K+2)+l;
                }
            }
        }
        for (int k = 0; k < d; ++k) x[k] += alpha*step[k];
        if (block >= 0) {
            if (!add_face(block)) { count = -iter; break; }
            continue;
        }
        // Back substitute on the active QR factor for inequality multipliers.
        double g[D] = {};
        if (level == 3) {
            for (int k = 0; k < d; ++k) g[k] = x[k]-old[k];
        } else {
            for (int h = start; h < start+tasks; ++h) {
                double r = dot(A[h],x)-desired[h];
                for (int k = 0; k < d; ++k) g[k] += r*A[h][k];
            }
        }
        double worst = -1.e-8;
        int drop = -1;
        for (int j = rank-1; j >= locked; --j) {
            double lambda = -dot(g,q[j])/diag[j];
            // Break degenerate pivot cycles with a fixed index ordering.
            if (iter > 100) {
                if (lambda < -1.e-8 && (drop < 0 || work[j] < work[drop])) drop = j;
            } else if (lambda < worst) { worst = lambda; drop = j; }
            int k = 3*(work[j]/(K+2)), l = work[j]%(K+2);
            for (int h = 0; h < 3; ++h) g[k+h] += lambda*face[l][h];
        }
        if (drop < 0) { count = iter; break; }
        int end = rank;
        rank = drop;
        for (int j = drop+1; j < end; ++j) add_face(work[j]);
    }
    // Nonpositive counts on active solves cause the host to reject the trial.
    out.data[21][level-1] = static_cast<float>(count);
    save(level);
}
return;

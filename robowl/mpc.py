"""Model predictive control of the body and bowling arm.

Every millisecond: read the joints, linearise the dynamics (tau = M a + h), and choose the
torque sequence over the next 10 ms that best follows the planned swing without asking any
motor for more than it can give at its present speed. Only the first torque is applied.
The terminal cost is the infinite-horizon one, so with no limit active this is exactly the
optimal tracker; when a limit is active it is a box-constrained QP solved by accelerated
projected gradient.
"""
import numpy as np
from scipy.linalg import solve_discrete_are


class MPC:
    def __init__(self, n, dt=1e-3, N=10, bandwidth=220.0):
        self.n, self.dt, self.N = n, dt, N
        A, B = np.array([[1, dt], [0, 1]]), np.array([[dt*dt/2], [dt]])
        Q, R = np.diag([1.0, (0.6/bandwidth)**2]), np.array([[1/bandwidth**4]])
        P = solve_discrete_are(A, B, Q, R)
        S = np.zeros((2*N, N)); F = np.zeros((2*N, 2))
        Ak = np.eye(2)
        for k in range(N):
            Ak = A @ Ak
            F[2*k:2*k+2] = Ak
            for i in range(k + 1):
                S[2*k:2*k+2, i:i+1] = np.linalg.matrix_power(A, k - i) @ B
        W = np.zeros((2*N, 2*N))
        for k in range(N):
            W[2*k:2*k+2, 2*k:2*k+2] = Q if k < N - 1 else P
        self.F, self.H = F, S.T @ W @ S + R[0, 0]*np.eye(N)
        self.G, self.r = S.T @ W, R[0, 0]
        self.Hi = np.linalg.inv(self.H)
        self.limited = 0

    def solve(self, M, h, q, v, refs, lim):
        """refs: (N, n, 3) position, velocity, acceleration at the end/start of each step. Returns torque."""
        N, n = self.N, self.n
        X0 = self.F @ np.vstack([q, v])                                # free response (2N, n)
        T = np.empty((2*N, n)); T[0::2] = refs[:, :, 0]; T[1::2] = refs[:, :, 1]
        g = self.G @ (T - X0) + self.r*refs[:, :, 2]
        a = self.Hi @ g                                                # unconstrained optimum, (N, n)
        tau = a @ M + h
        if np.all(np.abs(tau) <= lim):
            return tau[0]
        self.limited += 1
        Mi = np.linalg.inv(M)
        wt = 1.0/np.maximum(np.diag(Mi), 1e-9)**2                      # put joints on a common scale
        # minimise sum_j w_j (a_j' H a_j/2 - g_j' a_j) over |tau| <= lim, with a = (tau - h) Mi
        L = np.linalg.norm(self.H, 2)*np.linalg.norm((Mi*wt) @ Mi, 2)
        x = y = np.clip(tau, -lim, lim); t = 1.0
        for _ in range(60):
            grad = ((self.H @ ((y - h) @ Mi) - g)*wt) @ Mi
            xn = np.clip(y - grad/L, -lim, lim)
            tn = (1 + np.sqrt(1 + 4*t*t))/2
            y = xn + (t - 1)/tn*(xn - x)
            x, t = xn, tn
        return x[0]

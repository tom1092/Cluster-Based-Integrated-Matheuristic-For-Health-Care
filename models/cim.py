import numpy as np
import gurobipy as gp
from gurobipy import GRB
import csv
import copy
import logging
from tqdm import tqdm
from models.dak_medoids import DAKMedoids
from utils import plot_operator_stats


class CIM:
    """
    Cluster-based Integrated Matheuristic (CIM) for the Home Health Care
    Routing and Scheduling Problem (HHCRS).

    The algorithm operates in three distinct phases per session:
    1. Clustering: requests are grouped into K clusters using the
       Distribution Aware K-Medoids (DAK-Medoids) MIP model.
    2. Warm Start: an initial feasible assignment is generated via the
       One-step Minimum Cost Selection (OMCS) heuristic.
    3. Exact Refinement: each cluster is solved to optimality (or within
       a time limit) via a MIP formulation (MIP-HHCRS).

    """

    def __init__(self, P, R, D, S, O, O_d, K, V_obj, V, V_o_d, K_o, b_o, e_o, H_o, N_p,
                 P_i, D_i, Q_i, K_i, T_i, alfa_i, beta_i, theta_o, G_p, tau, rho,
                 min_oper_required, coords, obj="rov", params=None):
        """
        Initializes the CIM solver with the complete problem instance data.

        Parameters:
            P (list): Set of patients (projects).
            R (list): Set of request indices.
            D (list): Set of working days (indices).
            S (list): Set of sessions per day (0: Morning, 1: Afternoon).
            O (list): Set of operator indices.
            O_d (dict): Operators available on each day {day: [operators]}.
            K (list): Set of skills.
            V_obj (list): Service/Operator node objects indexed by node ID.
            V (list): Set of all nodes in the network graph.
            V_o_d (dict): Feasible nodes for each (operator, day) pair.
            K_o (list): Skills possessed by each operator.
            b_n_o (list): Start depot nodes for each operator.
            e_n_o (list): End depot nodes for each operator.
            H_o (list): Max weekly contracted hours per operator.
            N_p (list): Number of visits required per project.
            P_i (list): Patient index for each request.
            D_i (list): Day index for each request.
            Q_i (list): Operators required per request.
            K_i (list): Skills required for each request.
            T_i (list): Duration (minutes) of each request.
            alfa_i (list): Earliest start time (minutes since midnight) for each request.
            beta_i (list): Latest start time (minutes since midnight) for each request.
            theta_o (list): Hourly overtime cost rate for each operator.
            G_p (list): Weekly revenue per project (objective relevance).
            tau (dict): Travel time matrix with (src, dst) tuple keys.
            rho (float): Scaling factor for travel costs (euros per minute).
            min_oper_required (dict): Pre-computed minimum operator demand bounds.
            coords (dict): Geographic coordinates of each project.
            obj (str): Objective variant for OMCS ('rov', 'r', 'sat', 'free').
            params (dict): Optional hyperparameters (delta, sigma, lambda, seed, n).
        """
        self.P = P
        self.R = R
        self.D = D
        self.S = S
        self.O = O
        self.O_d = O_d
        self.K = K
        self.V_obj = V_obj
        self.V = V
        self.V_o_d = V_o_d
        self.K_o = K_o
        self.b_n_o = b_o
        self.e_n_o = e_o
        self.h_o = H_o
        self.N_p = N_p
        self.P_i = P_i
        self.D_i = D_i
        self.Q_i = Q_i
        self.K_i = K_i
        self.T_i = T_i
        self.alfa_i = alfa_i
        self.beta_i = beta_i
        self.theta_o = theta_o
        self.G_p = G_p
        self.min_oper_required = min_oper_required
        self.obj = obj
        self.tau = tau
        self.coords = coords
        self.rho = rho

        # Classify requests by session (Morning/Afternoon)
        self.morning_requests = [i for i in self.R if self.V_obj[i].request.max_time_begin <= 12 * 60]
        self.afternoon_requests = [i for i in self.R if self.V_obj[i].request.min_time_begin >= 16 * 60]
        self.S_i = {i: (0 if i in self.morning_requests else 1) for i in self.R}

        # Session duration bounds (in minutes)
        self.h_m = 750   # Morning session ends at 12:30 (420-750)
        self.h_a = 1320  # Afternoon session ends at 22:00 (960-1320)
        self.h_s = {0: self.h_m, 1: self.h_a}
        self.max_ov_session = 60
        self.max_ov_week = 300

        # Hyperparameters (with defaults)
        self.delta = 0      # Down-time penalty weight
        self.sigma = 0.34   # Unserved request penalty weight
        self.lambda_ = 1    # DAK-Medoids balancing parameter (tradeoff dist/unserved)
        self.n_sample = len(self.R)
        self.seed = None
        self.override_lambda = False

        if params:
            self.delta = params.get("delta", self.delta)
            self.sigma = params.get("sigma", self.sigma)
            if "lambda" in params:
                 self.lambda_ = params.get("lambda", self.lambda_)
                 self.override_lambda = True
            self.n_sample = params.get("n", self.n_sample)
            self.seed = params.get("seed", self.seed)

        # Initialize operator accumulators
        self._initialize_tracking_states()

        # Set travel from home to patients to 0 to minimize 'first trip' bias
        for p in self.P:
            self.tau['h', p] = 0

    def _initialize_tracking_states(self):
        """Resets all operator state variables to their starting values."""
        self.L_o = {o: [] for o in self.O}          # Assigned requests per operator: [(req_idx, start_time)]
        self.w_o = {o: 0 for o in self.O}          # Cumulative worked minutes (service + routing + downtime)
        self.d_o = {o: 0 for o in self.O}          # Cumulative downtime (idle) minutes
        self.tau_o = {o: 0 for o in self.O}        # Cumulative routing (travel) minutes
        self.number_of_double_shifts = {o: 0 for o in self.O}
        self.number_of_single_shifts = {o: 0 for o in self.O}
        self.pr_o = {o: 1 for o in self.O}         # Priority based on remaining weekly availability
        self.turn_o = {o: 1 for o in self.O}       # Double shift flag (1: single, 0: double)
        self.e_o = {}   # Current position EARLIEST next start time for each operator
        self.p_o = {}   # Current project location of each operator
        self.r_o = {}   # Remaining available time in the current session

    def reset_operators_state(self, d, s):
        """
        Updates session-specific availability for operators.
        - Morning (s=0): Everyone starts fresh at 07:00 from home.
        - Afternoon (s=1): Availability depends on morning workload and completion time.
        """
        for o in self.O:
            self.p_o[o] = "h"
            self.pr_o[o] = self.h_o[o] * 60 - self.w_o[o] # Higher priority if they have MORE hours left
            if s == 0:
                self.e_o[o] = 7 * 60  # 07:00
                self.r_o[o] = self.h_m - 420
                self.turn_o[o] = 1
            else:
                self.r_o[o] = self.h_a - 960 # Total afternoon capacity (16:00-22:00)
                # Find when they finished their morning shift today
                morning_end_times = [b_i + self.T_i[i] for (i, b_i) in self.L_o[o]
                                     if self.D_i[i] == d and self.S_i[i] == 0]
                if any(t >= 690 for t in morning_end_times):  # Finished late (>11:30)
                    self.e_o[o] = 22 * 60   # Operator unavailable for afternoon
                    self.r_o[o] = 0
                    self.turn_o[o] = 0
                elif morning_activity := morning_end_times:   # Standard morning activity
                    self.e_o[o] = 18 * 60   # Can start afternoon shift at 18:00
                    self.turn_o[o] = 0
                else:                                         # No morning activity
                    self.e_o[o] = 16 * 60   # Starts fresh at 16:00
                    self.turn_o[o] = 1

    def subsample_data(self, n_sample, seed=0):
        """Reduces the size of the instance for testing purposes."""
        np.random.seed(seed)
        n_op = int(np.ceil(n_sample / 20)) # Heuristic: 1 operator per 20 requests

        self.R = np.random.choice(self.R, size=min(n_sample, len(self.R)), replace=False).tolist()
        self.morning_requests = [i for i in self.morning_requests if i in self.R]
        self.afternoon_requests = [i for i in self.afternoon_requests if i in self.R]

        self.O = np.random.choice(self.O, size=min(n_op, len(self.O)), replace=False).tolist()
        for d in self.D:
            self.O_d[d] = [o for o in self.O_d[d] if o in self.O]

        self.V_o_d = {(o, d): [i for i in nodes if i in self.R]
                      for (o, d), nodes in self.V_o_d.items() if o in self.O_d[d]}

    def optimize(self, n_threads, time_limit):
        """
        Executes the full CIM loop. Sweeps through lambda and session clusters.
        """
        if self.override_lambda:
            lambda_values = [self.lambda_]
        else:
            lambda_values = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 8, 10, 50, 100, 500, 1000]

        if self.n_sample < len(self.R):
            self.subsample_data(n_sample=self.n_sample, seed=self.seed)

        for lb in lambda_values:
            self.lambda_ = lb
            self._initialize_tracking_states()
            total_routing_cost = 0
            total_overtime_cost = 0

            # Benchmarking storage for K-exploration
            w_k_o, L_k_o, d_k_o, tau_k_o = {}, {}, {}, {}

            for day in tqdm(self.D, desc="Processing Days"):
                for s in self.S:
                    self.reset_operators_state(day, s)

                    # Filter requests/operators for current session context
                    R_ds = [i for i in self.R if self.S_i[i] == s and self.D_i[i] == day]
                    if not R_ds: continue

                    O_ds = [o for o in self.O if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_ds) and o in self.O_d[day]]
                    O_ds = [o for o in O_ds if self.e_o.get(o, 0) != 22 * 60]
                    if not O_ds: continue

                    P_ds = list(set(self.P_i[i] for i in R_ds))
                    w_pds = {p: len([i for i in R_ds if self.P_i[i] == p]) for p in P_ds}

                    # Bound calculation via MOST (Minimum Operator Simultaneous Threshold)
                    R_morning_tail = [i for i in self.R if self.S_i[i] == 1 and self.D_i[i] == day
                                      and self.alfa_i[i] >= 16 * 60 and self.beta_i[i] < 18 * 60]
                    min_op_afternoon, _ = self.MOST(R_morning_tail, 16 * 60, 18 * 60)

                    max_operators = len(O_ds)
                    if s == 0:
                        _, m_matrix = self.MOST(R_ds, 420, 750)
                        max_operators -= min_op_afternoon
                    else:
                        _, m_matrix = self.MOST(R_ds, 960, 1320)

                    k_max = min(len(R_ds), max(1, max_operators))
                    for k in range(k_max + 1):
                        w_k_o[k] = copy.deepcopy(self.w_o)
                        L_k_o[k] = copy.deepcopy(self.L_o)
                        d_k_o[k] = copy.deepcopy(self.d_o)
                        tau_k_o[k] = copy.deepcopy(self.tau_o)

                    k_costs, k_tau_c, k_ov_c, k_uns_c, k_down_c, m_k = {}, {}, {}, {}, {}, {}
                    if k_max < 1:
                        unserved = sum(self.T_i[i] for i in R_ds) * self.sigma
                        k_costs[0], k_uns_c[0] = unserved, unserved
                        k_tau_c[0] = k_ov_c[0] = k_down_c[0] = 0

                    # Main cluster count exploration
                    for k in range(1, k_max + 1):
                        self.reset_operators_state(day, s)
                        # --- Phase 1: DAK-Medoids clustering
                        clustering = DAKMedoids(R_ds, P_ds, k, self.tau, w_pds, m_matrix, max_operators, self.rho, self.sigma, self.P_i, self.T_i, self.Q_i, self.lambda_)
                        if not clustering.solve(n_threads=n_threads): continue
                        
                        clusters, n_op_c, unserved_k = clustering.get_clusters(), clustering.get_num_operators(), clustering.get_unserved_requests()
                        m_c = {c: int(np.ceil(n_op_c[c])) for c in range(len(clusters))}
                        m_k[k] = sum(m_c.values())
                        
                        # Apply resource pooling limits
                        if s == 0 and m_k[k] > len(O_ds) - min_op_afternoon: m_k[k] = len(O_ds) - min_op_afternoon
                        elif s == 1 and m_k[k] > len(O_ds): m_k[k] = len(O_ds)

                        # Operator ranking and shift-constrained selection
                        ranked_O_ds = sorted(O_ds, key=lambda o: self.pr_o[o], reverse=True)
                        if s == 0: O_k = ranked_O_ds[:m_k[k]]
                        else:
                            f_t = [o for o in ranked_O_ds if self.turn_o[o] == 1] # Full-turn
                            d_t = [o for o in ranked_O_ds if self.turn_o[o] == 0] # Double-turn
                            O_k = f_t[:min_op_afternoon] + d_t[:max(0, m_k[k]-len(f_t[:min_op_afternoon]))]

                        obj_exact_c = {}
                        for c in range(len(clusters)):
                            R_c = [i for i in clusters[c] if i not in unserved_k]
                            # Sub-cluster operator allocation
                            if s == 1:
                                mu_c_tilde, _ = self.MOST(R_c, 960, 1080)
                                t1 = [o for o in O_k if self.turn_o[o] == 1][:mu_c_tilde]
                                t0 = [o for o in O_k if self.turn_o[o] == 0][:(m_c[c] - mu_c_tilde)]
                                O_c = t0 + t1
                                O_k = [o for o in O_k if o not in O_c]
                            else:
                                O_c, O_k = O_k[:m_c[c]], O_k[m_c[c]:]

                            # State snapshots for refinement
                            e_o_snap = copy.deepcopy(self.e_o)
                            w_snap, L_snap, d_snap, tau_snap = copy.deepcopy(w_k_o[k]), copy.deepcopy(L_k_o[k]), copy.deepcopy(d_k_o[k]), copy.deepcopy(tau_k_o[k])
                            
                            # --- Phase 2: Warm Start (OMCS)
                            w_h, L_h, d_h, tau_h = copy.deepcopy(w_snap), copy.deepcopy(L_snap), copy.deepcopy(d_snap), copy.deepcopy(tau_snap)
                            self.OMCS(R_c, O_c, s, w_h, L_h, d_h, tau_h)
                            
                            # --- Phase 3: Exact Refinement (MIP-HHCRS)
                            res = self.MIP_HHCRS(R_c, O_c, s, e_o_snap, w_snap, L_snap, d_snap, tau_snap, L_h, time_limit=np.ceil(time_limit/k), n_threads=n_threads)
                            obj_exact_c[c], w_k_o[k], L_k_o[k], d_k_o[k], tau_k_o[k] = res

                        # Aggregate subproblem solutions to session result
                        k_tau_c[k] = sum(obj_exact_c[c][0] for c in range(len(clusters)))
                        k_ov_c[k] = sum(obj_exact_c[c][1] for c in range(len(clusters)))
                        k_down_c[k] = sum(obj_exact_c[c][2] for c in range(len(clusters)))
                        k_uns_c[k] = sum(obj_exact_c[c][3] for c in range(len(clusters))) + sum(self.T_i[i]*self.Q_i[i]*self.sigma for i in unserved_k)
                        k_costs[k] = np.round(k_tau_c[k] + k_ov_c[k] + k_uns_c[k] + k_down_c[k], 3)

                    # Greedy selection: pick the K that minimized total estimated cost for this session
                    k_best = min(k_costs, key=k_costs.get)
                    for o in O_ds:
                        self.w_o[o], self.L_o[o], self.d_o[o], self.tau_o[o] = w_k_o[k_best][o], L_k_o[k_best][o], d_k_o[k_best][o], tau_k_o[k_best][o]
                        # Track shift metrics
                        has_m = any(self.D_i[i] == day and self.S_i[i] == 0 and b_i + self.T_i[i] >= 690 for (i, b_i) in self.L_o[o])
                        has_a = any(self.D_i[i] == day and self.S_i[i] == 1 for (i, b_i) in self.L_o[o])
                        if (s == 0 and self.turn_o[o] == 1 and has_m) or (s == 1 and self.turn_o[o] == 1 and has_a): self.number_of_single_shifts[o] += 1
                        elif s == 1 and self.turn_o[o] == 0 and has_a: self.number_of_double_shifts[o] += 1
                    total_routing_cost += k_tau_c[k_best]
                    total_overtime_cost += k_ov_c[k_best]
                    
                    # Report session result
                    session_label = "Morning" if s == 0 else "Afternoon"
                    print(f"  > Day {day} {session_label} Completed. Total Session Cost: {k_costs[k_best]:.2f}")

            # Results reported at the end of the full week for each lambda configuration
            self._report_results(self.lambda_, total_routing_cost, total_overtime_cost, [])

    def MOST(self, R, init_time, end_time, discretization=5):
        """Discretized simultaneous demand bound."""
        n_slots = (end_time - init_time) // discretization
        usage = [0] * n_slots
        matrix = {}
        for i in R:
            for ts in range(n_slots):
                instant = init_time + ts * discretization
                if self.beta_i[i] <= instant < (self.alfa_i[i] + self.T_i[i]):
                    matrix[i, ts], usage[ts] = self.Q_i[i], usage[ts] + self.Q_i[i]
                else: matrix[i, ts] = 0
        return int(np.ceil(max(usage) if usage else 0)), matrix

    def OMCS(self, R, O, s, w_o, L_o, d_o, tau_o):
        """Greedy One-step Minimum Cost Selection heuristic for warm starts."""
        tau_total, ov_total, unserved_c, down_total = 0.0, 0.0, 0.0, 0.0
        activated = set()
        sorted_R = sorted(R, key=lambda idx: (self.alfa_i[idx], -self.T_i[idx]))
        for i in sorted_R:
            current_O = sorted(O, key=lambda op: self.h_o[op] * 60 - w_o[op], reverse=True)
            p_i = self.P_i[i]
            # Pre-calc downtime for all potential operators
            d_i_o = {o: max(self.alfa_i[i] - self.e_o[o] - self.tau.get((self.p_o.get(o, 'h'), p_i), 0), 0) if self.p_o.get(o, 'h') != 'h' else 0 for o in current_O}
            # Feasibility filter
            feasible = [o for o in current_O if self.beta_i[i] >= self.e_o[o] + self.tau.get((self.p_o.get(o, 'h'), p_i), 0) and self.tau.get((self.p_o.get(o, 'h'), p_i), 0) + self.T_i[i] + d_i_o[o] <= self.r_o[o]]
            
            if len(feasible) >= self.Q_i[i]:
                # Assign to Q_i operators with minimal marginal cost
                for _ in range(self.Q_i[i]):
                    costs = {o: (self.rho * self.tau.get((self.p_o[o], p_i), 0) + self.theta_o[o] / 60 * max(0, w_o[o] + self.T_i[i] + self.tau.get((self.p_o[o], p_i), 0) + d_i_o[o] - self.h_o[o] * 60) + self.delta * d_i_o[o]) for o in feasible}
                    o_star = min(costs, key=costs.get)
                    ov_val = max(0, w_o[o_star] + self.T_i[i] + self.tau.get((self.p_o[o_star], p_i), 0) + d_i_o[o_star] - self.h_o[o_star] * 60)
                    ov_total += ov_val * self.theta_o[o_star] / 60.0
                    tau_total += self.tau.get((self.p_o[o_star], p_i), 0) * self.rho
                    b_i = max(self.e_o[o_star] + self.tau.get((self.p_o[o_star], p_i), 0), self.alfa_i[i])
                    L_o[o_star].append((i, b_i))
                    w_o[o_star] += self.T_i[i] + self.tau.get((self.p_o[o_star], p_i), 0) + d_i_o[o_star]
                    self.e_o[o_star], self.r_o[o_star], tau_o[o_star] = b_i + self.T_i[i], self.h_s[s] - (b_i + self.T_i[i]), tau_o[o_star] + self.tau.get((self.p_o[o_star], p_i), 0)
                    d_o[o_star], down_total, self.p_o[o_star] = d_o[o_star] + d_i_o[o_star], down_total + d_i_o[o_star] * self.delta, p_i
                    activated.add(o_star); feasible.remove(o_star)
            else: unserved_c += self.sigma * self.T_i[i] * self.Q_i[i]
        return tau_total, ov_total, down_total, unserved_c, len(activated)

    def MIP_HHCRS(self, R, O, s, e_t_o, w_before, L_before, d_before, tau_before, L_init, time_limit=100, n_threads=10):
        """Mixed-Integer Program for Exact Refinement of a single cluster."""
        env = gp.Env(empty=True)
        env.setParam('OutputFlag', 0)
        env.start()
        model = gp.Model("MIP-HHCRS", env=env)
        M = 1320 # Large constant for timing constraints
        
        # Decision Variables
        y = {o: model.addVar(vtype=GRB.BINARY, name=f"y_{o}") for o in O} # Op active in cluster
        z = {i: model.addVar(vtype=GRB.BINARY, name=f"z_{i}") for i in R} # Request served
        w_hat = {(node, o): model.addVar(lb=0, ub=M, name=f"wh_{node}_{o}") for o in O for node in [self.b_n_o[o], self.e_n_o[o]]}
        d = {(i, o): model.addVar(lb=0, ub=M, name=f"d_{i}_{o}") for o in O for i in R}
        x = {} # Routing variables: arc(i,j) traversed by operator o
        for o in O:
            b_n, e_n = self.b_n_o[o], self.e_n_o[o]
            for i in R:
                for j in R:
                    if i != j: x[i, j, o] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}_{o}")
                x[b_n, i, o] = model.addVar(vtype=GRB.BINARY)
                x[i, e_n, o] = model.addVar(vtype=GRB.BINARY)
        w = {(i, o): model.addVar(lb=0, ub=M, name=f"w_{i}_{o}") for i in R for o in O} # Start times
        u = {(i, o): model.addVar(vtype=GRB.BINARY, name=f"u_{i}_{o}") for i in R for o in O} # Assignment

        # Constraints
        for o in O:
            b_n, e_n, s_end = self.b_n_o[o], self.e_n_o[o], self.h_s[s]
            # Network flow conservation
            model.addConstr(gp.quicksum(x[b_n, j, o] for j in R) == y[o])
            model.addConstr(gp.quicksum(x[i, e_n, o] for i in R) == y[o])
            model.addConstr(w_hat[b_n, o] >= e_t_o[o] * y[o])
            model.addConstr(w_hat[e_n, o] <= s_end)
            model.addConstr(w_hat[b_n, o] <= w_hat[e_n, o])
            # Time window and sequencing
            for j in R:
                others = [v for v in R if v != j]
                model.addConstr(gp.quicksum(x[i, j, o] for i in others + [b_n]) == gp.quicksum(x[j, i, o] for i in others + [e_n]))
                model.addConstr(w_hat[b_n, o] <= w[j, o] + M * (1 - x[b_n, j, o]))
            for i in R:
                o_e = [v for v in R if v != i] + [e_n]
                model.addConstr(gp.quicksum(x[i, j, o] for j in o_e) == u[i, o])
                model.addConstr(w[i, o] + self.T_i[i] <= w_hat[e_n, o] + M * (1 - x[i, e_n, o]))
                model.addConstr(self.alfa_i[i] * u[i, o] <= w[i, o])
                model.addConstr(w[i, o] <= self.beta_i[i] * u[i, o])
                # MTZ-like time propagation
                for j in R:
                    if i != j:
                        # Use tau with tuple keys (id1, id2)
                        t_ij = self.tau.get((self.P_i[i], self.P_i[j]), 0)
                        model.addConstr(w[i, o] + self.T_i[i] + t_ij + d[j, o] <= w[j, o] + M * (1 - x[i, j, o]))
                        model.addConstr(w[i, o] + self.T_i[i] + t_ij + d[j, o] >= w[j, o] - M * (1 - x[i, j, o]))
        for i in R: model.addConstr(gp.quicksum(u[i, o] for o in O) == z[i] * self.Q_i[i])
        
        # Overtime modeling
        over_o = {o: model.addVar(lb=0, name=f"ov_{o}") for o in O}
        for o in O: 
            prev_ov = max(0, w_before[o] - self.h_o[o] * 60)
            model.addConstr(over_o[o] >= w_hat[self.e_n_o[o], o] - w_hat[self.b_n_o[o], o] + w_before[o] - self.h_o[o] * 60 - prev_ov)
        
        # Objective Function
        c_r = gp.quicksum(self.rho * self.tau.get((self.P_i[i], self.P_i[j]), 0) * x[i, j, o] for o in O for i in R for j in R if i != j)
        c_o = gp.quicksum(self.theta_o[o] / 60 * over_o[o] for o in O)
        c_u = gp.quicksum(self.sigma * (1 - z[i]) * self.T_i[i] * self.Q_i[i] for i in R)
        c_d = gp.quicksum(self.delta * d[i, o] for i in R for o in O)
        model.setObjective(c_r + c_o + c_u + c_d, GRB.MINIMIZE)

        model.setParam('TimeLimit', time_limit); model.setParam('Threads', n_threads)
        # Warm start logic
        for o in O:
            init = sorted([(i, b_i) for i, b_i in L_init[o] if i in R], key=lambda x: x[1])
            if init:
                y[o].start = 1
                for idx in range(len(init) - 1): x[init[idx][0], init[idx + 1][0], o].start = 1
                for i, b_i in init: u[i, o].start, w[i, o].start, z[i].start = 1, b_i, 1
        
        model.optimize()
        if model.status in (GRB.OPTIMAL, GRB.TIME_LIMIT) and model.SolCount > 0:
            for i in R:
                if z[i].x > 0.5:
                    for o in O:
                        if u[i, o].x > 0.5: L_before[o].append((i, w[i, o].x)); w_before[o] += self.T_i[i] + d[i, o].x; d_before[o] += d[i, o].x
            for o in O:
                rt = sum(self.tau.get((self.P_i[i], self.P_i[j]), 0) * x[i, j, o].x for i in R for j in R if i != j and x[i, j, o].x > 0.5)
                tau_before[o], w_before[o] = tau_before[o] + rt, w_before[o] + rt
            return (c_r.getValue(), c_o.getValue(), c_d.getValue(), c_u.getValue()), w_before, L_before, d_before, tau_before
        return (0.0, 0.0, 0.0, 0.0), w_before, L_before, d_before, tau_before

    def _report_results(self, lb, tr, to, tcl):
        """Final session summary and stats dumping."""
        served = set(i for o in self.O for (i, _) in self.L_o[o])
        total_time = sum(self.T_i[i] * self.Q_i[i] for i in self.R)
        total_served = sum(self.T_i[i] * self.Q_i[i] for i in served)
        coverage = (total_served / total_time * 100) if total_time > 0 else 0.0
        unserved_t = sum(self.T_i[i] * self.Q_i[i] for i in self.R if i not in served)
        total_d = sum(self.d_o[o] for o in self.O)
        final_c = tr + to + total_d * self.delta + self.sigma * unserved_t
        tcl.append(final_c)

        print("\n" + "="*40)
        print(f" FINAL RESULT - Lambda: {lb}")
        print(f" Total Cost: {final_c:.2f}")
        print(f" Coverage:   {coverage:.2f}%")
        print("="*40 + "\n")
        fn = (f'result_stats_s{self.seed}_{self.n_sample}_{self.delta}_{self.sigma}_{lb}.csv' if self.seed is not None else f'result_stats_NL_{self.delta}_{self.sigma}_{lb}.csv')
        with open(fn, 'w', newline='') as f:
            writer = csv.writer(f, delimiter='|')
            header = ['seed', 'rho', 'theta_o', 'delta', 'sigma', 'lambda', 'Operator', 'Working Time', 'Contracted Time', 'Service Time', 'Number of Visits', 'Number Single Shifts', 'Number of Double Shifts', 'Routing Time', 'Overtime', 'Idle time', 'Routing Cost', 'Overtime Cost', 'Idle time Cost', 'Unserved Time', 'Unserved Cost', 'Total Cost', 'Coverage']
            if self.seed is None: header.pop(0)
            writer.writerow(header)
            for o in self.O:
                ot = max(0.0, self.w_o[o] - self.h_o[o] * 60)
                row = [self.rho, np.round(self.theta_o[o] / 60, 2), self.delta, self.sigma, lb, o, np.round(self.w_o[o], 2), np.round(self.h_o[o] * 60, 2), sum(self.T_i[i] for (i, _) in self.L_o[o]), len(self.L_o[o]), self.number_of_single_shifts[o], self.number_of_double_shifts[o], self.tau_o[o], ot, np.round(self.d_o[o], 2), np.round(self.tau_o[o] * self.rho, 2), np.round(ot * self.theta_o[o] / 60, 2), np.round(self.d_o[o] * self.delta, 2), unserved_t, np.round(unserved_t * self.sigma, 2), np.round(final_c, 2), np.round(coverage / 100, 2)]
                if self.seed is not None: row.insert(0, self.seed)
                writer.writerow(row)
        
        # Trigger dashboard creation
        plot_operator_stats(fn)

        # Generate detailed request-level schedule CSV
        sched_fn = (f'sched_s{self.seed}_{self.n_sample}_{self.delta}_{self.sigma}_{lb}.csv' 
                    if self.seed is not None else f'sched_NL_{self.delta}_{self.sigma}_{lb}.csv')
        
        with open(sched_fn, 'w', newline='') as f:
            writer = csv.writer(f, delimiter='|')
            writer.writerow(['request', 'project', 'day', 'assigned_operator', 'start_time', 'duration'])
            
            # Build an assignment map to handle multi-operator cases for reporting
            for o in self.O:
                for (i, start_t) in self.L_o[o]:
                    # Format: request_id | project_id | day | operator_id | start_time | duration
                    writer.writerow([
                        i, 
                        self.P_i[i], 
                        self.D_i[i], 
                        o, 
                        int(np.round(start_t)), 
                        int(self.T_i[i])
                    ])
        
        print(f" [Schedule] Detailed request assignments saved as: {sched_fn}")

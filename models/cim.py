import numpy as np
import gurobipy as gp
from gurobipy import GRB
import csv
import copy
from models.dak_medoids import DAKMedoids
from utils import plot_operator_stats


class CIM:
    """
    Cluster-based Integrated Matheuristic (CIM) for the Home Health Care
    Routing and Scheduling Problem (HHCRS).

    The algorithm operates in three phases per session:
    1. Clustering: requests are grouped into K clusters using the
       Distribution Aware K-Medoids (DAK-Medoids) MIP model.
    2. Warm Start: an initial feasible assignment is generated via the
       One-step Minimum Cost Selection (OMCS) heuristic.
    3. Exact Refinement: each cluster is solved to optimality (or within
       a time limit) via a MIP formulation (MIP-HHCRS).

    The procedure is iterated over a grid of values for the balancing
    parameter lambda_, which controls the trade-off between routing cost
    and unserved request penalty in the clustering objective.
    """

    def __init__(self, P, R, D, S, O, O_d, K, V_obj, V, V_o_d, K_o, b_o, e_o, H_o, N_p,
                 P_i, D_i, Q_i, K_i, T_i, alfa_i, beta_i, theta_o, G_p, tau, rho,
                 min_oper_required, coords, obj="rov", params=None):
        """
        Constructor for the CIM model.

        Parameters:
            P (list): Set of patients (projects).
            R (list): Set of requests.
            D (list): Set of working days.
            S (list): Set of sessions per day.
            O (list): Set of operators.
            O_d (dict): Operators available on each day.
            K (list): Set of skills.
            V_obj (list): Service node objects indexed by request.
            V (list): Set of all nodes.
            V_o_d (dict): Nodes reachable by operator o on day d.
            K_o (list): Skills possessed by each operator.
            b_o (list): Depot start nodes for operators.
            e_o (list): Depot end nodes for operators.
            H_o (list): Weekly contracted hours for operators.
            N_p (list): Number of patients per project.
            P_i (list): Patient index for each request.
            D_i (list): Day index for each request.
            Q_i (list): Number of operators required per request.
            K_i (list): Skills required for each request.
            T_i (list): Duration (minutes) of each request.
            alfa_i (list): Earliest feasible start time for each request.
            beta_i (list): Latest feasible start time for each request.
            theta_o (list): Overtime cost rate for each operator (per hour).
            G_p (list): Geographic region for each project.
            tau (dict): Travel time between nodes.
            rho (float): Travel cost rate (euros per minute).
            min_oper_required (dict): Minimum operators required per context.
            coords (dict): Geographic coordinates of projects.
            obj (str): Objective variant for OMCS ('rov', 'r', 'sat', 'free').
            params (dict): Optional hyperparameter overrides.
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

        # Classify requests by session
        self.morning_requests = [i for i in self.R if self.V_obj[i].request.max_time_begin <= 12 * 60]
        self.afternoon_requests = [i for i in self.R if self.V_obj[i].request.min_time_begin >= 16 * 60]
        self.S_i = {i: (0 if i in self.morning_requests else 1) for i in self.R}

        # Session duration bounds (in minutes)
        self.h_m = 750   # Morning: 07:00 - 12:30 (with overtime up to 30 min)
        self.h_a = 1320  # Afternoon: 16:00 - 22:00
        self.h_s = {0: self.h_m, 1: self.h_a}
        self.max_ov_session = 60
        self.max_ov_week = 300

        # Hyperparameters (with defaults)
        self.delta = 0      # Down-time penalty weight
        self.sigma = 0.34   # Unserved request penalty weight
        self.lambda_ = 1    # DAK-Medoids balancing parameter
        self.n_sample = len(self.R)
        self.seed = None

        if params:
            self.delta = params.get("delta", self.delta)
            self.sigma = params.get("sigma", self.sigma)
            self.lambda_ = params.get("lambda", self.lambda_)
            self.n_sample = params.get("n", self.n_sample)
            self.seed = params.get("seed", self.seed)

        # Initialize operator state
        self._initialize_tracking_states()

        # Home-to-first-patient travel time set to zero
        for p in self.P:
            self.tau['h', p] = 0

        self.env = gp.Env(empty=True)
        self.env.setParam('OutputFlag', 0)
        self.env.start()

    # --------------------------------------------------------------------------
    # State Management
    # --------------------------------------------------------------------------

    def _initialize_tracking_states(self):
        """Initializes operator tracking dictionaries to their default values."""
        self.L_o = {o: [] for o in self.O}          # Assigned requests per operator
        self.w_o = {o: 0 for o in self.O}          # Cumulative worked minutes
        self.d_o = {o: 0 for o in self.O}          # Cumulative downtime minutes
        self.tau_o = {o: 0 for o in self.O}        # Cumulative routing minutes
        self.SS_o = {o: 0 for o in self.O}         # Single shift count
        self.DS_o = {o: 0 for o in self.O}         # Double shift count
        self.pr_o = {o: 1 for o in self.O}         # Priority index
        self.turn_o = {o: 1 for o in self.O}       # Morning-only (1) or double (0) shift flag
        self.number_of_double_shifts = {o: 0 for o in self.O}
        self.number_of_single_shifts = {o: 0 for o in self.O}
        self.e_o = {}   # Current position time of each operator
        self.p_o = {}   # Current location (project) of each operator
        self.r_o = {}   # Remaining available time for each operator

    def reset_operators_state(self, d, s):
        """
        Resets operator state variables at the beginning of a session.

        Parameters:
            d (int): Day index.
            s (int): Session index (0: morning, 1: afternoon).

        Logic:
            - Morning session: all operators start at 07:00 from home.
            - Afternoon session:
                * Operators who ended the morning session at or after 11:30
                  are excluded (e_o set to 22:00 as sentinel).
                * Operators who worked a morning shift start from 18:00.
                * Operators with no morning shift start from 16:00.
        """
        for o in self.O:
            self.p_o[o] = "h"
            self.pr_o[o] = self.h_o[o] * 60 - self.w_o[o]
            if s == 0:
                self.e_o[o] = 7 * 60
                self.r_o[o] = self.h_m
                self.turn_o[o] = 1
            else:
                self.r_o[o] = self.h_a
                morning_end_times = [b_i + self.T_i[i] for (i, b_i) in self.L_o[o]
                                     if self.D_i[i] == d and self.S_i[i] == 0]
                if any(t >= 690 for t in morning_end_times):  # Ended at or after 11:30
                    self.e_o[o] = 22 * 60   # Sentinel: operator excluded from afternoon
                    self.r_o[o] = 0
                    self.turn_o[o] = 0
                elif morning_end_times:                         # Completed a morning shift
                    self.e_o[o] = 18 * 60
                    self.turn_o[o] = 0
                else:                                           # No morning activity
                    self.e_o[o] = 16 * 60
                    self.turn_o[o] = 1

    # --------------------------------------------------------------------------
    # Data Preprocessing
    # --------------------------------------------------------------------------

    def subsample_data(self, n_sample=45, seed=0):
        """
        Randomly subsamples requests and operators.

        Parameters:
            n_sample (int): Target number of requests to retain.
            seed (int): Random seed for reproducibility.
        """
        np.random.seed(seed)
        n_op = int(np.ceil(n_sample / 20))

        self.R = np.random.choice(self.R, size=min(n_sample, len(self.R)), replace=False).tolist()
        self.morning_requests = [i for i in self.morning_requests if i in self.R]
        self.afternoon_requests = [i for i in self.afternoon_requests if i in self.R]

        self.O = np.random.choice(self.O, size=min(n_op, len(self.O)), replace=False).tolist()
        for d in self.D:
            self.O_d[d] = [o for o in self.O_d[d] if o in self.O]

        self.V_o_d = {(o, d): [i for i in nodes if i in self.R]
                      for (o, d), nodes in self.V_o_d.items() if o in self.O_d[d]}

    # --------------------------------------------------------------------------
    # Optimization Entry Point
    # --------------------------------------------------------------------------

    def optimize(self, n_threads, time_limit):
        """
        Runs the CIM algorithm over a grid of lambda_ values.

        For each lambda_, the full week is solved day by day and session by
        session. For each session, K is swept from 1 to k_max and the
        configuration with minimum total cost is selected.

        Parameters:
            n_threads (int): Maximum threads available to Gurobi.
            time_limit (int): Total time budget (seconds) per session cluster.
        """
        lambda_values = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 8, 10, 50, 100, 500, 1000]
        total_costs_per_lambda = []

        if self.n_sample < len(self.R):
            self.subsample_data(n_sample=self.n_sample, seed=self.seed)

        for lb in lambda_values:
            self.lambda_ = lb
            self._initialize_tracking_states()

            total_routing_cost = 0
            total_overtime_cost = 0

            w_k_o, L_k_o, d_k_o, tau_k_o = {}, {}, {}, {}

            for day in self.D:
                for s in self.S:
                    self.reset_operators_state(day, s)

                    print("Optimizing Day {} Session {} with lambda={}...".format(day, s, self.lambda_))
                    
                    # Active requests and operators for this session
                    R_ds = [i for i in self.R if self.S_i[i] == s and self.D_i[i] == day]
                    if not R_ds:
                        continue

                    O_ds = [o for o in self.O
                            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_ds)
                            and o in self.O_d[day]]
                    O_ds = [o for o in O_ds if self.e_o.get(o, 0) != 22 * 60]

                    P_ds = list(set(self.P_i[i] for i in R_ds))
                    w_pds = {p: len([i for i in R_ds if self.P_i[i] == p]) for p in P_ds}

                    # Compute minimum operator bounds using MOST
                    R_a = [i for i in self.R if self.S_i[i] == 1 and self.D_i[i] == day
                           and self.alfa_i[i] >= 16 * 60 and self.beta_i[i] < 18 * 60]
                    min_op_afternoon, _ = self.MOST(R_a, 16 * 60, 18 * 60)

                    max_operators = len(O_ds)
                    if s == 0:
                        _, m_matrix = self.MOST(R_ds, 7 * 60, 12 * 60 + 30)
                        max_operators -= min_op_afternoon
                    else:
                        _, m_matrix = self.MOST(R_ds, 16 * 60, 22 * 60)

                    # Initialize state snapshots for each k
                    k_max = min(len(R_ds), max_operators)
                    for k in range(k_max + 1):
                        w_k_o[k] = copy.deepcopy(self.w_o)
                        L_k_o[k] = copy.deepcopy(self.L_o)
                        d_k_o[k] = copy.deepcopy(self.d_o)
                        tau_k_o[k] = copy.deepcopy(self.tau_o)

                    k_costs, k_tau_c, k_ov_c, k_uns_c, k_down_c = {}, {}, {}, {}, {}
                    m_k = {}

                    # Degenerate case: no operators available
                    if k_max < 1:
                        unserved = sum(self.T_i[i] for i in R_ds) * self.sigma
                        k_costs[0] = unserved
                        k_uns_c[0] = unserved
                        k_tau_c[0] = k_ov_c[0] = k_down_c[0] = 0

                    for k in range(1, k_max + 1):
                        self.reset_operators_state(day, s)

                        # --- Phase 1: DAK-Medoids Clustering ---
                        clustering = DAKMedoids(
                            R_ds, P_ds, k, self.tau, w_pds, m_matrix,
                            max_operators, self.rho, self.sigma,
                            self.P_i, self.T_i, self.Q_i, self.lambda_
                        )
                        if not clustering.solve(n_threads=n_threads):
                            continue
                        clusters = clustering.get_clusters()
                        n_op_c = clustering.get_num_operators()
                        unserved_k = clustering.get_unserved_requests()
                        m_c = {c: int(np.ceil(n_op_c[c])) for c in range(len(clusters))}
                        m_k[k] = sum(m_c.values())

                        # Cap total operator count to availability
                        if s == 0 and m_k[k] > len(O_ds) - min_op_afternoon:
                            m_k[k] = len(O_ds) - min_op_afternoon
                        elif s == 1 and m_k[k] > len(O_ds):
                            m_k[k] = len(O_ds)

                        # Rank operators by priority and split by turn
                        ranked_O_ds = sorted(O_ds, key=lambda o: self.pr_o[o], reverse=True)
                        if s == 0:
                            O_k = ranked_O_ds[:m_k[k]]
                        else:
                            full_turn = [o for o in ranked_O_ds if self.turn_o[o] == 1]
                            double_turn = [o for o in ranked_O_ds if self.turn_o[o] == 0]
                            O_k = full_turn[:min_op_afternoon]
                            O_k += double_turn[:max(0, m_k[k] - len(O_k))]

                        obj_exact_c = {}
                        for c in range(len(clusters)):
                            R_c = [i for i in clusters[c] if i not in unserved_k]

                            # Afternoon split: balance full-turn and double-turn operators
                            if s == 1:
                                mu_c_tilde, _ = self.MOST(R_c, 16 * 60, 18 * 60)
                                tilde1 = [o for o in O_k if self.turn_o[o] == 1][:mu_c_tilde]
                                tilde0 = [o for o in O_k if self.turn_o[o] == 0][:(m_c[c] - mu_c_tilde)]
                                O_c = tilde0 + tilde1
                                O_k = [o for o in O_k if o not in O_c]
                            else:
                                O_c = O_k[:m_c[c]]
                                O_k = O_k[m_c[c]:]

                            e_o_snap = copy.deepcopy(self.e_o)
                            w_snap = copy.deepcopy(w_k_o[k])
                            L_snap = copy.deepcopy(L_k_o[k])
                            d_snap = copy.deepcopy(d_k_o[k])
                            tau_snap = copy.deepcopy(tau_k_o[k])

                            # --- Phase 2: OMCS Warm Start ---
                            w_h = copy.deepcopy(w_snap)
                            L_h = copy.deepcopy(L_snap)
                            d_h = copy.deepcopy(d_snap)
                            tau_h = copy.deepcopy(tau_snap)
                            self.OMCS(R_c, O_c, s, w_h, L_h, d_h, tau_h)

                            # --- Phase 3: MIP-HHCRS Exact Refinement ---
                            result = self.MIP_HHCRS(
                                R_c, O_c, s, e_o_snap, w_snap, L_snap, d_snap, tau_snap, L_h,
                                time_limit=np.ceil(time_limit / k), n_threads=n_threads
                            )
                            obj_exact_c[c], w_k_o[k], L_k_o[k], d_k_o[k], tau_k_o[k] = result

                        k_tau_c[k] = sum(obj_exact_c[c][0] for c in range(len(clusters)))
                        k_ov_c[k] = sum(obj_exact_c[c][1] for c in range(len(clusters)))
                        k_down_c[k] = sum(obj_exact_c[c][2] for c in range(len(clusters)))
                        k_uns_c[k] = (sum(obj_exact_c[c][3] for c in range(len(clusters)))
                                      + sum(self.T_i[i] * self.Q_i[i] * self.sigma for i in unserved_k))
                        k_costs[k] = np.round(k_tau_c[k] + k_ov_c[k] + k_uns_c[k] + k_down_c[k], 3)

                    # Select best k configuration
                    k_best = min(k_costs, key=k_costs.get)

                    # Commit best solution to global state
                    for o in O_ds:
                        self.w_o[o] = w_k_o[k_best][o]
                        self.L_o[o] = L_k_o[k_best][o]
                        self.d_o[o] = d_k_o[k_best][o]
                        self.tau_o[o] = tau_k_o[k_best][o]

                        has_morning_request = any(self.D_i[i] == day and self.S_i[i] == 0
                                                  and b_i + self.T_i[i] >= 690
                                                  for (i, b_i) in self.L_o[o])
                        has_afternoon_request = any(self.D_i[i] == day and self.S_i[i] == 1
                                                    for (i, b_i) in self.L_o[o])
                        if (s == 0 and self.turn_o[o] == 1 and has_morning_request) or \
                           (s == 1 and self.turn_o[o] == 1 and has_afternoon_request):
                            self.number_of_single_shifts[o] += 1
                        elif s == 1 and self.turn_o[o] == 0 and has_afternoon_request:
                            self.number_of_double_shifts[o] += 1

                    total_routing_cost += k_tau_c[k_best]
                    total_overtime_cost += k_ov_c[k_best]

            self._report_results(self.lambda_, total_routing_cost, total_overtime_cost,
                                 total_costs_per_lambda)

        best_lambda, best_cost = np.argmin(total_costs_per_lambda), np.min(total_costs_per_lambda)
        print("Best lambda: {}, Total Cost: {}".format(best_lambda, best_cost))

    # --------------------------------------------------------------------------
    # Helper Algorithms
    # --------------------------------------------------------------------------

    def MOST(self, R, init_time, end_time):
        """
        Minimum Operator Simultaneous Threshold (MOST).

        Computes a lower bound on the number of operators needed to serve all
        requests in R simultaneously within [init_time, end_time], using a
        5-minute discretization of the session horizon.

        Parameters:
            R (list): Requests to evaluate.
            init_time (int): Session start (minutes since midnight).
            end_time (int): Session end (minutes since midnight).

        Returns:
            (int, dict): Minimum operator count and the occupancy matrix.
        """
        n_slots = (end_time - init_time) // 5
        usage = [0] * n_slots
        t_matrix = {}

        for i in R:
            for ts in range(n_slots):
                instant = init_time + ts * 5
                if self.beta_i[i] <= instant < (self.alfa_i[i] + self.T_i[i]):
                    t_matrix[i, ts] = self.Q_i[i]
                    usage[ts] += self.Q_i[i]
                else:
                    t_matrix[i, ts] = 0

        return int(np.ceil(max(usage) if usage else 0)), t_matrix

    def OMCS(self, R, O, s, w_o, L_o, d_o, tau_o):
        """
        One-step Minimum Cost Selection (OMCS) heuristic.

        Assigns requests one at a time, in order of increasing earliest start
        time. For each request, the operator yielding the minimum marginal cost
        (routing + overtime + downtime) is selected.

        Parameters:
            R (list): Requests to assign.
            O (list): Available operators.
            s (int): Session index.
            w_o (dict): Current worked minutes per operator (modified in-place).
            L_o (dict): Assignment list per operator (modified in-place).
            d_o (dict): Downtime per operator (modified in-place).
            tau_o (dict): Routing time per operator (modified in-place).

        Returns:
            tuple: (routing_cost, overtime_cost, downtime_cost, unserved_cost,
                    number_of_activated_operators)
        """
        tau_total, ov_total, unserved_c, down_total = 0.0, 0.0, 0.0, 0.0
        activated = set()
        sorted_R = sorted(R, key=lambda idx: (self.alfa_i[idx], -self.T_i[idx]))

        for i in sorted_R:
            O = sorted(O, key=lambda op: self.h_o[op] * 60 - w_o[op], reverse=True)
            p_i = self.P_i[i]

            d_i_o = {
                o: max(self.alfa_i[i] - self.e_o[o] - self.tau[self.p_o[o], p_i], 0)
                if self.p_o[o] != 'h' else 0
                for o in O
            }
            feasible = [
                o for o in O
                if self.beta_i[i] >= self.e_o[o] + self.tau[self.p_o[o], p_i]
                and self.tau[self.p_o[o], p_i] + self.T_i[i] + d_i_o[o] <= self.r_o[o]
            ]

            if len(feasible) >= self.Q_i[i]:
                for _ in range(self.Q_i[i]):
                    costs = {}
                    for o in feasible:
                        ov = max(0, w_o[o] + self.T_i[i] + self.tau[self.p_o[o], p_i]
                                 + d_i_o[o] - self.h_o[o] * 60)
                        if self.obj == "rov":
                            costs[o] = (self.rho * self.tau[self.p_o[o], p_i]
                                        + self.theta_o[o] / 60 * ov
                                        + self.delta * d_i_o[o])
                        elif self.obj == "r":
                            costs[o] = self.tau[self.p_o[o], p_i]
                        elif self.obj == "sat":
                            costs[o] = self.r_o[o]
                        else:
                            costs[o] = -self.r_o[o]

                    o_star = min(costs, key=costs.get)
                    ov_val = max(0, w_o[o_star] + self.T_i[i]
                                 + self.tau[self.p_o[o_star], p_i]
                                 + d_i_o[o_star] - self.h_o[o_star] * 60)

                    ov_total += ov_val * self.theta_o[o_star] / 60.0
                    tau_total += self.tau[self.p_o[o_star], p_i] * self.rho

                    b_i = max(self.e_o[o_star] + self.tau[self.p_o[o_star], p_i], self.alfa_i[i])
                    L_o[o_star].append((i, b_i))
                    w_o[o_star] += self.T_i[i] + self.tau[self.p_o[o_star], p_i] + d_i_o[o_star]
                    self.e_o[o_star] = b_i + self.T_i[i]
                    self.r_o[o_star] = self.h_s[s] - self.e_o[o_star]
                    tau_o[o_star] += self.tau[self.p_o[o_star], p_i]
                    d_o[o_star] += d_i_o[o_star]
                    down_total += d_i_o[o_star] * self.delta
                    self.p_o[o_star] = p_i
                    activated.add(o_star)
                    feasible.remove(o_star)
            else:
                unserved_c += self.sigma * self.T_i[i] * self.Q_i[i]

        return tau_total, ov_total, down_total, unserved_c, len(activated)

    # --------------------------------------------------------------------------
    # MIP Subproblem
    # --------------------------------------------------------------------------

    def MIP_HHCRS(self, R, O, s, e_t_o, w_before, L_before, d_before, tau_before,
                  L_init, time_limit=100, n_threads=10):
        """
        MIP subproblem: Home Health Care Routing and Scheduling (MIP-HHCRS).

        Given a set of requests R and operators O for session s, this model
        determines the optimal routing and scheduling, using L_init as a warm
        start point (generated by OMCS).

        Parameters:
            R (list): Requests in the current cluster.
            O (list): Operators assigned to the cluster.
            s (int): Session index (0: morning, 1: afternoon).
            e_t_o (dict): Operator earliest start times in the session.
            w_before (dict): Worked minutes before this session.
            L_before (dict): Assignment lists before this session.
            d_before (dict): Downtime minutes before this session.
            tau_before (dict): Routing minutes before this session.
            L_init (dict): Warm start assignments from OMCS.
            time_limit (float): Time limit in seconds.
            n_threads (int): Gurobi thread count.

        Returns:
            tuple: ((routing_cost, overtime_cost, downtime_cost, unserved_cost),
                    updated w_before, updated L_before, updated d_before,
                    updated tau_before)
        """
        model = gp.Model("MIP-HHCRS", env = self.env)
        M = 22 * 60

        y = {o: model.addVar(vtype=GRB.BINARY, name=f"y_{o}") for o in O}
        z = {i: model.addVar(vtype=GRB.BINARY, name=f"z_{i}") for i in R}

        w_hat = {}
        for o in O:
            for node in [self.b_n_o[o], self.e_n_o[o]]:
                w_hat[node, o] = model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=M,
                                              name=f"wh_{node}_{o}")

        d = {(i, o): model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=M, name=f"d_{i}_{o}")
             for o in O for i in R}

        x = {}
        for o in O:
            b_o, e_o = self.b_n_o[o], self.e_n_o[o]
            for i in R:
                for j in R:
                    if i != j:
                        x[i, j, o] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}_{o}")
                x[b_o, i, o] = model.addVar(vtype=GRB.BINARY, name=f"x_{b_o}_{i}_{o}")
                x[i, e_o, o] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{e_o}_{o}")

        w = {(i, o): model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=M, name=f"w_{i}_{o}")
             for i in R for o in O}
        u = {(i, o): model.addVar(vtype=GRB.BINARY, name=f"u_{i}_{o}") for i in R for o in O}

        # Constraints
        for o in O:
            b_o, e_o = self.b_n_o[o], self.e_n_o[o]
            session_end = 750 if s == 0 else 1320

            model.addConstr(gp.quicksum(x[b_o, j, o] for j in R) == y[o])
            model.addConstr(gp.quicksum(x[i, e_o, o] for i in R) == y[o])
            model.addConstr(w_hat[b_o, o] >= e_t_o[o] * y[o])
            model.addConstr(w_hat[e_o, o] <= session_end)
            model.addConstr(w_hat[b_o, o] <= w_hat[e_o, o])
            model.addConstr(gp.quicksum(u[i, o] for i in R) >= y[o])
            model.addConstr(gp.quicksum(u[i, o] * self.T_i[i] for i in R)
                            <= w_hat[e_o, o] - w_hat[b_o, o])

            for j in R:
                others = [v for v in R if v != j]
                model.addConstr(
                    gp.quicksum(x[i, j, o] for i in others + [b_o]) ==
                    gp.quicksum(x[j, i, o] for i in others + [e_o])
                )
                model.addConstr(w_hat[b_o, o] <= w[j, o] + M * (1 - x[b_o, j, o]))

            for i in R:
                others_e = [v for v in R if v != i] + [e_o]
                model.addConstr(gp.quicksum(x[i, j, o] for j in others_e) == u[i, o])
                model.addConstr(w[i, o] + self.T_i[i] <= w_hat[e_o, o] + M * (1 - x[i, e_o, o]))
                model.addConstr(self.alfa_i[i] * u[i, o] <= w[i, o])
                model.addConstr(w[i, o] <= self.beta_i[i] * u[i, o])
                model.addConstr(d[i, o] <= M * u[i, o])
                model.addConstr(d[i, o] <= M * (1 - x[b_o, i, o]))

                for j in R:
                    if i != j:
                        t_ij = self.tau[self.P_i[i], self.P_i[j]]
                        model.addConstr(w[i, o] + self.T_i[i] + t_ij + d[j, o]
                                        <= w[j, o] + M * (1 - x[i, j, o]))
                        model.addConstr(w[i, o] + self.T_i[i] + t_ij + d[j, o]
                                        >= w[j, o] - M * (1 - x[i, j, o]))

        for i in R:
            model.addConstr(gp.quicksum(u[i, o] for o in O) == z[i] * self.Q_i[i])

        # Overtime variables
        over_o = {o: model.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"ov_{o}") for o in O}
        for o in O:
            prev_ov = max(0, w_before[o] - self.h_o[o] * 60)
            model.addConstr(
                over_o[o] >= w_hat[self.e_n_o[o], o] - w_hat[self.b_n_o[o], o]
                + w_before[o] - self.h_o[o] * 60 - prev_ov
            )

        # Objective (Routing + Overtime + Downtime + Unserved)
        cost_routing = gp.quicksum(
            self.rho * self.tau[self.P_i[i], self.P_i[j]] * x[i, j, o]
            for o in O for i in R for j in R if i != j
        )
        cost_over = gp.quicksum(self.theta_o[o] / 60 * over_o[o] for o in O)
        cost_unserved = gp.quicksum(
            self.sigma * (1 - z[i]) * self.T_i[i] * self.Q_i[i] for i in R
        )
        cost_down = gp.quicksum(self.delta * d[i, o] for i in R for o in O)

        model.setObjective(cost_routing + cost_over + cost_unserved + cost_down, GRB.MINIMIZE)
        model.setParam('TimeLimit', time_limit)
        model.setParam('Threads', n_threads)
        model.setParam('OutputFlag', 0)

        # Warm start from OMCS
        for o in O:
            init = sorted([(i, b_i) for i, b_i in L_init[o] if i in R], key=lambda x: x[1])
            if init:
                y[o].start = 1
                for idx in range(len(init) - 1):
                    x[init[idx][0], init[idx + 1][0], o].start = 1
                for i, b_i in init:
                    u[i, o].start = 1
                    w[i, o].start = b_i
                    z[i].start = 1

        model.optimize()

        if model.status in (GRB.OPTIMAL, GRB.TIME_LIMIT) and model.SolCount > 0:
            for i in R:
                if z[i].x > 0.5:
                    for o in O:
                        if u[i, o].x > 0.5:
                            L_before[o].append((i, w[i, o].x))
                            w_before[o] += self.T_i[i] + d[i, o].x
                            d_before[o] += d[i, o].x
            for o in O:
                rt = sum(
                    self.tau[self.P_i[i], self.P_i[j]] * x[i, j, o].x
                    for i in R for j in R if i != j and x[i, j, o].x > 0.5
                )
                tau_before[o] += rt
                w_before[o] += rt

            return (cost_routing.getValue(), cost_over.getValue(),
                    cost_down.getValue(), cost_unserved.getValue()), \
                   w_before, L_before, d_before, tau_before

        return (0.0, 0.0, 0.0, 0.0), w_before, L_before, d_before, tau_before

    # --------------------------------------------------------------------------
    # Output
    # --------------------------------------------------------------------------

    def _report_results(self, lambda_, total_routing_cost, total_overtime_cost, total_costs_list):
        """
        Computes final KPIs and writes per-operator statistics to a CSV file.

        Parameters:
            lambda_ (float): Current lambda value (used in filename).
            total_routing_cost (float): Aggregated routing cost for the week.
            total_overtime_cost (float): Aggregated overtime cost for the week.
            total_costs_list (list): Accumulator for total costs across lambdas.
        """
        served = set(i for o in self.O for (i, _) in self.L_o[o])
        total_time = sum(self.T_i[i] * self.Q_i[i] for i in self.R)
        total_served_time = sum(self.T_i[i] * self.Q_i[i] for i in served)
        coverage = (total_served_time / total_time * 100) if total_time > 0 else 0.0
        unserved_time = sum(self.T_i[i] * self.Q_i[i] for i in self.R if i not in served)
        total_down = sum(self.d_o[o] for o in self.O)
        final_cost = (total_routing_cost + total_overtime_cost
                      + total_down * self.delta + self.sigma * unserved_time)
        total_costs_list.append(final_cost)

        filename = (f'results/result_stats_s{self.seed}_{self.n_sample}_{self.delta}_{self.sigma}_{lambda_}.csv'
                    if self.seed is not None
                    else f'results/result_stats_{self.delta}_{self.sigma}_{lambda_}.csv')

        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f, delimiter='|')
            header = ['seed', 'rho', 'theta_o', 'delta', 'sigma', 'lambda', 'Operator',
                      'Working Time', 'Contracted Time', 'Service Time', 'Number of Visits',
                      'Number Single Shifts', 'Number of Double Shifts', 'Routing Time',
                      'Overtime', 'Idle time', 'Routing Cost', 'Overtime Cost', 'Idle time Cost',
                      'Unserved Time', 'Unserved Cost', 'Total Cost', 'Coverage']
            if self.seed is None:
                header.pop(0)
            writer.writerow(header)

            for o in self.O:
                t_o = sum(self.T_i[i] for (i, _) in self.L_o[o])
                overtime = max(0.0, self.w_o[o] - self.h_o[o] * 60)
                row = [
                    self.rho, np.round(self.theta_o[o] / 60, 2), self.delta, self.sigma,
                    lambda_, o, np.round(self.w_o[o], 2), np.round(self.h_o[o] * 60, 2),
                    t_o, len(self.L_o[o]), self.number_of_single_shifts[o],
                    self.number_of_double_shifts[o], self.tau_o[o], overtime,
                    np.round(self.d_o[o], 2), np.round(self.tau_o[o] * self.rho, 2),
                    np.round(overtime * self.theta_o[o] / 60, 2),
                    np.round(self.d_o[o] * self.delta, 2),
                    unserved_time, np.round(unserved_time * self.sigma, 2),
                    np.round(final_cost, 2), np.round(coverage / 100, 2)
                ]
                if self.seed is not None:
                    row.insert(0, self.seed)
                writer.writerow(row)
        
        # Trigger dashboard creation
        plot_operator_stats(filename)

        # Generate detailed request-level schedule CSV
        sched_fn = (f'schedules/sched_s{self.seed}_{self.n_sample}_{self.delta}_{self.sigma}_{lambda_}.csv' 
                    if self.seed is not None else f'schedules/sched_NL_{self.delta}_{self.sigma}_{lambda_}.csv')
        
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

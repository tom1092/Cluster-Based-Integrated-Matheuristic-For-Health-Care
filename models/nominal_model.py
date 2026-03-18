"""
This module implements the Nominal Model for the Home Health Care Routing and Scheduling Problem.
It uses Gurobi for mathematical optimization to assign requests to operators over several days and sessions,
minimizing travel costs, overtime, unserved requests, and operator downtime.
"""

import numpy as np
import gurobipy as gp
from gurobipy import GRB

class Nominal:
    """
    Nominal optimization model for Home Health Care Routing and Scheduling.
    """

    def __init__(self, P: list, R: list, D: list, S: list, O: list, O_d: list, K: list, V_obj: list, 
                 V: list, V_o_d: dict, K_o: list, b_o: list, e_o: list, H_o: list, N_p: list, 
                 P_i: list, D_i: list, Q_i: list, K_i: list, T_i: list, alfa_i: list, 
                 beta_i: list, C_o: list, G_p: list, tau: dict, rho: float, 
                 min_oper_required: dict, params: dict = None):
        """
        Initialize the Nominal model with problem data.

        Args:
            P (list): List of patients.
            R (list): List of request indices.
            D (list): List of days.
            S (list): List of sessions (e.g., morning and afternoon).
            O (list): List of operators.
            O_d (list): Operators available for each day.
            K (list): List of skills.
            V_obj (list): List of ServiceNode objects.
            V (list): List of all nodes.
            V_o_d (dict): Nodes reachable by operator o on day d.
            K_o (list): Skills possessed by each operator.
            b_o (list): Starting node for each operator.
            e_o (list): Ending node for each operator.
            H_o (list): Weekly working hours for each operator.
            N_p (list): Number of visits for each patient.
            P_i (list): Patient associated with each request.
            D_i (list): Day associated with each request.
            Q_i (list): Number of operators required for each request.
            K_i (list): Skills required for each request.
            T_i (list): Duration of each request.
            alfa_i (list): Earliest start time for each request.
            beta_i (list): Latest start time for each request.
            C_o (list): Hourly cost for each operator.
            G_p (list): Revenue obtained from each patient (€/week) (NOT USED IN THIS FORMULATION).
            tau (dict): Travel time matrix between projects.
            rho (float): Travel reimbursement rate (e.g., €/minute).
            min_oper_required (dict): Minimum operator requirements.
            params (dict, optional): Dictionary containing 'delta', 'sigma', 'n', and 'seed'.
        """
        # Set MemLimit when creating the environment
        env = gp.Env(empty=True)
        env.setParam('MemLimit', 16)
        env.start()
        
        self.model = gp.Model("Nominal Model", env=env)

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
        self.b_o = b_o
        self.e_o = e_o
        self.H_o = H_o
        self.N_p = N_p
        self.P_i = P_i
        self.D_i = D_i
        self.Q_i = Q_i
        self.K_i = K_i
        self.T_i = T_i
        self.alfa_i = alfa_i
        self.beta_i = beta_i
        self.C_o = C_o
        self.G_p = G_p
        self.min_oper_required = min_oper_required

        # Default penalties
        self.delta = 0      # Penalty for downtime of operators
        self.sigma = 0.2    # Penalty for unserved requests
        self.n_sample = len(self.R)
        self.seed = 0

        if params:
            self.delta = params.get("delta", self.delta)
            self.sigma = params.get("sigma", self.sigma)
            self.n_sample = params.get("n", self.n_sample)
            self.seed = params.get("seed", self.seed)
        
        # Travel parameters
        self.rho = rho  # Reimbourment rate
        self.tau = tau    # Travel times
        self.max_ov_session = 60
        self.max_ov_week = 300

        # Define requests by session
        self.morning_requests = [i for i in self.R if self.V_obj[i].request.max_time_begin <= 12 * 60]
        self.afternoon_requests = [i for i in self.R if self.V_obj[i].request.min_time_begin >= 16 * 60]

    def subsample_data(self, n_sample: int = 45, seed: int = 0):
        """
        Subsamples the current dataset to reduce the problem size for testing.

        Args:
            n_sample (int): Target number of requests to include.
            seed (int): Seed for random selection reproducibility.
        """
        np.random.seed(seed)
        
        # Heuristic: assume each operator can handle at most 20 requests
        n_op = int(np.ceil(n_sample / 20))

        self.R = np.random.choice(self.R, size=min(n_sample, len(self.R)), replace=False).tolist()
        self.morning_requests = [i for i in self.morning_requests if i in self.R]
        self.afternoon_requests = [i for i in self.afternoon_requests if i in self.R]

        # Filter operators
        self.O = np.random.choice(self.O, size=min(n_op, len(self.O)), replace=False).tolist()
        for d in self.D:
            self.O_d[d] = [o for o in self.O_d[d] if o in self.O]

        # Update reachable nodes per operator/day
        self.V_o_d = {(o, d): [i for i in nodes if i in self.R] 
                      for (o, d), nodes in self.V_o_d.items() 
                      if o in self.O_d[d]}

        print("Data subsampled.")
        print("Morning requests:", self.morning_requests)
        print("Afternoon requests:", self.afternoon_requests)

    def filter_data_by_day(self, day: int = 0):
        """
        Filters the model's data to consider only a specific day.

        Args:
            day (int): The index of the day to isolate.
        """
        self.morning_requests = [i for i in self.morning_requests if self.D_i[i] == day]
        self.afternoon_requests = [i for i in self.afternoon_requests if self.D_i[i] == day]
        
        # Narrow down operators and days
        self.O = self.O[:2]
        self.O_d[day] = [o for o in self.O_d[day] if o in self.O]
        self.D = [d for d in self.D if d == day]
        
        # Slice for quick testing if needed (currently limited as per previous code)
        self.afternoon_requests = self.afternoon_requests[:5]
        self.morning_requests = self.morning_requests[:5]
        self.R = self.morning_requests + self.afternoon_requests

        self.V_o_d = {(o, d): [i for i in nodes if i in self.R] 
                      for (o, d), nodes in self.V_o_d.items() if d == day and o in self.O}

        print(f"Requests filtered by day {day}")
        print("Morning requests:", self.morning_requests)
        print("Afternoon requests:", self.afternoon_requests)

    def optimize(self, n_threads: int, time_limit: int):
        """
        Builds and optimizes the Gurobi model.

        Args:
            n_threads (int): Maximum number of threads for Gurobi.
            time_limit (int): Solver time limit in seconds.
        """
        var_type = GRB.BINARY
        M = 22 * 60  # Large constant for time constraints

        print("-" * 33)
        print(f"Fitting with params: delta = {self.delta}, sigma = {self.sigma}")
        print("-" * 33)

        if self.n_sample != len(self.R):
            print(f"Subsampling with n_sample = {self.n_sample} and seed = {self.seed}")
            self.subsample_data(n_sample=self.n_sample, seed=self.seed)

        # Basic feasibility check
        if not set(self.morning_requests).union(set(self.afternoon_requests)) == set(self.R):
            print("Some requests are not categorized as morning or afternoon:")
            for i in self.R:
                if i not in self.morning_requests and i not in self.afternoon_requests:
                    print(f"Request {i} is outside standard session windows.")
            return

        # Compatibility matrix: check if two requests can be served by the same operator back-to-back
        CompR = {}
        for i in self.R:
            for j in self.R:
                if self.D_i[i] == self.D_i[j] and ((i in self.morning_requests and j in self.morning_requests) 
                                                  or (i in self.afternoon_requests and j in self.afternoon_requests)):
                    # Time conflict or same request
                    if (self.alfa_i[i] + self.T_i[i] > self.beta_i[j] and self.alfa_i[j] + self.T_i[j] > self.beta_i[i]) \
                       or (self.beta_i[j] < self.alfa_i[i]) or i == j:
                        CompR[i, j] = 0

        # --- DECISION VARIABLES ---

        # Total overtime for each operator
        OV = self.model.addVars(self.O, vtype=GRB.CONTINUOUS, name="OV", lb=0)

        # z[i] = 1 if request i is served
        z = {}
        for i in self.R:
            z[i] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"z_{i}")
            z[i].BranchPriority = 512

        # y[o, d, s] = 1 if operator o works session s on day d
        y = {}
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    for s in self.S:
                        y[o, d, s] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"y_{o}_{d}_{s}")
                        y[o, d, s].BranchPriority = 1024

        # y_hat[o, d] = 1 if operator o works both sessions on day d (double shift)
        y_hat = {}
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):  
                    y_hat[o, d] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"y_hat_{o}_{d}")
                    y_hat[o, d].BranchPriority = 2048

        # w_hat[i, o, d, s] = session entry/exit times for operator o
        w_hat = {}
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    for i_loc in [self.b_o[o], self.e_o[o]]:
                        for s in self.S:
                            w_hat[i_loc, o, d, s] = self.model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=M, name=f"w_hat_{i_loc}_{o}_{d}_{s}")

        # x[i, j, o, d] = 1 if operator o travels from node i to node j on day d
        x = {}
        for (o, d), nodes in self.V_o_d.items():
            for i in nodes:
                for j in nodes:
                    if i != j and ((i in self.morning_requests and j in self.morning_requests) 
                                   or (i in self.afternoon_requests and j in self.afternoon_requests)):
                        x[i, j, o, d] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"x_{i}_{j}_{o}_{d}")
            
            b_o = self.b_o[o]
            e_o = self.e_o[o]
            for i in nodes:
                x[b_o, i, o, d] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"x_{b_o}_{i}_{o}_{d}")
                x[b_o, i, o, d].BranchPriority = 128
                x[i, e_o, o, d] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"x_{i}_{e_o}_{o}_{d}")
                x[i, e_o, o, d].BranchPriority = 128

        # w[i, o] = start time of service for request i by operator o
        w = {}
        for i in self.R:
            d_idx = self.D_i[i]
            for o in self.O_d[d_idx]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    w[i, o] = self.model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=M, name=f"w_{i}_{o}")

        # u[i, o] = 1 if operator o serves request i
        u = {}
        for i in self.R:
            d_idx = self.D_i[i]
            for o in self.O_d[d_idx]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    u[i, o] = self.model.addVar(vtype=var_type, lb=0, ub=1, name=f"u_{i}_{o}")
                    u[i, o].BranchPriority = 256

        # dt[i, o] = idle time (downtime) of operator o before serving request i
        dt = {}
        for i in self.R:
            d_idx = self.D_i[i]
            for o in self.O_d[d_idx]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    dt[i, o] = self.model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=M, name=f"dt_{i}_{o}")

        # --- CONSTRAINTS ---

        # Constraint 0: Arc filtering for incompatible requests
        for d in self.D:
            for o in self.O_d[d]:
                for (i, j) in CompR.keys():
                    if i != j:
                        if self.D_i[i] == d and self.D_i[j] == d and \
                           ((i in self.morning_requests and j in self.morning_requests) or \
                            (i in self.afternoon_requests and j in self.afternoon_requests)):
                            if set(self.K_i[i]) <= set(self.K_o[o]) and set(self.K_i[j]) <= set(self.K_o[o]) and \
                               (i, j, o, d) in x:
                                self.model.addConstr(x[i, j, o, d] == 0, name=f"incompatibility_{i}_{j}_{o}_{d}")

        # Constraint 1: Leave depot
        for (o, d) in self.V_o_d.keys():
            b_o = self.b_o[o]
            self.model.addConstr(gp.quicksum(x[b_o, j, o, d] for j in self.V_o_d[o, d]) == 
                                gp.quicksum(y[o, d, s] for s in self.S), name=f"leave_depot_{o}_{d}")

        # Constraint 2 & 3: Flow conservation and return to depot
        for (o, d) in self.V_o_d.keys():
            b_o = self.b_o[o]
            e_o = self.e_o[o]
            for j in self.V_o_d[o, d]:
                session_set = self.morning_requests if j in self.morning_requests else self.afternoon_requests
                V_not_j = [v for v in self.V_o_d[o, d] if v != j and v in session_set]
                self.model.addConstr(gp.quicksum(x[i, j, o, d] for i in V_not_j + [b_o]) == 
                                    gp.quicksum(x[j, i, o, d] for i in V_not_j + [e_o]), name=f"flow_{j}_{o}_{d}")

            self.model.addConstr(gp.quicksum(x[i, e_o, o, d] for i in self.V_o_d[o, d]) == 
                                gp.quicksum(y[o, d, s] for s in self.S), name=f"return_depot_{o}_{d}")

        # Constraint 4: Linking arcs and assignment
        for (o, d) in self.V_o_d.keys():
            e_o = self.e_o[o]
            for i in self.V_o_d[o, d]:
                session_set = self.morning_requests if i in self.morning_requests else self.afternoon_requests
                V_not_i = [v for v in self.V_o_d[o, d] if v != i and v in session_set] + [e_o]
                req_idx = self.V_obj[i].request.id
                self.model.addConstr(gp.quicksum(x[i, j, o, d] for j in V_not_i) == u[req_idx, o], name=f"link_arc_u_{i}_{o}_{d}")

        # Constraint 5: Patient coverage requirements
        for i in self.R:
            d_idx = self.D_i[i]
            compatible_ops = [o for o in self.O_d[d_idx] if set(self.K_i[i]) <= set(self.K_o[o])]
            self.model.addConstr(gp.quicksum(u[i, o] for o in compatible_ops) == z[i] * self.Q_i[i], name=f"coverage_{i}")

        # Constraints 6-7: Double shift logic
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    for s in self.S:
                        self.model.addConstr(y_hat[o, d] <= y[o, d, s], name=f"double_shift_link1_{o}_{d}_{s}")
                    self.model.addConstr(y_hat[o, d] >= y[o, d, 0] + y[o, d, 1] - 1, name=f"double_shift_link2_{o}_{d}")

        # Constraints 8-11: Shift time windows
        for d in self.D:          
            for o in self.O_d[d]:
                b_o, e_o = self.b_o[o], self.e_o[o]
                # Morning Shift (approx 7:00 to 12:30, or 11:30 if double)
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == d):
                    self.model.addConstr(w_hat[b_o, o, d, 0] >= 7 * 60 * y[o, d, 0], name=f"m_shift_start_{o}_{d}")
                    self.model.addConstr(w_hat[e_o, o, d, 0] <= 12.5 * 60 * y[o, d, 0] - 60 * y_hat[o, d], name=f"m_shift_end_{o}_{d}")
                # Afternoon Shift (approx 16:00 to 22:00, or 18:00 start if double)
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == d):
                    self.model.addConstr(w_hat[b_o, o, d, 1] >= 16 * 60 * y[o, d, 1] + 2 * 60 * y_hat[o, d], name=f"a_shift_start_{o}_{d}")
                    self.model.addConstr(w_hat[e_o, o, d, 1] <= 22 * 60 * y[o, d, 1], name=f"a_shift_end_{o}_{d}")

        # Constraints 12-14: Scheduling and downtime logic
        for (o, d) in self.V_o_d.keys():
            for i in self.V_o_d[o, d]:
                req_i = self.V_obj[i].request.id
                proj_i = self.V_obj[i].request.project.id
                for j in self.V_o_d[o, d]:
                    if i != j and ((i in self.morning_requests and j in self.morning_requests) or 
                                   (i in self.afternoon_requests and j in self.afternoon_requests)):
                        req_j = self.V_obj[j].request.id
                        proj_j = self.V_obj[j].request.project.id
                        travel = self.tau[proj_i, proj_j]
                        self.model.addConstr(w[req_i, o] + self.T_i[i] + travel + dt[req_j, o] >= w[req_j, o] - M * (1 - x[i, j, o, d]), name=f"seq1_{i}_{j}_{o}_{d}")
                        self.model.addConstr(w[req_i, o] + self.T_i[i] + travel + dt[req_j, o] <= w[req_j, o] + M * (1 - x[i, j, o, d]), name=f"seq2_{i}_{j}_{o}_{d}")
                
                # First node in shift: downtime is zeroed out if starting route
                self.model.addConstr(dt[req_i, o] <= M * (1 - x[self.b_o[o], i, o, d]), name=f"start_dt_{i}_{o}")

        # Link u and dt
        for (i, o) in u.keys():
            self.model.addConstr(dt[i, o] <= M * u[i, o], name=f"dt_u_link_{i}_{o}")

        # Constraints 15-16: Linking session times to first/last nodes
        for (o, d) in self.V_o_d.keys():
            b_o, e_o = self.b_o[o], self.e_o[o]
            for j in self.V_o_d[o, d]:
                req_j = self.V_obj[j].request.id
                s_idx = 0 if j in self.morning_requests else 1
                self.model.addConstr(w_hat[b_o, o, d, s_idx] <= w[req_j, o] + M * (1 - x[b_o, j, o, d]), name=f"sess_start_link_{j}_{o}")
                self.model.addConstr(w[req_j, o] + self.T_i[req_j] <= w_hat[e_o, o, d, s_idx] + M * (1 - x[j, e_o, o, d]), name=f"sess_end_link_{j}_{o}")

        # Constraint 17: Individual request time windows
        for i in self.R:
            d_idx = self.D_i[i]
            for o in self.O_d[d_idx]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    self.model.addConstr(self.alfa_i[i] * u[i, o] <= w[i, o], name=f"win_start_{i}_{o}")
                    self.model.addConstr(w[i, o] <= self.beta_i[i] * u[i, o], name=f"win_end_{i}_{o}")

        # Constraint 18: Operator workload activation
        for d in self.D:
            for o in self.O_d[d]:
                for s_idx, s_reqs in enumerate([self.morning_requests, self.afternoon_requests]):
                    compat = [i for i in s_reqs if self.D_i[i] == d and set(self.K_i[i]) <= set(self.K_o[o])]
                    self.model.addConstr(gp.quicksum(u[i, o] for i in compat) >= y[o, d, s_idx], name=f"op_active_{o}_{d}_{s_idx}")

        # Constraint 19: Overtime calculation
        for o in self.O:
            self.model.addConstr(OV[o] >= gp.quicksum(w_hat[self.e_o[o], o, d, s] - w_hat[self.b_o[o], o, d, s] 
                                                    for d in self.D for s in self.S) - self.H_o[o] * 60, name=f"overtime_{o}")

        # Constraint 24: Shift duration lower bound based on task durations
        for d in self.D:
            for o in self.O_d[d]:
                b_o, e_o = self.b_o[o], self.e_o[o]
                for s_idx, s_reqs in enumerate([self.morning_requests, self.afternoon_requests]):
                    compat = [i for i in s_reqs if self.D_i[i] == d and set(self.K_i[i]) <= set(self.K_o[o])]
                    if compat:
                        # For simpler logic, assume minimal travel time is 0 here
                        self.model.addConstr(gp.quicksum(u[i, o] * self.T_i[i] for i in compat) <= 
                                            w_hat[e_o, o, d, s_idx] - w_hat[b_o, o, d, s_idx], name=f"dur_lb_{o}_{d}_{s_idx}")

        # Constraint 26: Temporal ordering of shift boundaries
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    b_o, e_o = self.b_o[o], self.e_o[o]
                    for s in self.S:
                        self.model.addConstr(w_hat[b_o, o, d, s] <= w_hat[e_o, o, d, s], name=f"temp_order_{o}_{d}_{s}")

        # Constraint 29: MOST (Minimum Operators required at the Same Time) lower bound
        for d in self.D:
            for s_idx, (s_reqs, start, end) in enumerate([(self.morning_requests, 7*60, 12.5*60), 
                                                          (self.afternoon_requests, 16*60, 22*60)]):
                R_ds = [i for i in s_reqs if self.D_i[i] == d]
                if R_ds:
                    _, M_matrix = self.MOST(R_ds, start, end)
                    n_slots = int((end - start) // 10)
                    for t in range(n_slots):
                        self.model.addConstr(gp.quicksum(y[o, d, s_idx] for o in self.O_d[d]) >= 
                                            gp.quicksum(M_matrix[i, t] * z[i] for i in R_ds), name=f"most_lb_{d}_{s_idx}_{t}")

        # Valid inequalities: Routing sub-tour elimination (basic)
        for (o, d), nodes in self.V_o_d.items():
            for i in nodes:
                for j in nodes:
                    if i < j and ((i in self.morning_requests and j in self.morning_requests) or 
                                  (i in self.afternoon_requests and j in self.afternoon_requests)):
                        self.model.addConstr(x[i, j, o, d] + x[j, i, o, d] <= u[i, o], name=f"subtour_{i}_{j}_{o}")
                        self.model.addConstr(x[i, j, o, d] + x[j, i, o, d] <= u[j, o], name=f"subtour_{j}_{i}_{o}")



        # --- OBJECTIVE FUNCTION ---

        total_over_cost = gp.quicksum(self.C_o[o] / 60 * OV[o] for o in self.O)
        
        total_routing_cost = self.rho * gp.quicksum(
            x[i, j, o, d] * self.tau[self.V_obj[i].request.project.id, self.V_obj[j].request.project.id]
            for (o, d), nodes in self.V_o_d.items()
            for i in nodes for j in set(nodes) - {i}
            if (i, j, o, d) in x
        )

        total_unserved_cost = gp.quicksum(self.sigma * (1 - z[i]) * self.T_i[i] * self.Q_i[i] for i in self.R)
        total_downtime_cost = gp.quicksum(self.delta * dt[i, o] for (i, o) in dt.keys())

        self.model.setObjective(total_routing_cost + total_over_cost + total_unserved_cost + total_downtime_cost, GRB.MINIMIZE)

        self.model.setParam('Threads', n_threads)
        self.model.setParam('TimeLimit', time_limit)

        self.model.optimize()

        # Solution Summary
        if self.model.status == GRB.INFEASIBLE:
            print("Model is Infeasible. Computing IIS...")
            self.model.computeIIS()
            for c in self.model.getConstrs():
                if c.IISConstr:
                    print(f"Violated constraint: {c.constrName}")
        else:
            print("\nOptimization completed")
            print(f"Objective value: {self.model.objVal:.2f}")
            print(f"Routing cost: {total_routing_cost.getValue():.2f}")
            print(f"Overtime cost: {total_over_cost.getValue():.2f}")
            print(f"Unserved cost: {total_unserved_cost.getValue():.2f}")
            print(f"Downtime cost: {total_downtime_cost.getValue():.2f}")

    def get_results(self):
        """
        Extracts the values of decision variables from the optimized model.

        Returns:
            tuple: (x, y, z, u, w, w_hat, objVal, objBound, gap)
        """
        x_res, y_res, z_res, u_res, w_res, w_hat_res = {}, {}, {}, {}, {}, {}

        # Extract x variables
        for (o, d), nodes in self.V_o_d.items():
            b_o, e_o = self.b_o[o], self.e_o[o]
            for i in nodes:
                for j in nodes:
                    var = self.model.getVarByName(f'x_{i}_{j}_{o}_{d}')
                    if var: x_res[i, j, o, d] = np.round(var.x, 0)
                
                var_b = self.model.getVarByName(f'x_{b_o}_{i}_{o}_{d}')
                if var_b: x_res[b_o, i, o, d] = np.round(var_b.x, 0)
                
                var_e = self.model.getVarByName(f'x_{i}_{e_o}_{o}_{d}')
                if var_e: x_res[i, e_o, o, d] = np.round(var_e.x, 0)

        # Extract y variables
        for d in self.D:
            for o in self.O_d[d]:
                for s in self.S:
                    var = self.model.getVarByName(f'y_{o}_{d}_{s}')
                    if var: y_res[o, d, s] = np.round(var.x, 0)

        # Extract u and w variables
        for i in self.R:
            d_idx = self.D_i[i]
            for o in self.O_d[d_idx]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    u_var = self.model.getVarByName(f'u_{i}_{o}')
                    w_var = self.model.getVarByName(f'w_{i}_{o}')
                    if u_var: u_res[i, o] = np.round(u_var.x, 0)
                    if w_var: w_res[i, o] = np.round(w_var.x, 0)
        
        # Extract w_hat variables
        for d in self.D:
            for o in self.O_d[d]:
                b_o, e_o = self.b_o[o], self.e_o[o]
                for loc in [b_o, e_o]:
                    for s in self.S:
                        var = self.model.getVarByName(f'w_hat_{loc}_{o}_{d}_{s}')
                        if var: w_hat_res[loc, o, d, s] = np.round(var.x, 0)

        return (x_res, y_res, z_res, u_res, w_res, w_hat_res, 
                self.model.objVal, self.model.objBound, self.model.MIPGap * 100)

    def MOST(self, R: list, init_time: float, end_time: float):
        """
        Calculates a lower bound on the number of operators required to serve requests simultaneously.

        Args:
            R (list): Set of requests to evaluate.
            init_time (float): Start time of the session in minutes.
            end_time (float): End time of the session in minutes.

        Returns:
            tuple: (max_operators, demand_matrix)
        """
        session_duration = end_time - init_time
        n_slots = int(session_duration // 10)
        T = {}

        for i in R:
            for slot in range(n_slots):
                instant = init_time + (slot * 10)
                # Deterministic check: is the request active at this specific instant?
                if self.beta_i[i] <= instant < (self.alfa_i[i] + self.T_i[i]):
                    T[i, slot] = self.Q_i[i]
                else:
                    T[i, slot] = 0

        # Calculate demand per slot
        demand_per_slot = []
        for t in range(n_slots):
            demand_per_slot.append(sum(T[i, t] for i in R))

        max_demand = max(demand_per_slot) if demand_per_slot else 0
        return int(np.ceil(max_demand)), T

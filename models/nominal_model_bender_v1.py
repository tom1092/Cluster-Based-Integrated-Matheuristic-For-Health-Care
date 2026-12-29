
import numpy as np
import gurobipy as gp
from gurobipy import *
import csv
from DOM.service_node import ServiceNode
import time

class NominalModelBenderV1:

    #Constructor
    def __init__(self, P:list, R:list, D:list, S:list, O:list, O_d:list, K:list, V_obj: list, V:list, V_o_d: dict, K_o:list, b_o:list, e_o:list, H_o:list, N_p:list, 
                 P_i:list, D_i:list, Q_i:list, K_i:list, T_i:list, alfa_i:list, beta_i:list, C_o:list, G_p:list, tau: dict, rho: float, 
                 min_oper_required: dict, params: dict = None):
        

        # Set MemLimit when creating the environment
        self.env = gp.Env(empty=True)
        self.env.setParam('MemLimit', 16)  # Set memory limit to 16 GB
        self.env.start()

        self.env.setParam('OutputFlag', 0)  # Disable output
        
        self.master_model = gp.Model("Master Model", env=self.env)
        self.sub_models = [gp.Model("Sub Model: " + str(i), env=self.env) for i in range(len(D))]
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

        self.S_i = {i: 0 if i in self.morning_requests else 1 for i in self.R}

        self.n_opt_cuts = 0
        self.n_feas_cuts = 0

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

       

    

    def MOST(self, R: list, init_time: float, end_time: float, gamma: float = 5):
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
        n_slots = int(session_duration // gamma)
        T = {}

        for i in R:
            for slot in range(n_slots):
                instant = init_time + (slot * gamma)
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


    def initialize_master(self, n_threads:int, time_limit:int):
            
        """
        This method initializes the master model
        The master model selects which operator work on each day
        """


        M = 21*60 + 30


        #----DECISION VARIABLES-----



        #y_o_d_s is a binary variable that is 1 if operator o (available on day d) works on day d in session s if there are request available on day d for operator o
        y = {}
        for d in self.D:
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    for s in self.S:
                        y[o, d, s] = self.master_model.addVar(vtype=GRB.BINARY, name="y_"+str(o)+"_"+str(d)+"_"+str(s))


        #y_hat[o, d] = 1 if operator o works both sessions on day d (double shift)
        y_hat = {}
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):  
                    y_hat[o, d] = self.master_model.addVar(vtype=GRB.BINARY, lb=0, ub=1, name=f"y_hat_{o}_{d}")
                    y_hat[o, d].BranchPriority = 2048


        

        w_hat = {}
        for d in self.D:
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    b_o = self.b_o[o]
                    e_o = self.e_o[o]
                    for i in [b_o, e_o]:
                        for s in self.S:
                            w_hat[i, o, d, s] = self.master_model.addVar(vtype=GRB.CONTINUOUS, lb = 0, ub = M, name="w_hat_"+str(i)+"_"+str(o)+"_"+str(d)+"_"+str(s))

        z = {}
        for i in self.R:
            z[i] = self.master_model.addVar(vtype=GRB.BINARY, lb=0, ub=1, name=f"z_{i}")
            z[i].BranchPriority = 512


        v = {}
        for o in self.O:
            v[o] = self.master_model.addVar(vtype = GRB.CONTINUOUS, lb = 0, name = f"v_{o}")

        #Routing cost for each session of each day
        r = {}
        for d in self.D:
            for s in self.S:
                r[d, s] = self.master_model.addVar(vtype = GRB.CONTINUOUS, lb = 0, name = f"r_{d}_{s}")


        #idle time cost for each session of each day
        idle = {}
        for d in self.D:
            for s in self.S:
                idle[d, s] = self.master_model.addVar(vtype = GRB.CONTINUOUS, lb = 0, name = f"idle_{d}_{s}")



        unserved_cost = self.master_model.addVar(vtype=GRB.CONTINUOUS, name="unserved_cost", lb=0)
        overtime_cost = self.master_model.addVar(vtype=GRB.CONTINUOUS, name="overtime_cost", lb=0)
        routing_cost = self.master_model.addVar(vtype=GRB.CONTINUOUS, name="routing_cost", lb=0)
        idle_cost = self.master_model.addVar(vtype=GRB.CONTINUOUS, name="idle_cost", lb=0)


        #----CONSTRAINTS-----
        

        # Constraints (10 - 11) Double shift logic 
        for d in self.D:
            for o in self.O_d[d]:
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    for s in self.S:
                        self.master_model.addConstr(y_hat[o, d] <= y[o, d, s], name=f"double_shift_link1_{o}_{d}_{s}")
                    self.master_model.addConstr(y_hat[o, d] >= y[o, d, 0] + y[o, d, 1] - 1, name=f"double_shift_link2_{o}_{d}")



        #Constraint (12)
        #If operator works on day d then he must begin his morning shift not before the seven
        for d in self.D:          
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o in the morning
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == d):
                    b_o = self.b_o[o]
                    self.master_model.addConstr(w_hat[b_o, o, d, 0] >= 7*60*y[o, d, 0], name = f"constraint_8_{o}_{d}")


        
        
        #Constraint (13)
        for d in self.D:            
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o in the morning
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == d):
                    e_o =  self.e_o[o]
                    self.master_model.addConstr(w_hat[e_o, o, d, 0] <= (12*60 + 30)*y[o, d, 0] - 60*y_hat[o, d], name = f"constraint_9_{o}_{d}")



        #Constraint (14)
        for d in self.D:            
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o in the afternoon
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == d):
                    b_o = self.b_o[o]
                    self.master_model.addConstr(w_hat[b_o, o, d, 1] >= 16*60*y[o, d, 1] + 2*60*y_hat[o, d], name = f"constraint_10_{o}_{d}")



        #Constraint (15)
        for d in self.D:           
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o in the afternoon
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == d):
                    e_o = self.e_o[o]
                    self.master_model.addConstr(w_hat[e_o, o, d, 1] <= (21.5*60 + 30)*y[o, d, 1], name = f"constraint_11_{o}_{d}")






        #Constraint (24) Overtime calculation
        for o in self.O:
            e_o = self.e_o[o]
            b_o = self.b_o[o]

            #Set of days compatible with operator o for availability and skills compatibility           
            days_operator_works = [d for d in self.D if o in self.O_d[d] and any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d)]
            self.master_model.addConstr(gp.quicksum(w_hat[e_o, o, d, s] - w_hat[b_o, o, d, s] for d in days_operator_works for s in self.S) - self.H_o[o]*60 <= v[o], name = f"constraint_16_{o}")






        #####VALID INEQ######

        # VALID INEQ 25: MOST (Minimum Operators required at the Same Time) lower bound
        for d in self.D:
            for s_idx, (s_reqs, start, end) in enumerate([(self.morning_requests, 7*60, 12.5*60), 
                                                        (self.afternoon_requests, 16*60, 22*60)]):
                R_ds = [i for i in s_reqs if self.D_i[i] == d]
                if R_ds:
                    gamma = 5
                    m, M_matrix = self.MOST(R_ds, start, end, gamma)
                    #print(f"Day {d}, Session {s_idx}: MOST lower bound = {m}")
                    n_slots = int((end - start) // gamma)
                    compatible_operators = [o for o in self.O_d[d] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_ds)]
                    for t in range(n_slots):
                        self.master_model.addConstr(gp.quicksum(y[o, d, s_idx] for o in compatible_operators) >= 
                                            gp.quicksum(M_matrix[i, t] * z[i] for i in R_ds), name=f"most_lb_{d}_{s_idx}_{t}")

        # MOST Upper bound: the total number of operators in a session can't be greater than the number of operators
        # needed to serve the selected requests in that session
        for d in self.D:
            for s in self.S:
                R_ds = [i for i in self.R if self.D_i[i] == d and self.S_i[i] == s]
                if R_ds:
                    compatible_operators = [o for o in self.O_d[d] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_ds)]
                    self.master_model.addConstr(gp.quicksum(y[o, d, s] for o in compatible_operators) <= gp.quicksum(self.Q_i[i]*z[i] for i in R_ds), name=f"most_ub_{d}_{s}")
                    

        # Valid inequalities (27) (Temporal orderings: time of departure of operator must be less than time of arrival of operator for each session of each day)
        for d in self.D:
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    b_o = self.b_o[o]
                    e_o = self.e_o[o]
                    self.master_model.addConstr(w_hat[b_o, o, d, 0] <= w_hat[e_o, o, d, 0], name = f"constraint_12_{o}_{d}_0")
                    self.master_model.addConstr(w_hat[b_o, o, d, 1] <= w_hat[e_o, o, d, 1], name = f"constraint_12_{o}_{d}_1")

        
        # Valid ineq (28) capacity constraint for each day and session:
        for d in self.D:
            for s in self.S:
                R_ds = [i for i in self.R if self.D_i[i] == d and self.S_i[i] == s]
                if R_ds:
                    compatible_operators = [o for o in self.O_d[d] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_ds)]
                    self.master_model.addConstr(gp.quicksum(y[o, d, s] for o in compatible_operators) <= len(compatible_operators), name=f"capacity_{d}_{s}")
        

        
        self.master_model.addConstr(unserved_cost >= gp.quicksum(self.sigma * (1 - z[i]) * self.T_i[i] * self.Q_i[i] for i in self.R))
        self.master_model.addConstr(overtime_cost >= gp.quicksum(self.C_o[o] * v[o] for o in self.O))
        self.master_model.addConstr(routing_cost >= gp.quicksum(r[d, s] for d in self.D for s in self.S))
        self.master_model.addConstr(idle_cost >= gp.quicksum(idle[d, s] for d in self.D for s in self.S))


       

        #Set the objective function
        self.master_model.setObjective(unserved_cost + overtime_cost + routing_cost + idle_cost, GRB.MINIMIZE)

        self.master_model.setParam('Threads', n_threads)
        self.master_model.setParam('TimeLimit', time_limit)

        
        self.master_model.update()



    def initialize_sub(self, n_threads:int, time_limit:int, y_values:dict, z_values:dict, day:int):


        """
        This method optimizes a subproblem of the master model using the Bender's decomposition
        The subproblem is the routing and scheduling problem for a specific day
        """


        self.sub_models[day] = gp.Model("Sub Model " + str(day), env=self.env)



        #----DECISION VARIABLES-----

        M = 21*60 + 30
        R_d = [i for i in self.R if self.D_i[i] == day]
       
        morning_requests_of_day = [i for i in R_d if self.S_i[i] == 0]
        afternoon_requests_of_day = [i for i in R_d if self.S_i[i] == 1]


        z = self.sub_models[day].addVars(R_d, vtype=GRB.BINARY, name="z")

        # for i in range(len(self.P)):
        #     z[i].lb = 1

        #x_i_j_o is a binary variable that is 1 if operator o (available on day d) travels on arc i-j on day d
        x = {}
        for o in self.O_d[day]:
            for i in R_d:
                for j in R_d:
                    #Here we consider only the arcs between requests in the same session
                    if i != j and ((i in self.morning_requests and j in self.morning_requests) or (i in self.afternoon_requests and j in self.afternoon_requests)):
                        x[i, j, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="x_"+str(i)+"_"+str(j)+"_"+str(o))
            
            b_o = self.b_o[o]
            e_o = self.e_o[o]
            for i in R_d:
                x[b_o, i, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="x_"+str(b_o)+"_"+str(i)+"_"+str(o))
            
            for i in R_d:
                x[i, e_o, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="x_"+str(i)+"_"+str(e_o)+"_"+str(o))


        #u_i_o is a binary variable that is 1 if operator o (which is available on the day of request i and it has the relative skills) serves request i
        u = {}
        for i in R_d:
            for o in self.O_d[day]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    u[i, o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="u_"+str(i)+"_"+str(o)) # type: ignore


        #y_o_d_s is a binary variable that is 1 if operator o (available on day d) works on day d in session s if there are request available on day d for operator o
        y = {}
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                for s in self.S:    
                    y[o, s] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="y_"+str(o)+"_"+str(s))


        #y_hat[o] = 1 if operator o works both sessions on day d (double shift)
        y_hat = {}
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                y_hat[o] = self.sub_models[day].addVar(vtype=GRB.BINARY, name="y_hat_"+str(o))
        


        #w_i_o is the starting time of the service of request i by operator o (if the day of request i is available for operator o and the relative skills are compatible)
        w = {}
        for i in R_d:
            for o in self.O_d[day]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    w[i, o] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, lb = 0, ub = M, name="w_"+str(i)+"_"+str(o)) # type: ignore



        #\hat{w}_i_o_d_s is the time of day d in sessions s when operator o (available on day d) begin/ends (i=0, i=1) the working shift
        w_hat = {}
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                b_o = self.b_o[o]
                e_o = self.e_o[o]
                for i in [b_o, e_o]:
                    for s in self.S:
                        w_hat[i, o, s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, lb = 0, ub = M, name="w_hat_"+str(i)+"_"+str(o)+"_"+str(s))


        #Idle time
        d_io = {}
        for i in R_d:
            compatible_operators = [o for o in self.O_d[day] if set(self.K_i[i]) <= set(self.K_o[o])]
            for o in compatible_operators:
                d_io[i, o] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, lb = 0, name="d_"+str(i)+"_"+str(o))            


        #Variables to store the partial objective function value
        routing_cost = {}
        idle_cost = {}
        for s in self.S:
            routing_cost[s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, name=f"routing_cost_{s}", lb = 0)
            idle_cost[s] = self.sub_models[day].addVar(vtype=GRB.CONTINUOUS, name=f"idle_cost_{s}", lb = 0)
        


        #Take time from here
        import time
        start_time = time.perf_counter()
                
        #----CONSTRAINTS-----
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d):
                #Set values of y variables to the values of the variables y of the master model
                for s in self.S:   
                    self.sub_models[day].addConstr(y[o, s] == y_values[o, day, s], name = f"constraint_1_bis_{o}_{day}_{s}")



        #Set the values of z variables to the values of the variables z of the master model
        for i in R_d:
            self.sub_models[day].addConstr(z[i] == z_values[i], name = f"constraint_1_bis_{i}")

        
        

        #Constraint (5)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            b_o = self.b_o[o]
            self.sub_models[day].addConstr(gp.quicksum(x[b_o, j, o] for j in R_d) == gp.quicksum(y[o, s] for s in self.S), name = f"constraint_2_{o}_{day}")



        # Constraint (6)
        # Flow conservation
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            b_o = self.b_o[o]
            e_o = self.e_o[o]
            for j in R_d:      
                r_not_j = [i for i in R_d if self.S_i[i] == self.S_i[j] and i != j]
                self.sub_models[day].addConstr(gp.quicksum(x[i, j, o] for i in r_not_j + [b_o]) == gp.quicksum(x[j, i, o] for i in r_not_j + [e_o]), name = f"constraint_3m_{j}_{o}")
        

        #Constraint (7)
        for o in self.O_d[day]:
            e_o = self.e_o[o]
            compatible_requests = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o])]
            self.sub_models[day].addConstr(gp.quicksum(x[i, e_o, o] for i in compatible_requests) == gp.quicksum(y[o, s] for s in self.S), name = f"constraint_4_{o}_{day}")



        #Constraint (8)
        #If an operator serves a request i, then he must travel at least an arc from i to another request j or to the end-node
        for o in self.O_d[day]:
            compatible_requests_morning = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o]) and self.S_i[i] == 0]
            for i in compatible_requests_morning:
                self.sub_models[day].addConstr(gp.quicksum(x[i, j, o] for j in compatible_requests_morning + [self.e_o[o]] if j != i) == u[i, o], name = f"constraint_8_{i}_{o}_{day}")
            compatible_requests_afternoon = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o]) and self.S_i[i] == 1]
            for i in compatible_requests_afternoon:
                self.sub_models[day].addConstr(gp.quicksum(x[i, j, o] for j in compatible_requests_afternoon + [self.e_o[o]] if j != i) == u[i, o], name = f"constraint_8_{i}_{o}_{day}")

        
        # Constraint 9 Link z and u
        for i in R_d:
            day_index = self.D_i[i]
            if day_index == day:
                compatible_operators = [o for o in self.O_d[day_index] if set(self.K_i[i]) <= set(self.K_o[o])]
                self.sub_models[day].addConstr(gp.quicksum(u[i, o] for o in compatible_operators) == z[i] * self.Q_i[i], name = f"constraint_link_z_y_{i}")



        # Constraints (10 - 11) Double shift logic 
        for o in self.O_d[day]:
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == day):
                for s in self.S:
                    self.sub_models[day].addConstr(y_hat[o] <= y[o, s], name=f"double_shift_link1_{o}_{day}_{s}")
                self.sub_models[day].addConstr(y_hat[o] >= y[o, 0] + y[o, 1] - 1, name=f"double_shift_link2_{o}_{day}")


        #Constraint (12)
        #If operator works on day d then he must begin his morning shift not before the seven
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the morning
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == day):
                b_o = self.b_o[o]
                self.sub_models[day].addConstr(w_hat[b_o, o, 0] >= 7*60*y[o, 0], name = f"constraint_8_{o}_{day}")

        
            
        #Constraint (13)
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the morning
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.morning_requests if self.D_i[i] == day):
                e_o =  self.e_o[o]
                self.sub_models[day].addConstr(w_hat[e_o, o, 0] <= (12*60 + 30)*y[o, 0] - 60*y_hat[o], name = f"constraint_9_{o}_{day}")



        #Constraint (14) 
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the afternoon
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == day):
                b_o = self.b_o[o]
                self.sub_models[day].addConstr(w_hat[b_o, o, 1] >= 16*60*y[o, 1] + 2*60*y_hat[o], name = f"constraint_10_{o}_{day}")


        #Constraint (15)
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o in the afternoon
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.afternoon_requests if self.D_i[i] == day):
                e_o = self.e_o[o]
                self.sub_models[day].addConstr(w_hat[e_o, o, 1] <= (21.5*60 + 30)*y[o, 1], name = f"constraint_11_{o}_{day}")


        #Constraint (16 - 17)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            compatible_requests = [i for i in R_d if set(self.K_i[i]) <= set(self.K_o[o])]
            for i in compatible_requests:
                for j in compatible_requests:
                    if i != j and self.S_i[i] == self.S_i[j]:
                        self.sub_models[day].addConstr(w[i, o] + self.T_i[i] + self.tau[self.P_i[i], self.P_i[j]] + d_io[j, o] <= w[j, o] + M * (1 - x[i, j, o]), name=f"constraint_16_{i}_{j}_{o}_{day}")
                        self.sub_models[day].addConstr(w[i, o] + self.T_i[i] + self.tau[self.P_i[i], self.P_i[j]] + d_io[j, o] >= w[j, o] - M * (1 - x[i, j, o]), name=f"constraint_17_{i}_{j}_{o}_{day}")
                        
        
        #Constraint (18) link d and u
        for i in R_d:
            for o in self.O_d[day_index]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    self.sub_models[day].addConstr(d_io[i, o] <= M * u[i, o], name = f"constraint_18_{i}_{o}")


        #Constraint (19)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            compatible_requests = [i for i in R_d if set(self.K_i[i])<= set(self.K_o[o])]
            for i in compatible_requests:
                b_o = self.b_o[o]
                if i in self.morning_requests:
                    self.sub_models[day].addConstr(w_hat[b_o, o, 0]  <= w[i, o] + M * (1 - x[b_o, i, o]), name = f"constraint_19_{i}_{o}")
                else:
                    self.sub_models[day].addConstr(w_hat[b_o, o, 1]  <= w[i, o] + M * (1 - x[b_o, i, o]), name = f"constraint_19_{i}_{o}")



        #Constraint (20)
        for o in self.O_d[day]:
            #Create the constraints only if the day is the one we are considering in the subproblem
            compatible_requests = [i for i in R_d if set(self.K_i[i])<= set(self.K_o[o])]
            for i in compatible_requests:
                e_o = self.e_o[o]
                #if request i is in the morning session
                if i in self.morning_requests:
                    self.sub_models[day].addConstr(w[i, o] + self.T_i[i] <= w_hat[e_o, o, 0] + M * (1 - x[i, e_o, o]), name = f"constraint_20_{i}_{o}_{day}")
                else:
                    self.sub_models[day].addConstr(w[i, o] + self.T_i[i] <= w_hat[e_o, o, 1] + M * (1 - x[i, e_o, o]), name = f"constraint_20bis_{i}_{o}_{day}")



        #Constraint (21)
        for o in self.O_d[day]:
            compatible_requests = [i for i in R_d if set(self.K_i[i])<= set(self.K_o[o])]
            for i in compatible_requests:
                self.sub_models[day].addConstr(self.alfa_i[i]*u[i, o] <= w[i, o], name = f"constraint_21_{i}_{o}")
                self.sub_models[day].addConstr(w[i, o] <= self.beta_i[i]*u[i, o], name = f"constraint_21bis_{i}_{o}")


        #Constraint (23)
        for s in self.S:
            for o in self.O_d[day]:
                self.sub_models[day].addConstr(y[o, s] <= gp.quicksum(u[i, o] for i in R_d if self.S_i[i]== s), name = f"constraint_23_{o}_{day}_{s}")
           

        

       
        end_time = time.perf_counter()
        total_time = end_time - start_time

        #----OBJECTIVE FUNCTION-----
        for s in self.S:
            self.sub_models[day].addConstr(routing_cost[s] >= self.rho * gp.quicksum(x[i, j, o]*self.tau[self.P_i[i], self.P_i[j]] for o in self.O_d[day] for i in R_d for j in R_d if set(self.K_i[i]) <= set(self.K_o[o]) and set(self.K_i[j]) <= set(self.K_o[o]) and self.S_i[i] == self.S_i[j] and self.S_i[i] == s and i != j), name = f"routing_cost_{s}_{day}")
            self.sub_models[day].addConstr(idle_cost[s] >= self.delta * gp.quicksum(d_io[i, o] for i in R_d for o in self.O_d[day] if set(self.K_i[i]) <= set(self.K_o[o]) and self.S_i[i] == s), name = f"idle_cost_{s}_{day}")


        #Set the objective function for the subproblem is only the rounting cost
        self.sub_models[day].setObjective(sum(routing_cost[s] for s in self.S) + sum(idle_cost[s] for s in self.S), GRB.MINIMIZE)
        
        self.sub_models[day].setParam('Threads', n_threads)
        self.sub_models[day].setParam('TimeLimit', time_limit)
        



    def optimize(self, n_threads:int, time_limit:int):
            

        """
        This method optimizes the model
        """

        start_time = time.perf_counter()

        print(f"{'Current UB':>15} {'LB (master obj)':>18} {'n_opt_cuts':>12} {'n_feas_cuts':>13} {'gap (%)':>12} {'time (s)':>12}")

        if self.n_sample != len(self.R):
            self.subsample_data(n_sample=self.n_sample, seed=self.seed)

        self.initialize_master(n_threads, time_limit)

        optimal = False
        current_ub = float('inf')
        current_lb = float('-inf')
        while time.perf_counter() - start_time < time_limit and not optimal:
            self.master_model.optimize()

            if self.master_model.SolCount > 0:
                
                #Extract the values of the variables y_hat and w_hat
                w_hat_values = {}
                y_values = {}
                z_values = {}
                y_hat_values = {}
                #u_values = {}
                for d in self.D:
                    for o in self.O_d[d]:
                        #if there are requests on day d with skills compatible with operator o
                        if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                            b_o = self.b_o[o]
                            e_o = self.e_o[o]
                            for i in [b_o, e_o]:
                                for s in self.S:
                                    w_hat_values[i, o, d, s] = self.master_model.getVarByName(f'w_hat_{i}_{o}_{d}_{s}').x
                                    w_hat_values[i, o, d, s] = np.round(w_hat_values[i, o, d, s], 0)
                            y_hat_values[o, d] = np.round(self.master_model.getVarByName(f'y_hat_{o}_{d}').x, 0) 

                            for s in self.S:
                                y_values[o, d, s] = self.master_model.getVarByName(f'y_{o}_{d}_{s}').x
                                y_values[o, d, s] = np.round(y_values[o, d, s], 0)

                for i in self.R:
                    #Create the binary variables for the requests only if the day is the one we are considering in the subproblem
                    z_values[i] = self.master_model.getVarByName(f'z_{i}').x
                    z_values[i] = np.round(z_values[i], 0)
                
                
                overtime_cost = self.master_model.getVarByName("overtime_cost").x
                unserved_cost = self.master_model.getVarByName("unserved_cost").x

               

                #extract the objective value of the master model
                current_lb = self.master_model.objVal
                current_gap = (current_ub - current_lb) / current_ub * 100 if current_ub != float('inf') else float('inf')
                if abs(current_lb - current_ub) < 1e-6:
                    optimal = True
                    print(f"{current_ub:15.2f} {current_lb:18.2f} {self.n_opt_cuts:12d} {self.n_feas_cuts:13d} {current_gap:12.2f} {time.perf_counter() - start_time:12.2f}")
                    print("Optimal solution found.")
                    print("Routing cost:", self.master_model.getVarByName("routing_cost").x)
                    print("Overtime cost:", overtime_cost)
                    print("Idle cost:", self.master_model.getVarByName("idle_cost").x)
                    print("Unserved cost:", unserved_cost)
                    print("Unserved requests:", [i for i in self.R if z_values[i] == 0])
                    print("Assigned shifts to operators:", {(o, d): [s for s in self.S if y_values[o, d, s] == 1] for o in self.O_d[day] for d in self.D})
       
                    break

                
               
                #Optimize the subproblems
                opts_day = {}
                for day in self.D:
                    self.initialize_sub(n_threads, time_limit, y_values, z_values, day)
                    #Optimize the model
                    self.sub_models[day].optimize()

                    #If the subproblem is infeasible, we add a feasibility cut
                    if self.sub_models[day].status == GRB.INFEASIBLE:

                        self.add_violated_constraint(day, y_values, y_hat_values, z_values)
                        #input()
                        self.master_model.update()

                    
                    #If the subproblem is optimal, we impose a optimality cut
                    elif self.sub_models[day].status == GRB.OPTIMAL:
                        opts_day[day] = self.sub_models[day].objVal
                        self.add_optimality_cut(day, y_values, y_hat_values,z_values)
                        self.master_model.update()

                       

                #If all the subproblems are optimal, we got a feasible solution so we update the best UB
                if len(opts_day) == len(self.D):
                    
                    #Print the optimal solution        
                    idle_cost = sum(self.sub_models[day].getVarByName(f"idle_cost_{s}").x for s in self.S for day in self.D)
                    routing_cost = sum(self.sub_models[day].getVarByName(f"routing_cost_{s}").x for s in self.S for day in self.D)
                    
                    #Compute the real overtime cost
                    w_hat_values = {}
                    init_shift_o = {}
                    working_time = {o: 0 for o in self.O}
                    init_shift = {o: 0 for o in self.O}
                    end_shift = {o: 0 for o in self.O}
                    for d in self.D:
                        for o in self.O_d[d]:
                            #if there are requests on day d with skills compatible with operator o
                            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                                for s in self.S:
                                    R_s = [i for i in self.R if self.D_i[i] == d and self.S_i[i] == s]
                                    sub_u_io = {(i, o): self.sub_models[d].getVarByName(f"u_{i}_{o}").x for i in R_s for o in self.O_d[d] if set(self.K_i[i]) <= set(self.K_o[o])}
                                    if any(sub_u_io[i, o] == 1 for i in R_s):
                                        sub_w_io = {(i, o): self.sub_models[d].getVarByName(f"w_{i}_{o}").x for i in R_s for o in self.O_d[d] if set(self.K_i[i]) <= set(self.K_o[o])}
                                        init_shift[o] = min(sub_w_io[i, o] for i in R_s if sub_u_io[i, o] == 1)
                                        end_shift[o] = max(sub_w_io[i, o] + self.T_i[i] for i in R_s if sub_u_io[i, o] == 1)
                                    else:
                                        init_shift[o] = 0
                                        end_shift[o] = 0
                                    working_time[o] += end_shift[o] - init_shift[o]
                    
                    overtime_cost = sum(self.C_o[o]/60 * max(0, working_time[o] - self.H_o[o]*60) for o in self.O)


                    total_cost = routing_cost + idle_cost + overtime_cost + unserved_cost

                    
                    if current_ub > total_cost:
                        current_ub = total_cost
                        
                    

                print(f"{current_ub:15.2f} {current_lb:18.2f} {self.n_opt_cuts:12d} {self.n_feas_cuts:13d} {current_gap:12.2f} {time.perf_counter() - start_time:12.2f}")
           
            else:
                print("Master model is infeasible, no feasible solution found")
                #print the IIS
                self.master_model.computeIIS()

                #print which constraints are infeasible in human readable format
                print("The following constraints are infeasible:")
                for c in self.master_model.getConstrs():
                    if c.IISConstr:
                        coeffs = []
                        print(c.constrName)
                        #Print the constraints with variables and their coefficients and the inequality
                        #Usa getRow(c) per ottenere solo le variabili e i coefficienti del vincolo c
                        row_expr = self.master_model.getRow(c)
                        for i in range(row_expr.size()):
                            var = row_expr.getVar(i)   # Ottieni la i-esima variabile nell'espressione
                            coeff = row_expr.getCoeff(i)  # Ottieni il coefficiente della i-esima variabile
                            coeffs.append((var.VarName, coeff))  # Salva il nome della variabile e il coefficiente
                        
                        # Costruisci una stringa leggibile per il vincolo
                        lhs_str = " + ".join([f"{coeff} * {var_name}" for var_name, coeff in coeffs])
                        rhs = c.RHS  # Ottieni il lato destro del vincolo violato
                        sense = c.Sense  # Ottieni il senso del vincolo (≤, =, ≥)
                        
                        # Determina il simbolo del senso del vincolo
                        if sense == '<':
                            sense_str = "<="
                        elif sense == '>':
                            sense_str = ">="
                        elif sense == '=':
                            sense_str = "="
                        else:
                            sense_str = "?"

                        # Stampa il vincolo in formato leggibile
                        print(f"{lhs_str} {sense_str} {rhs}")
                self.master_model.write("IIS.ilp")
                break
        
        


    def add_optimality_cut(self, day: int, y_values: dict, y_hat_values: dict, z_values: dict):
        """
        This method adds the optimality cut to the master model and prints the cut.
        """

        # Add the optimality cut to the master model
        master_z = {}
        master_y = {}
        master_w_hat = {}
        sub_w_hat = {}

        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == day):
                b_o = self.b_o[o]
                e_o = self.e_o[o]
                for i in [b_o, e_o]:
                    for s in self.S:
                        master_w_hat[i, o, day, s] = self.master_model.getVarByName("w_hat_"+str(i)+"_"+str(o)+"_"+str(day)+"_"+str(s))
                        sub_w_hat[i, o, s] = self.sub_models[day].getVarByName("w_hat_"+str(i)+"_"+str(o)+"_"+str(s)).x

        R_d = [i for i in self.R if self.D_i[i] == day]
        for i in R_d:
            master_z[i] = self.master_model.getVarByName("z_"+str(i))
        
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == day):
                for s in self.S:
                    master_y[o, day, s] = self.master_model.getVarByName("y_"+str(o)+"_"+str(day)+"_"+str(s))
                master_y_hat = {o: self.master_model.getVarByName("y_hat_"+str(o)+"_"+str(day)) for o in self.O_d[day]}
        
        #Get master model objective variables for the day
        master_routing_cost = {s: self.master_model.getVarByName("routing_cost_"+str(day)+"_"+str(s)) for s in self.S}
        master_idle_cost_day = {s: self.master_model.getVarByName("idle_cost_"+str(day)+"_"+str(s)) for s in self.S}

        sub_routing_cost = {}
        sub_idle_cost_day = {}
        master_routing_cost = {}
        master_idle_cost_day = {}
        for s in self.S:
            sub_routing_cost[s] = self.sub_models[day].getVarByName("routing_cost_"+str(s)).x
            
            sub_idle_cost_day[s] = self.sub_models[day].getVarByName("idle_cost_"+str(s)).x
            
            #Get master model objective variables for the day
            master_routing_cost[s] = self.master_model.getVarByName("r_"+str(day)+"_"+str(s))
            master_idle_cost_day[s] = self.master_model.getVarByName("idle_"+str(day)+"_"+str(s))
            
        
        
        #Add the optimality cut to the master model

        #Morning Session:
        R_s = [i for i in R_d if self.S_i[i] == 0]
        compatible_operators = [o for o in self.O_d[day] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d if self.S_i[i] == 0)]
        M = len(compatible_operators) + 1
        #M = 100
        if R_s and compatible_operators:

            sub_u_io = {(i, o): self.sub_models[day].getVarByName("u_"+str(i)+"_"+str(o)).x for i in R_s for o in compatible_operators}
            sub_w_io = {(i, o): self.sub_models[day].getVarByName("w_"+str(i)+"_"+str(o)).x for i in R_s for o in compatible_operators}
            
            #Get the real shift for each operator
            init_shift = {}
            end_shift = {}
            for o in compatible_operators:
                if any(sub_u_io[i, o] == 1 for i in R_s):
                    init_shift[o] = min(sub_w_io[i, o] for i in R_s if sub_u_io[i, o] == 1)
                    end_shift[o] = max(sub_w_io[i, o] + self.T_i[i] for i in R_s if sub_u_io[i, o] == 1)
                else:
                    init_shift[o] = 0
                    end_shift[o] = 0
            
            #print("z values for day", day, ":", {i: z_values[i] for i in R_d})
            z_opt_cut_piece_morning = sum(z_values[i] for i in R_d if self.S_i[i] == 0) - gp.quicksum(master_z[i] for i in R_d if self.S_i[i] == 0 and z_values[i] == 1)
            y_opt_cut_piece_morning = sum(y_values[o, day, 0] for o in self.O_d[day]) - gp.quicksum(master_y[o, day, 0] for o in self.O_d[day])
            y_opt_cut_piece_discounted = sum(y_hat_values[o, day] for o in self.O_d[day]) - gp.quicksum(master_y_hat[o] for o in self.O_d[day])


            
            delta_s_morning_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_morning_major_"+str(day))
            delta_s_morning_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_morning_minor_"+str(day))
            delta_s_morning_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_morning_equal_"+str(day))

            delta_ds_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_ds_major_"+str(day))
            delta_ds_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_ds_minor_"+str(day))
            delta_ds_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_ds_equal_"+str(day))

            self.master_model.addConstr(y_opt_cut_piece_morning >= 1 - (1 - delta_s_morning_major)*M, name="delta_s_morning_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_morning <= - 1 + (1 - delta_s_morning_minor)*M, name="delta_s_morning_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_morning >= (delta_s_morning_equal - 1)*M, name="delta_s_morning_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_morning <= (1 - delta_s_morning_equal)*M, name="delta_s_morning_partition_"+str(day))
            self.master_model.addConstr(delta_s_morning_major + delta_s_morning_minor + delta_s_morning_equal == 1, name="delta_s_morning_partition_"+str(day))


            self.master_model.addConstr(y_opt_cut_piece_discounted >= 1 - (1 - delta_ds_major)*M, name="delta_ds_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_discounted <= - 1 + (1 - delta_ds_minor)*M, name="delta_ds_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_discounted >= (delta_ds_equal - 1)*M, name="delta_ds_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_discounted <= (1 - delta_ds_equal)*M , name="delta_ds_partition_"+str(day))
            self.master_model.addConstr(delta_ds_major + delta_ds_minor + delta_ds_equal == 1, name="delta_ds_partition_"+str(day))



            rhs_opt_cut_morning = (1 - z_opt_cut_piece_morning - (1 - delta_s_morning_equal) - (1 - delta_ds_equal))


            
            

            if sub_routing_cost[0] > 0:

                #Routing Cost Cut
                lhs_routing_morning = master_routing_cost[0]
                
                self.master_model.addConstr(lhs_routing_morning >= sub_routing_cost[0] * rhs_opt_cut_morning, name="optimality_cut_routing_cost_day_"+str(day)+"_session_0_b")

                #print(f"Added optimality cut for day {day}, morning session: lhs = {lhs_routing_morning}, rhs = {rhs_opt_cut_morning}")
                self.n_opt_cuts += 1

            if sub_idle_cost_day[0] > 0:

                #Idle Cost Cut
                lhs_idle_morning = master_idle_cost_day[0]

                self.master_model.addConstr(lhs_idle_morning >= sub_idle_cost_day[0] * rhs_opt_cut_morning, name="optimality_cut_idle_cost_day_"+str(day)+"_session_0")
                self.n_opt_cuts += 1
        
        

        #Afternoon Session:
        R_s = [i for i in R_d if self.S_i[i] == 1]
        compatible_operators = [o for o in self.O_d[day] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d if self.S_i[i] == 1)]

        M = len(compatible_operators) + 1
        #M = 100
        if R_s and compatible_operators:
            sub_u_io = {(i, o): self.sub_models[day].getVarByName("u_"+str(i)+"_"+str(o)).x for i in R_s for o in compatible_operators}
            sub_w_io = {(i, o): self.sub_models[day].getVarByName("w_"+str(i)+"_"+str(o)).x for i in R_s for o in compatible_operators}
            
            #Get the real shift for each operator
            init_shift = {}
            end_shift = {}
            for o in compatible_operators:
                if any(sub_u_io[i, o] == 1 for i in R_s):
                    init_shift[o] = min(sub_w_io[i, o] for i in R_s if sub_u_io[i, o] == 1)
                    end_shift[o] = max(sub_w_io[i, o] + self.T_i[i] for i in R_s if sub_u_io[i, o] == 1)
                else:
                    init_shift[o] = 0
                    end_shift[o] = 0

            z_opt_cut_piece_afternoon = sum(z_values[i] for i in R_d if self.S_i[i] == 1) - gp.quicksum(master_z[i] for i in R_d if self.S_i[i] == 1 and z_values[i] == 1)
            y_opt_cut_piece_afternoon = sum(y_values[o, day, 1] for o in self.O_d[day]) - gp.quicksum(master_y[o, day, 1] for o in self.O_d[day])
            y_opt_cut_piece_discounted = sum(y_hat_values[o, day] for o in self.O_d[day]) - gp.quicksum(master_y_hat[o] for o in self.O_d[day])


            delta_s_afternoon_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_afternoon_major_"+str(day))
            delta_s_afternoon_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_afternoon_minor_"+str(day))
            delta_s_afternoon_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_afternoon_equal_"+str(day))

            delta_ds_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_ds_major_"+str(day))
            delta_ds_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_ds_minor_"+str(day))
            delta_ds_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_ds_equal_"+str(day))
            
            self.master_model.addConstr(y_opt_cut_piece_afternoon >= 1 - (1 - delta_s_afternoon_major) * M, name="delta_s_afternoon_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_afternoon <= - 1 + (1 - delta_s_afternoon_minor) * M, name="delta_s_afternoon_constr_"+str(day)+"_2")
            self.master_model.addConstr(y_opt_cut_piece_afternoon >= (delta_s_afternoon_equal - 1) * M, name="delta_s_afternoon_constr_"+str(day)+"_3")
            self.master_model.addConstr(y_opt_cut_piece_afternoon <= (1 - delta_s_afternoon_equal) * M, name="delta_s_afternoon_partition_"+str(day))
            self.master_model.addConstr(delta_s_afternoon_major + delta_s_afternoon_minor + delta_s_afternoon_equal == 1, name="delta_s_afternoon_partition_"+str(day))


            self.master_model.addConstr(y_opt_cut_piece_discounted >= 1 - (1 - delta_ds_major)*M, name="delta_ds_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_discounted <= - 1 + (1 - delta_ds_minor)*M, name="delta_ds_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_discounted >= (delta_ds_equal - 1)*M, name="delta_ds_constr_"+str(day))
            self.master_model.addConstr(y_opt_cut_piece_discounted <= (1 - delta_ds_equal)*M , name="delta_ds_partition_"+str(day))
            self.master_model.addConstr(delta_ds_major + delta_ds_minor + delta_ds_equal == 1, name="delta_ds_partition_"+str(day))


            rhs_opt_cut_afternoon = (1 - z_opt_cut_piece_afternoon - (1 - delta_s_afternoon_equal) - (1 - delta_ds_equal))
            
            
           

            if sub_routing_cost[1] > 0:
                
                #Routing Cost Cut
                lhs_routing_afternoon = master_routing_cost[1]
                self.master_model.addConstr(lhs_routing_afternoon >= sub_routing_cost[1]*rhs_opt_cut_afternoon, name="optimality_cut_routing_cost_day_"+str(day)+"_session_1")
                self.n_opt_cuts += 1

            if sub_idle_cost_day[1] > 0:

                #Idle Cost Cut
                lhs_idle_afternoon = master_idle_cost_day[1]
                self.master_model.addConstr(lhs_idle_afternoon >= sub_idle_cost_day[1]*rhs_opt_cut_afternoon, name="optimality_cut_idle_cost_day_"+str(day)+"_session_1")
                self.n_opt_cuts += 1


    def add_violated_constraint(self, day: int, y_values:dict, y_hat_values:dict, z_values: dict):
        """
        This method adds the feasibility cut to the master model and prints the constraint.
        """

        
        #NO GOOD CUTS FOR THE WHOLE DAY

        master_z = {}
        master_y = {}
        R_d = [i for i in self.R if self.D_i[i] == day]
        for i in R_d:
            master_z[i] = self.master_model.getVarByName("z_"+str(i))
        for o in self.O_d[day]:
            #if there are requests on day d with skills compatible with operator o
            if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == day):
                for s in self.S:
                    master_y[o, day, s] = self.master_model.getVarByName("y_"+str(o)+"_"+str(day)+"_"+str(s))
                    master_y_hat = {(o, day): self.master_model.getVarByName("y_hat_"+str(o)+"_"+str(day)) for o in self.O_d[day]}


        compatible_operators = [o for o in self.O_d[day] if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in R_d)]
        M = len(compatible_operators) + 1

        
        if R_d and compatible_operators:

            z_feas_cut_piece =  gp.quicksum(master_z[i] for i in R_d if z_values[i] == 1) - sum(z_values[i] for i in R_d)
            y_feas_cut_piece_morning = sum(y_values[o, day, 0] for o in self.O_d[day]) - gp.quicksum(master_y[o, day, 0] for o in self.O_d[day])
            y_feas_cut_piece_double = sum(y_hat_values[o, day] for o in self.O_d[day]) - gp.quicksum(master_y_hat[o, day] for o in self.O_d[day])
            y_feas_cut_piece_afternoon = sum(y_values[o, day, 1] for o in self.O_d[day]) - gp.quicksum(master_y[o, day, 1] for o in self.O_d[day])

            delta_s_morning_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_morning_major_"+str(day))
            delta_s_morning_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_morning_minor_"+str(day))
            delta_s_morning_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_morning_equal_"+str(day))
            

            self.master_model.addConstr(y_feas_cut_piece_morning >= 1 - (1 - delta_s_morning_major)*M, name="delta_s_morning_constr_"+str(day))
            self.master_model.addConstr(y_feas_cut_piece_morning <= - 1 + (1 - delta_s_morning_minor)*M, name="delta_s_morning_constr_"+str(day))
            self.master_model.addConstr(y_feas_cut_piece_morning >= (delta_s_morning_equal - 1)*M, name="delta_s_morning_constr_"+str(day))
            self.master_model.addConstr(y_feas_cut_piece_morning <= (1 - delta_s_morning_equal)*M, name="delta_s_morning_partition_"+str(day))
            self.master_model.addConstr(delta_s_morning_major + delta_s_morning_minor + delta_s_morning_equal == 1, name="delta_s_morning_partition_"+str(day))


            delta_s_double_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_double_major_"+str(day))
            delta_s_double_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_double_minor_"+str(day))
            delta_s_double_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_double_equal_"+str(day))

    
            self.master_model.addConstr(y_feas_cut_piece_double >= 1 - (1 - delta_s_double_major) * M, name="delta_s_double_constr_"+str(day))
            self.master_model.addConstr(y_feas_cut_piece_double <= - 1 + (1 - delta_s_double_minor) * M, name="delta_s_double_constr_"+str(day)+"_2")
            self.master_model.addConstr(y_feas_cut_piece_double >= (delta_s_double_equal - 1) * M, name="delta_s_double_constr_"+str(day)+"_3")
            self.master_model.addConstr(y_feas_cut_piece_double <= (1 - delta_s_double_equal) * M, name="delta_s_double_partition_"+str(day))
            self.master_model.addConstr(delta_s_double_major + delta_s_double_minor + delta_s_double_equal == 1, name="delta_s_double_partition_"+str(day))


            delta_s_afternoon_major = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_afternoon_major_"+str(day))
            delta_s_afternoon_minor = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_afternoon_minor_"+str(day))
            delta_s_afternoon_equal = self.master_model.addVar(vtype = GRB.BINARY, name="delta_s_afternoon_equal_"+str(day))

            self.master_model.addConstr(y_feas_cut_piece_afternoon >= 1 - (1 - delta_s_afternoon_major) * M, name="delta_s_afternoon_constr_"+str(day))
            self.master_model.addConstr(y_feas_cut_piece_afternoon <= - 1 + (1 - delta_s_afternoon_minor) * M, name="delta_s_afternoon_constr_"+str(day)+"_2")
            self.master_model.addConstr(y_feas_cut_piece_afternoon >= (delta_s_afternoon_equal - 1) * M, name="delta_s_afternoon_constr_"+str(day)+"_3")
            self.master_model.addConstr(y_feas_cut_piece_afternoon <= (1 - delta_s_afternoon_equal) * M, name="delta_s_afternoon_partition_"+str(day))
            self.master_model.addConstr(delta_s_afternoon_major + delta_s_afternoon_minor + delta_s_afternoon_equal == 1, name="delta_s_afternoon_partition_"+str(day))


            rhs_no_good_cut = 2 - delta_s_morning_equal - delta_s_double_equal - delta_s_afternoon_equal
            lhs_no_good_cut = z_feas_cut_piece

            self.master_model.addConstr(lhs_no_good_cut <= rhs_no_good_cut, name="no_good_cut_day_"+str(day))

            self.n_feas_cuts += 1


            
        

    def get_results(self):

        #Create dictionaries to store the results
        x_results = {}
        y_results = {}
        z_results = {}
        u_results = {}
        w_results = {}
        w_hat_results = {}


        overtime_cost = self.master_model.objVal
        routing_cost = np.sum([self.sub_models[day].getVarByName("total_cost_routing").x for day in self.D])

        #Extract the results
        for (key, nodes) in self.V_o_d.items():
                o = key[0]
                d = key[1]
                for i in nodes:
                    for j in nodes:
                        if i != j and ((i in self.morning_requests and j in self.morning_requests) or (i in self.afternoon_requests and j in self.afternoon_requests)):
                            x_results[i, j, o, d] = self.sub_models[d].getVarByName(f'x_{i}_{j}_{o}_{d}').x
                            x_results[i, j, o, d] = np.round(x_results[i, j, o, d], 0)
               
                b_o = self.b_o[o]
                for j in nodes:
                    x_results[b_o, j, o, d] = self.sub_models[d].getVarByName(f'x_{b_o}_{j}_{o}_{d}').x
                    x_results[b_o, j, o, d] = np.round(x_results[b_o, j, o, d], 0)
                e_o = self.e_o[o]
                for i in nodes:
                    x_results[i, e_o, o, d] = self.sub_models[d].getVarByName(f'x_{i}_{e_o}_{o}_{d}').x
                    x_results[i, e_o, o, d] = np.round(x_results[i, e_o, o, d], 0)


        for d in self.D:
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    for s in self.S:
                        y_results[o, d, s] = self.master_model.getVarByName(f'y_{o}_{d}_{s}').x
                        y_results[o, d, s] = np.round(y_results[o, d, s], 0)


        for i in self.R:
            day_index = self.D_i[i]
            for o in self.O_d[day_index]:
                if set(self.K_i[i]) <= set(self.K_o[o]):
                    u_results[i, o] = self.sub_models[day_index].getVarByName(f'u_{i}_{o}').x
                    u_results[i, o] = np.round(u_results[i, o], 0)
                    w_results[i, o] = np.round(self.sub_models[day_index].getVarByName(f'w_{i}_{o}').x, 0)
        
        for d in self.D:
            for o in self.O_d[d]:
                #if there are requests on day d with skills compatible with operator o
                if any(set(self.K_i[i]) <= set(self.K_o[o]) for i in self.R if self.D_i[i] == d):
                    b_o = self.b_o[o]
                    e_o = self.e_o[o]
                    for i in [b_o, e_o]:
                        for s in self.S:
                            w_hat_results[i, o, d, s] = np.round(self.master_model.getVarByName(f'w_hat_{i}_{o}_{d}_{s}').x, 0)


        
        return x_results, y_results, z_results, u_results, w_results, w_hat_results, self.master_model.objVal, self.master_model.objBound, self.master_model.MIPGap*100
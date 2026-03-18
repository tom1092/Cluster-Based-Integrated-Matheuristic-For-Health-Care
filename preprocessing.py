import csv
import numpy as np
import logging

from DOM.project import Project
from DOM.operatorP import Operator
from DOM.request import Request
from DOM.skill import Skill
from DOM.operator_node import OperatorNode
from DOM.service_node import ServiceNode
from utils import hours_to_minutes


class PreprocessingModule:
    """
    Handles data ingestion from CSV files and builds Domain Object Model (DOM) instances.
    Responsible for initializing projects, operators, requests, and skills.
    """

    def __init__(self, projects_file: str, operators_file: str, 
                 requests_file: str, skills_file: str):
        """
        Initializes the preprocessing module with dataset paths.
        """
        self.projects_file = projects_file
        self.operators_file = operators_file
        self.requests_file = requests_file
        self.skills_file = skills_file

        # Raw data storage
        self.projects = []
        self.operators = []
        self.requests = []
        self.skills = []

        # Object storage (DOM)
        self.projects_objs = []
        self.operators_objs = []
        self.requests_objs = []
        self.skills_objs = []
        self.op_node_objs = []
        self.service_node_objs = []

    def _read_csv(self, file_path):
        """Internal helper to read a CSV file into a list of dicts."""
        data = []
        try:
            with open(file_path, newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    data.append(row)
        except FileNotFoundError:
            logging.error(f"CSV file not found: {file_path}")
        return data

    def read_all_data(self):
        """Reads all raw data from CSV files."""
        self.projects = self._read_csv(self.projects_file)
        self.operators = self._read_csv(self.operators_file)
        self.requests = self._read_csv(self.requests_file)
        self.skills = self._read_csv(self.skills_file)

    def initialize_projects(self):
        """Creates Project objects."""
        for row in self.projects:
            # Defaulting revenue to 100 as in original implementation
            p = Project(
                id=int(row['id']),
                name=row['name'],
                surname=row['surname'],
                address=row['address'],
                city=row['city'],
                country=row['country'],
                zip_code=int(float(row['zip_code'])),
                weekly_revenue=100.0
            )
            self.projects_objs.append(p)

    def initialize_operators(self):
        """Creates Operator objects and associated Begin/End nodes."""
        for row in self.operators:
            o = Operator(
                id=int(row['id']),
                name=row['name'],
                surname=row['surname'],
                address=row['address'],
                city=row['city'],
                country=row['country'],
                zip_code=int(float(row['zip_code'])),
                skills=[int(s) for s in row['skills'].split("-")],
                hourly_rate=float(row['hourly_rate']),
                max_weekly_hours=int(float(row['max_weekly_hours'])),
                available_days=[int(d) for d in row['available_days'].split("-")]
            )
            self.operators_objs.append(o)

            # Create operator infrastructure nodes (Depots: Begin 'ob' and End 'oe')
            node_name = f"{o.name}_{o.surname}_node"
            self.op_node_objs.append(OperatorNode(node_name, "ob", o))
            self.op_node_objs.append(OperatorNode(node_name, "oe", o))

    def initialize_requests(self):
        """Creates Request objects and Service nodes, and links them to Projects."""
        for row in self.requests:
            project_idx = int(row['project_id'])
            # Assuming project_id is an index in the list
            if project_idx < len(self.projects_objs):
                proj = self.projects_objs[project_idx]
                req = Request(
                    id=int(row['id']),
                    project=proj,
                    skills=[int(s) for s in row['skills'].split("-")],
                    duration=int(float(row['duration'])),
                    min_time_begin=np.round(hours_to_minutes(float(row['min_time_begin'])), 0),
                    max_time_begin=np.round(hours_to_minutes(float(row['max_time_begin'])), 0),
                    day=int(row['day']),
                    n_operators_required=int(row['n_operators_required'])
                )
                self.requests_objs.append(req)
                self.service_node_objs.append(ServiceNode(req))
            else:
                logging.warning(f"Request {row['id']} references invalid project index {project_idx}")

        # Link requests back to projects for easier reverse lookup
        for proj in self.projects_objs:
            proj.requests = [r for r in self.requests_objs if r.project.id == proj.id]

    def initialize_skills(self):
        """Creates Skill objects."""
        for row in self.skills:
            self.skills_objs.append(Skill(int(row['id']), row['name'], row['description']))

    def build_objects(self):
        """Orchestrates the full preprocessing and object creation sequence."""
        self.read_all_data()
        self.initialize_projects()
        self.initialize_operators()
        self.initialize_requests()
        self.initialize_skills()

        return (self.projects_objs, self.operators_objs, self.requests_objs, 
                self.skills_objs, self.op_node_objs, self.service_node_objs)
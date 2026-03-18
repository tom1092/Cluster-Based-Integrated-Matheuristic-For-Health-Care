#This class represents a session of service erogations
#can be a morning or afternoon session and it has an associated day
class Session:
    def __init__(self, id: int, s_type: str, day: int):
        self.id = id
        self.day = day
        self.s_type = s_type

        #---DECISION ATTRIBUTES----
        #The operators that are assigned to the session
        self.operators = None

    def __str__(self):
        return f"Session {self.id} on {self.day} of type {self.s_type} "
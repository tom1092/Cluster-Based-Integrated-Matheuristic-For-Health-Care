#This class represents a skill object

class Skill:
    def __init__(self, id: int, name: str, description: str = ""):
        self.id = id
        self.name = name
        self.description = description
    
    def __str__(self):
        return f"Skill {self.name} with id {self.id}"
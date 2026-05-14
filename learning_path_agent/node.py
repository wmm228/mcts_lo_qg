import numpy as np

class PathNode:
    def __init__(self, thought, question, bloom_level, parent=None):
        self.thought = thought
        self.question = question
        self.bloom_level = bloom_level
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0.0
        self.prior = 1.0 # For UCT if needed, or simple mean value
        
    def is_leaf(self):
        return len(self.children) == 0
    
    def is_virtual_root(self):
        return self.bloom_level == "Virtual Root"
    
    def uct_score(self, c_puct=1.414):
        if self.visits == 0:
            return float('inf')
        
        # Standard UCT: Q + U
        # Q = value / visits
        # U = c * sqrt(log(parent.visits) / visits)
        
        q_value = self.value / self.visits
        
        if self.parent:
            parent_visits = self.parent.visits
        else:
            parent_visits = 1 # Should not happen for child node usually
            
        u_value = c_puct * np.sqrt(np.log(parent_visits) / self.visits)
        
        return q_value + u_value

    def get_path(self):
        """Return list of nodes from root to self."""
        node = self
        path = []
        while node:
            path.append(node)
            node = node.parent
        return list(reversed(path))

    def to_dict(self):
        return {
            "thought": self.thought,
            "question": self.question,
            "bloom_level": self.bloom_level,
            "visits": self.visits,
            "value": self.value
        }

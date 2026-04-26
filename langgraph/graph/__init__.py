START = "__start__"
END = "__end__"

class StateGraph:
    def __init__(self, state_schema):
        self.nodes = {}
        self.edges = {}
        
    def add_node(self, name, func):
        self.nodes[name] = func
        
    def add_edge(self, from_node, to_node):
        if from_node not in self.edges:
            self.edges[from_node] = []
        self.edges[from_node].append(to_node)
        
    def compile(self):
        class App:
            def __init__(self, nodes, edges):
                self.nodes = nodes
                self.edges = edges
                
            def invoke(self, state):
                current = START
                while True:
                    next_nodes = self.edges.get(current, [])
                    if not next_nodes:
                        break
                    current = next_nodes[0]
                    if current == END:
                        break
                    func = self.nodes.get(current)
                    if func:
                        res = func(state)
                        if res is not None:
                            state = res
                return state
                
        return App(self.nodes, self.edges)

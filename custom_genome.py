"""
Custom genome class that initializes with 3 hidden layers of 32 nodes each.
The structure is maintained during evolution by ensuring the hidden nodes exist.
"""
import neat
import random

class FixedLayerGenome(neat.DefaultGenome):
    """Genome with 3 hidden layers of 32 nodes each (96 total hidden nodes)."""
    
    def __init__(self, key):
        super().__init__(key)
        self.num_hidden_layers = 3
        self.nodes_per_layer = 32
        self.total_hidden_nodes = 96  # 3 * 32
    
    def configure_new(self, config):
        """Initialize a new genome with 3 layers of 32 nodes each."""
        # Call parent to set up basic structure
        super().configure_new(config)
        
        # Ensure we have exactly 96 hidden nodes
        num_inputs = config.num_inputs
        num_outputs = config.num_outputs
        
        # Create all 96 hidden nodes
        for i in range(self.total_hidden_nodes):
            node_id = num_inputs + i
            if node_id not in self.nodes:
                self.nodes[node_id] = self.create_node(config, node_id)
        
        # Initialize connections in a layered fashion
        # Input -> Layer 1 (first 32 nodes)
        # Layer 1 -> Layer 2 (next 32 nodes)
        # Layer 2 -> Layer 3 (last 32 nodes)
        # Layer 3 -> Output
        # Also allow input -> any layer and any layer -> output for flexibility
        
        layer1_start = num_inputs
        layer1_end = layer1_start + 32
        layer2_start = layer1_end
        layer2_end = layer2_start + 32
        layer3_start = layer2_end
        layer3_end = layer3_start + 32
        output_start = layer3_end
        
        # Create connections with some probability
        # Input to Layer 1
        for input_id in range(num_inputs):
            for layer1_id in range(layer1_start, layer1_end):
                if random.random() < 0.5:  # 50% connection probability
                    key = (input_id, layer1_id)
                    self.connections[key] = self.create_connection(config, input_id, layer1_id)
        
        # Layer 1 to Layer 2
        for layer1_id in range(layer1_start, layer1_end):
            for layer2_id in range(layer2_start, layer2_end):
                if random.random() < 0.5:
                    key = (layer1_id, layer2_id)
                    self.connections[key] = self.create_connection(config, layer1_id, layer2_id)
        
        # Layer 2 to Layer 3
        for layer2_id in range(layer2_start, layer2_end):
            for layer3_id in range(layer3_start, layer3_end):
                if random.random() < 0.5:
                    key = (layer2_id, layer3_id)
                    self.connections[key] = self.create_connection(config, layer2_id, layer3_id)
        
        # Layer 3 to Output
        for layer3_id in range(layer3_start, layer3_end):
            for output_id in range(output_start, output_start + num_outputs):
                if random.random() < 0.5:
                    key = (layer3_id, output_id)
                    self.connections[key] = self.create_connection(config, layer3_id, output_id)
        
        # Also allow some direct connections for flexibility
        # Input to Layer 2 and Layer 3 (less common)
        for input_id in range(num_inputs):
            for layer_id in range(layer2_start, layer3_end):
                if random.random() < 0.1:  # 10% probability
                    key = (input_id, layer_id)
                    self.connections[key] = self.create_connection(config, input_id, layer_id)
    
    def configure_crossover(self, genome1, genome2, config):
        """Crossover while maintaining the 96 hidden nodes."""
        super().configure_crossover(genome1, genome2, config)
        self._ensure_hidden_nodes(config)
    
    def mutate(self, config):
        """Mutate while ensuring hidden nodes exist."""
        super().mutate(config)
        self._ensure_hidden_nodes(config)
    
    def _ensure_hidden_nodes(self, config):
        """Ensure all 96 hidden nodes exist, and allow limited growth (max 10 additional nodes)."""
        num_inputs = config.num_inputs
        num_outputs = config.num_outputs
        max_additional_nodes = 10
        max_total_hidden = self.total_hidden_nodes + max_additional_nodes
        
        # Ensure all 96 base hidden nodes exist
        for i in range(self.total_hidden_nodes):
            node_id = num_inputs + i
            if node_id not in self.nodes:
                self.nodes[node_id] = self.create_node(config, node_id)
        
        # Count additional nodes beyond the base 96
        output_start = num_inputs + self.total_hidden_nodes
        additional_nodes = []
        for node_id in list(self.nodes.keys()):
            if node_id >= output_start and node_id < num_inputs + num_outputs:
                # This is an output node, keep it
                continue
            elif node_id >= output_start and node_id < num_inputs + num_outputs + max_additional_nodes:
                # This is an additional hidden node (within limit)
                additional_nodes.append(node_id)
        
        # Remove nodes beyond the limit
        nodes_to_remove = []
        max_allowed_node = num_inputs + self.total_hidden_nodes + max_additional_nodes
        for node_id in list(self.nodes.keys()):
            if node_id >= num_inputs and node_id < num_inputs + num_outputs:
                # Output node, keep it
                continue
            elif node_id >= max_allowed_node:
                # Beyond limit, remove it
                nodes_to_remove.append(node_id)
        
        for node_id in nodes_to_remove:
            del self.nodes[node_id]
            # Remove connections to/from this node
            conns_to_remove = []
            for conn_key in list(self.connections.keys()):
                in_node, out_node = conn_key
                if in_node == node_id or out_node == node_id:
                    conns_to_remove.append(conn_key)
            for conn_key in conns_to_remove:
                del self.connections[conn_key]
    
    def create_node(self, config, node_id):
        """Create a new node with default configuration."""
        # Create node using parent class method - config is already the genome config
        node = config.node_gene_type(node_id)
        node.init_attributes(config)
        return node
    
    def create_connection(self, config, input_id, output_id):
        """Create a new connection with default configuration."""
        # Create connection using parent class method - config is already the genome config
        conn = config.connection_gene_type((input_id, output_id))
        conn.init_attributes(config)
        return conn


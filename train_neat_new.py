"""
Updated NEAT training with candidate-based placement system.
"""
import neat
import numpy as np
import pickle
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Box import Box
from cases import make_case, clone_boxes
from packing.state import PackingState
from packing.candidates import CandidateGenerator
from packing.features import FeatureExtractor
from packing.policy import Policy
from packing_env import eval_drop

# Container dimensions
ENVELOPE_X = 2.0
ENVELOPE_Y = 2.0
ENVELOPE_Z = 2.0
MAX_VOL = ENVELOPE_X * ENVELOPE_Y * ENVELOPE_Z

# System configuration
HEIGHTMAP_RESOLUTION = 24
VOXEL_ENABLED = True
VOXEL_RESOLUTION = (24, 24, 12)
MAX_CANDIDATES = 200
POLICY_MODE = "A"  # "A" or "B" 
EMBEDDING_SIZE = 16

# Training cases
CASES = [
    # Primary training cases with 50 boxes
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=1),
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=2),
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=3),
    
    # Varied box counts for robustness
    make_case(30, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=10),
    make_case(40, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=11),
    make_case(60, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=12),
]

def pack_with_new_system(net, boxes, envelope_x, envelope_y, envelope_z):
    """Pack boxes using new candidate-based system."""
    # Initialize components
    state = PackingState(envelope_x, envelope_y, envelope_z, HEIGHTMAP_RESOLUTION, 
                        VOXEL_ENABLED, VOXEL_RESOLUTION)
    candidate_generator = CandidateGenerator(MAX_CANDIDATES)
    feature_extractor = FeatureExtractor(HEIGHTMAP_RESOLUTION, VOXEL_ENABLED, VOXEL_RESOLUTION)
    policy = Policy(POLICY_MODE, EMBEDDING_SIZE)
    
    placed = []
    packed_vol = 0.0
    fails = 0
    
    # Process boxes sequentially
    for i, current_box in enumerate(boxes):
        remaining_boxes = boxes[i+1:]
        
        # Generate candidates for current box
        candidates = candidate_generator.generate_candidates(current_box, state)
        
        if not candidates:
            fails += 1
            continue
        
        # Extract features
        global_features = feature_extractor.extract_global_features(state, remaining_boxes)
        candidate_features = feature_extractor.extract_candidate_features(
            candidates, current_box, state)
        
        # Combine global and candidate features for network input
        # For NEAT compatibility, we'll use global features as network input
        # and handle candidate selection through policy
        network_output = net.activate(global_features)
        
        # Select candidate using policy
        selected_candidate, retries = policy.select_candidate(
            network_output, candidates, candidate_features,
            eval_drop, current_box, state)
        
        if selected_candidate is None:
            fails += 1
            continue
        
        # Create box with selected placement
        placed_box = Box(selected_candidate.x, selected_candidate.y, selected_candidate.z,
                        selected_candidate.w, selected_candidate.d, selected_candidate.h,
                        current_box.ID)
        
        # Add to state and tracking
        state.add_box(placed_box)
        placed.append(placed_box)
        packed_vol += placed_box.get_volume()
    
    return packed_vol, fails, placed

def eval_genomes(genomes, config):
    """Evaluate NEAT genomes using new packing system."""
    for _, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        
        fitness = 0.0
        for case in CASES:
            boxes = clone_boxes(case)
            
            try:
                packed_vol, fails, placed = pack_with_new_system(
                    net, boxes, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z)
                
                util = packed_vol / MAX_VOL
                success_rate = len(placed) / len(boxes)
                
                # Enhanced fitness function with candidate-based bonuses
                util_reward = 2000.0 * (util ** 2.5)
                success_reward = 1000.0 * (success_rate ** 2.0)
                efficiency_bonus = 500.0 * util * success_rate
                
                # Support quality bonus (enhanced)
                support_bonus = 0.0
                if placed:
                    total_support = 0.0
                    for box in placed:
                        cand = eval_drop(box, box.x, box.y, 
                                       [b for b in placed if b != box],
                                       ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z)
                        if cand is not None:
                            _, support_pct, _ = cand
                            total_support += support_pct
                            support_bonus += 50.0 * support_pct
                    
                    if len(placed) > 0:
                        avg_support = total_support / len(placed)
                        support_bonus += 200.0 * (avg_support ** 1.5)
                
                # Compactness bonus
                if placed:
                    avg_height = sum(b.get_max_height() for b in placed) / len(placed)
                    height_efficiency = (ENVELOPE_Z - avg_height) / ENVELOPE_Z
                    compactness_bonus = 300.0 * height_efficiency * util
                else:
                    compactness_bonus = 0.0
                
                # Penalties
                failure_penalty = 10.0 * fails + 200.0 * (1.0 - success_rate) ** 2
                
                # Threshold bonuses
                threshold_bonus = 0.0
                if util > 0.3:
                    threshold_bonus += 400.0 * (util - 0.3)
                if util > 0.5:
                    threshold_bonus += 800.0 * (util - 0.5)
                if util > 0.7:
                    threshold_bonus += 1500.0 * (util - 0.7)
                
                if success_rate > 0.7:
                    threshold_bonus += 500.0 * (success_rate - 0.7)
                if success_rate > 0.9:
                    threshold_bonus += 1000.0 * (success_rate - 0.9)
                
                case_fitness = (util_reward + success_reward + efficiency_bonus +
                              support_bonus + compactness_bonus + threshold_bonus -
                              failure_penalty)
                fitness += case_fitness
                
            except Exception as e:
                print(f"Error in genome evaluation: {e}")
                fitness += -1000.0  # Heavy penalty for errors
        
        genome.fitness = fitness / len(CASES)

def create_config():
    """Create NEAT configuration for new system."""
    # Initialize feature extractor to get dimensions
    feature_extractor = FeatureExtractor(HEIGHTMAP_RESOLUTION, VOXEL_ENABLED, VOXEL_RESOLUTION)
    policy = Policy(POLICY_MODE, EMBEDDING_SIZE)
    
    global_dim, candidate_dim = feature_extractor.get_feature_dimensions()
    required_outputs = policy.get_required_outputs()
    
    print(f"Network configuration:")
    print(f"  Input size: {global_dim}")
    print(f"  Output size: {required_outputs}")
    print(f"  Policy mode: {POLICY_MODE}")
    
    # Update config file for new dimensions
    config_content = f"""[NEAT]
fitness_criterion     = max
fitness_threshold     = 1000000000.0
pop_size              = 200
reset_on_extinction   = False
no_fitness_termination = False

[DefaultGenome]
activation_default      = tanh
activation_mutate_rate  = 0.1
activation_options      = sigmoid tanh relu

aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum

bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_init_type          = gaussian
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1

compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5

conn_add_prob           = 0.3
conn_delete_prob        = 0.2

enabled_default         = True
enabled_mutate_rate     = 0.01
enabled_rate_to_true_add  = 0.0
enabled_rate_to_false_add = 0.0

feed_forward            = True
initial_connection      = full_direct

node_add_prob           = 0.4
node_delete_prob        = 0.1

num_hidden              = 8
num_inputs              = {global_dim}
num_outputs             = {required_outputs}

response_init_mean      = 1.0
response_init_stdev     = 0.0
response_init_type      = gaussian
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0

weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_init_type        = gaussian
weight_max_value        = 30
weight_min_value        = -30
weight_mutate_power     = 0.5
weight_mutate_rate      = 0.8
weight_replace_rate     = 0.1

single_structural_mutation = false
structural_mutation_surer  = default

[DefaultSpeciesSet]
compatibility_threshold = 4.0

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 30
species_elitism      = 3

[DefaultReproduction]
elitism            = 3
survival_threshold = 0.2
min_species_size   = 1
"""
    
    with open("config-pack-new.cfg", "w") as f:
        f.write(config_content)
    
    return global_dim, required_outputs

def main():
    """Main training function."""
    print("=== Enhanced NEAT Packing System ===")
    
    # Print startup configuration
    print(f"Container: {ENVELOPE_X} x {ENVELOPE_Y} x {ENVELOPE_Z}")
    print(f"Heightmap resolution (N): {HEIGHTMAP_RESOLUTION}")
    print(f"Max candidates (C): {MAX_CANDIDATES}")
    print(f"Voxel enabled: {VOXEL_ENABLED}")
    if VOXEL_ENABLED:
        print(f"Voxel resolution: {VOXEL_RESOLUTION}")
    print(f"Policy mode: {POLICY_MODE}")
    if POLICY_MODE == "B":
        print(f"Embedding size: {EMBEDDING_SIZE}")
    
    # Create configuration
    global_dim, required_outputs = create_config()
    
    # Load NEAT config
    config = neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation,
        "config-pack-new.cfg"
    )
    
    # Initialize population
    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    
    # Add checkpointing
    checkpoint_reporter = neat.Checkpointer(50)
    p.add_reporter(checkpoint_reporter)
    
    print(f"Starting training with {config.pop_size} individuals for 1000 generations...")
    
    # Run evolution
    winner = p.run(eval_genomes, 1000)
    
    print("Training completed!")
    print(f"Best fitness: {winner.fitness}")
    
    # Save winner
    with open("winner_new.pkl", "wb") as f:
        pickle.dump(winner, f)
    print("Winner saved to winner_new.pkl")

if __name__ == "__main__":
    main()






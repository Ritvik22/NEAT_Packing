"""
Demo episode: Test harness for the enhanced packing system.
"""
import numpy as np
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Box import Box
from cases import make_case
from packing.state import PackingState
from packing.candidates import CandidateGenerator
from packing.features import FeatureExtractor
from packing.policy import Policy
from packing_env import eval_drop

# System configuration
ENVELOPE_X = 2.0
ENVELOPE_Y = 2.0
ENVELOPE_Z = 2.0
MAX_VOL = ENVELOPE_X * ENVELOPE_Y * ENVELOPE_Z

HEIGHTMAP_RESOLUTION = 24
VOXEL_ENABLED = True
VOXEL_RESOLUTION = (24, 24, 12)
MAX_CANDIDATES = 200
POLICY_MODE = "A"
EMBEDDING_SIZE = 16

class RandomPolicy:
    """Simple random policy for testing."""
    def __init__(self, mode="A", embedding_size=16):
        self.mode = mode
        self.embedding_size = embedding_size
        np.random.seed(42)  # Deterministic
    
    def activate(self, inputs):
        if self.mode == "A":
            return np.random.rand(3)
        else:
            return np.random.rand(self.embedding_size)

class HeuristicPolicy:
    """Simple heuristic policy: prefer lower positions, better support."""
    def __init__(self, mode="A", embedding_size=16):
        self.mode = mode
        self.embedding_size = embedding_size
    
    def activate(self, inputs):
        # Simple heuristic based on global features
        if len(inputs) > 10:
            # Use heightmap info to prefer lower, more supported positions
            heightmap_mean = inputs[HEIGHTMAP_RESOLUTION * HEIGHTMAP_RESOLUTION + 0] if len(inputs) > HEIGHTMAP_RESOLUTION * HEIGHTMAP_RESOLUTION else 0.5
            utilization = inputs[-6] if len(inputs) > 6 else 0.0
            
            if self.mode == "A":
                # Prefer earlier candidates (lower indices), with some randomness
                return [
                    0.2 + 0.3 * heightmap_mean,  # Prefer early candidates
                    0.5,  # Neutral tie-breaker
                    0.3 if utilization < 0.5 else 0.7  # Rotation preference based on utilization
                ]
            else:
                # Generate embedding that favors certain features
                embedding = np.ones(self.embedding_size) * 0.5
                embedding[0] = 0.8  # Strong preference for first feature
                embedding[1] = heightmap_mean
                embedding[2] = 1.0 - utilization
                return embedding
        
        # Fallback
        if self.mode == "A":
            return [0.3, 0.5, 0.4]
        else:
            return np.ones(self.embedding_size) * 0.5

def run_episode(policy, boxes, description=""):
    """Run a single packing episode."""
    print(f"\n=== {description} ===")
    start_time = time.time()
    
    # Initialize system components
    state = PackingState(ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, HEIGHTMAP_RESOLUTION, 
                        VOXEL_ENABLED, VOXEL_RESOLUTION)
    candidate_generator = CandidateGenerator(MAX_CANDIDATES)
    feature_extractor = FeatureExtractor(HEIGHTMAP_RESOLUTION, VOXEL_ENABLED, VOXEL_RESOLUTION)
    policy_selector = Policy(POLICY_MODE, EMBEDDING_SIZE)
    
    placed = []
    packed_vol = 0.0
    fails = 0
    total_candidates = 0
    total_retries = 0
    
    step_times = []
    
    # Process boxes sequentially
    for i, current_box in enumerate(boxes):
        step_start = time.time()
        remaining_boxes = boxes[i+1:]
        
        print(f"  Step {i+1}/{len(boxes)}: Box {current_box.ID} ({current_box.w:.2f}x{current_box.d:.2f}x{current_box.h:.2f})")
        
        # Generate candidates
        candidates = candidate_generator.generate_candidates(current_box, state)
        total_candidates += len(candidates)
        
        if not candidates:
            print(f"    No candidates generated")
            fails += 1
            continue
        
        print(f"    Generated {len(candidates)} candidates")
        
        # Extract features
        global_features = feature_extractor.extract_global_features(state, remaining_boxes)
        candidate_features = feature_extractor.extract_candidate_features(
            candidates, current_box, state)
        
        print(f"    Global features: {len(global_features)}")
        print(f"    Candidate features: {candidate_features.shape}")
        
        # Get policy decision
        network_output = policy.activate(global_features)
        
        # Select candidate
        selected_candidate, retries = policy_selector.select_candidate(
            network_output, candidates, candidate_features,
            eval_drop, current_box, state)
        
        total_retries += retries
        
        if selected_candidate is None:
            print(f"    Failed to place (tried {retries} candidates)")
            fails += 1
            continue
        
        # Create and place box
        placed_box = Box(selected_candidate.x, selected_candidate.y, selected_candidate.z,
                        selected_candidate.w, selected_candidate.d, selected_candidate.h,
                        current_box.ID)
        
        state.add_box(placed_box)
        placed.append(placed_box)
        packed_vol += placed_box.get_volume()
        
        print(f"    Placed at ({selected_candidate.x:.2f}, {selected_candidate.y:.2f}, {selected_candidate.z:.2f}) "
              f"with {retries} retries, orientation: {candidate_generator.get_orientation_name(selected_candidate.orientation)}")
        
        step_time = time.time() - step_start
        step_times.append(step_time)
    
    total_time = time.time() - start_time
    
    # Calculate results
    utilization = packed_vol / MAX_VOL
    success_rate = len(placed) / len(boxes)
    avg_step_time = np.mean(step_times) if step_times else 0.0
    
    print(f"\n  Results:")
    print(f"    Volume utilization: {utilization:.1%}")
    print(f"    Success rate: {success_rate:.1%} ({len(placed)}/{len(boxes)})")
    print(f"    Failed placements: {fails}")
    print(f"    Total candidates generated: {total_candidates}")
    print(f"    Average candidates per step: {total_candidates/len(boxes):.1f}")
    print(f"    Total retries: {total_retries}")
    print(f"    Average retries per placement: {total_retries/max(len(placed), 1):.1f}")
    print(f"    Trapped void ratio: {state.trapped_void_ratio:.3f}")
    print(f"    Accessible void ratio: {state.accessible_void_ratio:.3f}")
    print(f"    Total time: {total_time:.2f}s")
    print(f"    Average time per step: {avg_step_time:.3f}s")
    
    return {
        'utilization': utilization,
        'success_rate': success_rate,
        'fails': fails,
        'total_candidates': total_candidates,
        'total_retries': total_retries,
        'trapped_void_ratio': state.trapped_void_ratio,
        'total_time': total_time,
        'avg_step_time': avg_step_time
    }

def main():
    """Run demo episodes with different policies."""
    print("=== Enhanced NEAT Packing Demo ===")
    
    # Print system configuration
    print(f"\nSystem Configuration:")
    print(f"  Container: {ENVELOPE_X} x {ENVELOPE_Y} x {ENVELOPE_Z}")
    print(f"  Heightmap resolution (N): {HEIGHTMAP_RESOLUTION}")
    print(f"  Max candidates (C): {MAX_CANDIDATES}")
    print(f"  Voxel enabled: {VOXEL_ENABLED}")
    if VOXEL_ENABLED:
        print(f"  Voxel resolution: {VOXEL_RESOLUTION}")
    print(f"  Policy mode: {POLICY_MODE}")
    if POLICY_MODE == "B":
        print(f"  Embedding size: {EMBEDDING_SIZE}")
    
    # Print feature dimensions
    feature_extractor = FeatureExtractor(HEIGHTMAP_RESOLUTION, VOXEL_ENABLED, VOXEL_RESOLUTION)
    global_dim, candidate_dim = feature_extractor.get_feature_dimensions()
    policy_selector = Policy(POLICY_MODE, EMBEDDING_SIZE)
    
    print(f"  Global feature dim: {global_dim}")
    print(f"  Candidate feature dim: {candidate_dim}")
    print(f"  Required network outputs: {policy_selector.get_required_outputs()}")
    
    # Create test case
    print(f"\nGenerating test case with 20 boxes...")
    boxes = make_case(20, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=42)
    print(f"  Box volumes: {[f'{box.get_volume():.3f}' for box in boxes[:5]]}..." if len(boxes) > 5 else f"  Box volumes: {[f'{box.get_volume():.3f}' for box in boxes]}")
    
    # Test with random policy
    random_policy = RandomPolicy(POLICY_MODE, EMBEDDING_SIZE)
    random_results = run_episode(random_policy, boxes, "Random Policy Test")
    
    # Test with heuristic policy
    heuristic_policy = HeuristicPolicy(POLICY_MODE, EMBEDDING_SIZE)
    heuristic_results = run_episode(heuristic_policy, boxes, "Heuristic Policy Test")
    
    # Summary comparison
    print(f"\n=== Summary Comparison ===")
    print(f"                     Random    Heuristic")
    print(f"Utilization:        {random_results['utilization']:6.1%}      {heuristic_results['utilization']:6.1%}")
    print(f"Success Rate:       {random_results['success_rate']:6.1%}      {heuristic_results['success_rate']:6.1%}")
    print(f"Avg Step Time:      {random_results['avg_step_time']:6.3f}s     {heuristic_results['avg_step_time']:6.3f}s")
    print(f"Trapped Void:       {random_results['trapped_void_ratio']:6.3f}      {heuristic_results['trapped_void_ratio']:6.3f}")
    
    improvement = heuristic_results['utilization'] / max(random_results['utilization'], 0.001)
    print(f"Heuristic improvement: {improvement:.2f}x better utilization")
    
    print(f"\n✅ Demo completed successfully!")

if __name__ == "__main__":
    main()






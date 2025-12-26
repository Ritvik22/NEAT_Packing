import neat
from packing_env import pack_with_candidates, eval_drop
from cases import make_case, clone_boxes
from custom_genome import FixedLayerGenome
import pickle
import numpy as np
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import List, Tuple, Optional

ENVELOPE_X = 2.0
ENVELOPE_Y = 2.0
ENVELOPE_Z = 2.0

MAX_VOL = ENVELOPE_X * ENVELOPE_Y * ENVELOPE_Z

# Create diverse training cases with different box counts and characteristics for robust learning
CASES = [
    # Primary training cases with 50 boxes - different random seeds
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=1),
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=2),
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=3),
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=4),
    make_case(50, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=5),
    
    # Smaller cases for learning basic packing strategies
    make_case(20, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=10),
    make_case(25, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=11),
    make_case(30, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=12),
    make_case(35, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=13),
    make_case(40, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=14),
    
    # Larger challenging cases
    make_case(60, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=20),
    make_case(70, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=21),
    make_case(80, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=22),
    
    # Additional variety for robust learning
    make_case(45, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=30),
    make_case(55, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, seed=31),
]

# Curriculum difficulty levels
CURRICULUM_LEVELS = {
    1: {'min_boxes': 10, 'max_boxes': 30, 'support_tolerance': 0.5},
    2: {'min_boxes': 20, 'max_boxes': 50, 'support_tolerance': 0.3},
    3: {'min_boxes': 0, 'max_boxes': 1000, 'support_tolerance': 0.01},  # All cases
}

class StagnationTracker:
    """Track global stagnation and trigger hyper-mutation."""
    
    def __init__(self, threshold_generations=100):
        self.threshold_generations = threshold_generations
        self.best_fitness_history = []
        self.is_stagnant = False
        self.stagnant_since = None
    
    def update(self, best_fitness: float, generation: int):
        """Update tracking with new best fitness."""
        self.best_fitness_history.append((generation, best_fitness))
        
        # Keep only last N generations
        if len(self.best_fitness_history) > self.threshold_generations:
            self.best_fitness_history.pop(0)
        
        # Check for stagnation
        if len(self.best_fitness_history) >= self.threshold_generations:
            recent_best = max(fit for _, fit in self.best_fitness_history[-self.threshold_generations:])
            oldest_best = self.best_fitness_history[0][1]
            
            if recent_best <= oldest_best:
                if not self.is_stagnant:
                    self.is_stagnant = True
                    self.stagnant_since = generation
            else:
                # Improvement detected
                self.is_stagnant = False
                self.stagnant_since = None
    
    def should_hyper_mutate(self) -> bool:
        """Check if hyper-mutation should be triggered."""
        return self.is_stagnant

class CurriculumManager:
    """Manage adaptive curriculum learning."""
    
    def __init__(self):
        self.current_level = 1
        self.level_fitness_history = []
        self.last_level_change = 0
    
    def get_cases_for_level(self, level: int) -> List:
        """Get training cases appropriate for curriculum level."""
        level_config = CURRICULUM_LEVELS[level]
        min_boxes = level_config['min_boxes']
        max_boxes = level_config['max_boxes']
        
        if level == 3:
            return CASES  # All cases
        
        # Filter cases by box count
        filtered = []
        for case in CASES:
            if min_boxes <= len(case) <= max_boxes:
                filtered.append(case)
        
        return filtered if filtered else CASES[:5]  # Fallback to first 5 if none match
    
    def get_support_tolerance(self, level: int) -> float:
        """Get support tolerance for current level."""
        return CURRICULUM_LEVELS[level]['support_tolerance']
    
    def update(self, best_fitness: float, generation: int):
        """Update curriculum based on fitness progress."""
        self.level_fitness_history.append((generation, best_fitness))
        
        # Keep last 50 generations of history
        if len(self.level_fitness_history) > 50:
            self.level_fitness_history.pop(0)
        
        # Adaptive progression: increase difficulty if fitness plateaus
        if generation - self.last_level_change >= 50 and self.current_level < 3:
            if len(self.level_fitness_history) >= 50:
                recent_best = max(fit for _, fit in self.level_fitness_history[-50:])
                older_best = self.level_fitness_history[0][1] if len(self.level_fitness_history) >= 50 else recent_best
                
                # If no improvement for 50 generations, increase difficulty
                if recent_best <= older_best:
                    self.current_level = min(3, self.current_level + 1)
                    self.last_level_change = generation
                    print(f"Curriculum: Advancing to level {self.current_level} at generation {generation}")

def sigmoid_ramp(value: float, threshold: float, scale: float = 0.1) -> float:
    """Smooth sigmoid ramp function for threshold bonuses."""
    return 1.0 / (1.0 + np.exp(-(value - threshold) / scale))

def calculate_smooth_fitness(packed_vol, fails, placed, boxes, envelope_x, envelope_y, envelope_z, max_vol):
    """Calculate smoothed fitness function without hard thresholds."""
    util = packed_vol / max_vol
    success_rate = len(placed) / len(boxes) if len(boxes) > 0 else 0.0
    
    # Smoothed rewards with reduced exponents
    util_reward = 2000.0 * (util ** 1.8)  # Reduced from 2.5
    success_reward = 1000.0 * (success_rate ** 1.5)  # Reduced from 2.0
    efficiency_bonus = 500.0 * util * success_rate
    
    # Compactness bonus
    if placed:
        avg_height = sum(b.get_max_height() for b in placed) / len(placed)
        height_efficiency = (envelope_z - avg_height) / envelope_z
        compactness_bonus = 300.0 * height_efficiency * util
    else:
        compactness_bonus = 0.0
    
    # Support quality bonus (reduced exponent)
    support_bonus = 0.0
    if placed:
        total_support = 0.0
        for box in placed:
            cand = eval_drop(box, box.x, box.y, [b for b in placed if b != box],
                           envelope_x, envelope_y, envelope_z)
            if cand is not None:
                _, support_pct, _ = cand
                total_support += support_pct
                support_bonus += 50.0 * support_pct
        
        if len(placed) > 0:
            avg_support = total_support / len(placed)
            support_bonus += 200.0 * (avg_support ** 1.2)  # Reduced from 1.5
    
    # Smooth threshold bonuses using sigmoid ramps
    threshold_bonus = 0.0
    threshold_bonus += 400.0 * sigmoid_ramp(util, 0.3, 0.1) * max(0, util - 0.3)
    threshold_bonus += 800.0 * sigmoid_ramp(util, 0.5, 0.1) * max(0, util - 0.5)
    threshold_bonus += 1500.0 * sigmoid_ramp(util, 0.7, 0.1) * max(0, util - 0.7)
    threshold_bonus += 500.0 * sigmoid_ramp(success_rate, 0.7, 0.1) * max(0, success_rate - 0.7)
    threshold_bonus += 1000.0 * sigmoid_ramp(success_rate, 0.9, 0.1) * max(0, success_rate - 0.9)
    
    # Capped penalties
    failure_penalty_raw = 10.0 * fails + 200.0 * ((1.0 - success_rate) ** 2)
    failure_penalty = min(failure_penalty_raw, 500.0)  # Cap at 500.0
    
    fitness = (util_reward + success_reward + efficiency_bonus + 
              compactness_bonus + support_bonus + threshold_bonus - failure_penalty)
    
    return fitness

def eval_single_genome(args):
    """Evaluate a single genome on a single case - for parallel processing."""
    genome_id, genome_dict, config_dict, case, env_params, support_tolerance = args
    ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, MAX_VOL = env_params
    
    # Reconstruct genome and config (simplified - just evaluate the case)
    # For now, use sequential evaluation to avoid pickling issues
    # This will be called per case, so we aggregate in the main function
    return genome_id, case, None  # Return placeholder - we'll handle this differently

def eval_genomes(genomes, config, generation=0, curriculum_manager=None, 
                use_parallel=True, num_workers=None):
    """Evaluate genomes with optional parallelization and curriculum learning."""
    if curriculum_manager is None:
        curriculum_manager = CurriculumManager()
        curriculum_manager.current_level = 1
    
    # Get current curriculum settings
    curriculum_level = curriculum_manager.current_level
    support_tolerance = curriculum_manager.get_support_tolerance(curriculum_level)
    active_cases = curriculum_manager.get_cases_for_level(curriculum_level)
    
    # Selective evaluation: early generations use fewer cases
    if generation < 500:
        # Early: evaluate on subset of cases (reduced for speed)
        import random
        num_cases = 3 if generation < 200 else 5  # Even fewer cases early on
        cases_to_use = random.sample(active_cases, min(num_cases, len(active_cases))) if len(active_cases) > num_cases else active_cases
    else:
        # Later: evaluate on all cases
        cases_to_use = active_cases
    
    # Elites always get full evaluation
    # genomes is a list of (genome_id, genome) tuples, so extract genomes first
    genome_list = [g for _, g in genomes]
    elites = sorted(genome_list, key=lambda g: getattr(g, 'fitness', float('-inf')), reverse=True)[:max(1, len(genome_list) // 10)]
    elite_ids = {id(g) for g in elites}
    
    env_params = (ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, MAX_VOL)
    
    if use_parallel and num_workers is None:
        num_workers = multiprocessing.cpu_count()
    
    # Sequential evaluation
    for genome_id, genome in genomes:
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            
            # Use full cases for elites
            cases_for_genome = cases_to_use if id(genome) not in elite_ids else active_cases
            
            fitness = 0.0
            for case in cases_for_genome:
                boxes = clone_boxes(case)
                packed_vol, fails, placed = pack_with_candidates(
                    net, boxes, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z,
                    max_candidates=25, embedding_size=8, support_tolerance=support_tolerance)
                
                case_fitness = calculate_smooth_fitness(
                    packed_vol, fails, placed, boxes, ENVELOPE_X, ENVELOPE_Y, ENVELOPE_Z, MAX_VOL)
            fitness += case_fitness

            genome.fitness = fitness / len(cases_for_genome) if cases_for_genome else 0.0

def inject_random_immigrants(population, config, fraction=0.075):
    """Inject random immigrants to increase diversity."""
    genomes = list(population.population.values())
    genomes.sort(key=lambda g: getattr(g, 'fitness', float('-inf')))
    
    # Replace worst fraction of population
    num_to_replace = max(1, int(len(genomes) * fraction))
    
    for i in range(num_to_replace):
        # Get worst genome
        old_genome = genomes[i]
        old_key = old_genome.key
        
        # Create fresh genome with same key
        new_genome = config.genome_type(old_key)
        new_genome.configure_new(config.genome_config)
        
        # Replace in population
        population.population[old_key] = new_genome
    
    print(f"Injected {num_to_replace} random immigrants")

def apply_hyper_mutation(config, active=True):
    """Apply hyper-mutation by temporarily increasing mutation rates."""
    if active:
        config.genome_config.weight_mutate_rate = 1.0  # Increased from 0.8
        config.genome_config.weight_mutate_power = 1.0  # Increased from 0.5
    else:
        config.genome_config.weight_mutate_rate = 0.8
        config.genome_config.weight_mutate_power = 0.5

class CustomReporter(neat.reporting.BaseReporter):
    """Custom reporter that integrates with stagnation and curriculum tracking."""
    
    def __init__(self, stagnation_tracker, curriculum_manager):
        super().__init__()
        self.stagnation_tracker = stagnation_tracker
        self.curriculum_manager = curriculum_manager
        self.current_generation = 0
    
    def start_generation(self, generation):
        """Called at the start of each generation."""
        self.current_generation = generation
    
    def post_evaluate(self, config, population, species, best_genome):
        """Called after evaluation."""
        best_fitness = best_genome.fitness if best_genome else 0.0
        generation = self.current_generation
        
        # Update stagnation tracker
        self.stagnation_tracker.update(best_fitness, generation)
        
        # Update curriculum manager
        self.curriculum_manager.update(best_fitness, generation)
        
        # Print diversity metrics
        num_species = len(species)
        total_genomes = len(population.population)
        avg_species_size = total_genomes / num_species if num_species > 0 else 0
        print(f"Generation {generation}: {num_species} species, avg size: {avg_species_size:.1f}, best fitness: {best_fitness:.2f}")
        
        # Apply hyper-mutation if stagnant
        if self.stagnation_tracker.should_hyper_mutate():
            apply_hyper_mutation(config, active=True)
            # Inject random immigrants
            inject_random_immigrants(population, config, fraction=0.075)
            print(f"Generation {generation}: Hyper-mutation active, random immigrants injected")
        else:
            apply_hyper_mutation(config, active=False)

def main():
    config = neat.Config(
        FixedLayerGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation,
        "config-pack.cfg"
    )

    # Initialize tracking components
    stagnation_tracker = StagnationTracker(threshold_generations=100)
    curriculum_manager = CurriculumManager()
    
    # Create custom reporter for stagnation and curriculum
    custom_reporter = CustomReporter(stagnation_tracker, curriculum_manager)
    
    # Create custom evaluation function wrapper
    def eval_genomes_wrapper(genomes, config):
        # Get generation from custom reporter
        generation = custom_reporter.current_generation
        eval_genomes(genomes, config, generation=generation, 
                    curriculum_manager=curriculum_manager, use_parallel=True)

    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    
    # Add custom reporter for stagnation and curriculum
    p.add_reporter(custom_reporter)
    
    # Add checkpoint functionality for long training
    checkpoint_reporter = neat.Checkpointer(50)  # Save every 50 generations
    p.add_reporter(checkpoint_reporter)

    print("=== Enhanced NEAT Training with Diversity & Anti-Stagnation ===")
    print(f"Compatibility threshold: {config.species_set_config.compatibility_threshold}")
    print(f"Elitism: {config.reproduction_config.elitism}")
    print(f"Survival threshold: {config.reproduction_config.survival_threshold}")
    print(f"Starting curriculum level: {curriculum_manager.current_level}")

    winner = p.run(eval_genomes_wrapper, 2000)

    print(winner)
    
    # Save the winner
    with open("winner.pkl", "wb") as f:
        pickle.dump(winner, f)
    print("Winner saved to winner.pkl")

if __name__ == "__main__":
    main()

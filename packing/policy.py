"""
Policy: Implements Mode A (direct index) and Mode B (embedding dot product) for candidate selection.
"""
import numpy as np
from typing import List, Tuple, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Box import Box
from packing.candidates import Candidate

class Policy:
    def __init__(self, mode: str = "A", embedding_size: int = 16, max_retries: int = 10):
        """
        Args:
            mode: "A" for direct index selection, "B" for embedding dot product
            embedding_size: Size of embedding vector for mode B
            max_retries: Maximum fallback retries for invalid placements
        """
        self.mode = mode.upper()
        self.embedding_size = embedding_size
        self.max_retries = max_retries
        
        if self.mode not in ["A", "B"]:
            raise ValueError(f"Unknown policy mode: {mode}")
        
        # Initialize projection matrix for Mode B (deterministic random matrix)
        if self.mode == "B":
            np.random.seed(42)  # Deterministic seed
            self.projection_matrix = np.random.normal(0, 1, (self.embedding_size, self.embedding_size))
            # Normalize rows
            norms = np.linalg.norm(self.projection_matrix, axis=1, keepdims=True)
            self.projection_matrix = self.projection_matrix / np.maximum(norms, 1e-12)
        
        print(f"Policy mode: {self.mode}")
        if self.mode == "B":
            print(f"Embedding size: {self.embedding_size}")
    
    def select_candidate(self, network_output: np.ndarray, candidates: List[Candidate],
                        candidate_features: np.ndarray, validation_func,
                        current_box: Box, state) -> Tuple[Optional[Candidate], int]:
        """
        Select best candidate using chosen policy mode.
        
        Args:
            network_output: Output from NEAT network
            candidates: List of candidate placements
            candidate_features: Feature matrix for candidates
            validation_func: Function to validate placement (e.g., eval_drop)
            current_box: Box being placed
            state: Current packing state
        
        Returns:
            (selected_candidate, retries_used) or (None, max_retries) if all fail
        """
        if not candidates:
            return None, 0
        
        if self.mode == "A":
            return self._select_mode_a(network_output, candidates, candidate_features, 
                                     validation_func, current_box, state)
        else:
            return self._select_mode_b(network_output, candidates, candidate_features,
                                     validation_func, current_box, state)
    
    def _select_mode_a(self, network_output: np.ndarray, candidates: List[Candidate],
                      candidate_features: np.ndarray, validation_func, current_box: Box, state) -> Tuple[Optional[Candidate], int]:
        """Mode A: Direct index selection using 3 network outputs."""
        if len(network_output) < 3:
            raise ValueError(f"Mode A requires 3 network outputs, got {len(network_output)}")
        
        output0, output1, output2 = network_output[0], network_output[1], network_output[2]
        num_candidates = len(candidates)
        
        # Primary candidate selection
        primary_idx = int(np.floor(np.clip(output0, 0.0, 0.999999) * num_candidates))
        primary_idx = np.clip(primary_idx, 0, num_candidates - 1)
        
        # Generate fallback order using output1 as tie-breaker/shuffle seed
        fallback_indices = self._generate_fallback_order(output1, num_candidates, primary_idx)
        
        # Optional orientation bias from output2
        prefer_rotated = output2 > 0.5
        
        # Try candidates in order with orientation preference
        for retry in range(min(self.max_retries, len(fallback_indices))):
            candidate_idx = fallback_indices[retry]
            candidate = candidates[candidate_idx]
            
            # Apply orientation bias if requested
            if prefer_rotated and candidate.orientation > 0:
                # Prefer rotated orientations
                pass
            elif not prefer_rotated and candidate.orientation == 0:
                # Prefer original orientation
                pass
            
            # Validate candidate
            if self._validate_candidate(candidate, validation_func, current_box, state):
                return candidate, retry
        
        return None, self.max_retries
    
    def _select_mode_b(self, network_output: np.ndarray, candidates: List[Candidate],
                      candidate_features: np.ndarray, validation_func, current_box: Box, state) -> Tuple[Optional[Candidate], int]:
        """Mode B: Embedding dot product selection."""
        if len(network_output) < self.embedding_size:
            raise ValueError(f"Mode B requires {self.embedding_size} network outputs, got {len(network_output)}")
        
        # Extract embedding vector
        embedding = network_output[:self.embedding_size]
        
        # Project candidate features and compute scores
        if candidate_features.shape[1] >= self.embedding_size:
            # Use first embedding_size features if candidate features are larger
            cand_feat_subset = candidate_features[:, :self.embedding_size]
        else:
            # Pad candidate features if smaller
            padding = np.zeros((candidate_features.shape[0], 
                              self.embedding_size - candidate_features.shape[1]))
            cand_feat_subset = np.hstack([candidate_features, padding])
        
        # Apply projection matrix
        projected_features = np.dot(cand_feat_subset, self.projection_matrix.T)
        
        # Compute dot product scores
        scores = np.dot(projected_features, embedding)
        
        # Sort candidates by score (descending)
        sorted_indices = np.argsort(scores)[::-1]
        
        # Try candidates in descending score order
        for retry in range(min(self.max_retries, len(sorted_indices))):
            candidate_idx = sorted_indices[retry]
            candidate = candidates[candidate_idx]
            
            # Validate candidate
            if self._validate_candidate(candidate, validation_func, current_box, state):
                return candidate, retry
        
        return None, self.max_retries
    
    def _generate_fallback_order(self, tie_breaker: float, num_candidates: int, primary_idx: int) -> List[int]:
        """Generate fallback candidate order for Mode A."""
        # Use tie_breaker as seed for deterministic shuffle
        np.random.seed(int(abs(tie_breaker) * 1000) % 2**31)
        
        # Create fallback order starting with primary
        indices = list(range(num_candidates))
        indices.remove(primary_idx)
        np.random.shuffle(indices)
        
        return [primary_idx] + indices
    
    def _validate_candidate(self, candidate: Candidate, validation_func, current_box: Box, state) -> bool:
        """Validate candidate placement using provided validation function."""
        try:
            # Create temporary box for validation
            temp_box = Box(candidate.x, candidate.y, candidate.z, 
                          candidate.w, candidate.d, candidate.h, current_box.ID)
            
            # Use validation function (e.g., eval_drop)
            result = validation_func(temp_box, candidate.x, candidate.y, state.placed_boxes,
                                   state.container_x, state.container_y, state.container_z)
            
            return result is not None
        except:
            return False
    
    def get_required_outputs(self) -> int:
        """Get number of network outputs required for this policy mode."""
        if self.mode == "A":
            return 3
        else:  # Mode B
            return self.embedding_size
    
    def get_mode_info(self) -> dict:
        """Get information about current policy mode."""
        info = {
            'mode': self.mode,
            'required_outputs': self.get_required_outputs(),
            'max_retries': self.max_retries
        }
        
        if self.mode == "B":
            info['embedding_size'] = self.embedding_size
            info['projection_matrix_shape'] = self.projection_matrix.shape
        
        return info






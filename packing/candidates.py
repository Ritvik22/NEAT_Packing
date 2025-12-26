"""
CandidateGenerator: Generates feasible placement candidates using EMS, corners, and heightmap-derived positions.
"""
import numpy as np
from typing import List, Tuple, Set
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Box import Box
from packing.state import PackingState

class Candidate:
    def __init__(self, x: float, y: float, z: float, w: float, d: float, h: float, orientation: int):
        self.x = x
        self.y = y  
        self.z = z
        self.w = w
        self.d = d
        self.h = h
        self.orientation = orientation  # 0-5 for 6 orientations
        
    def get_volume(self) -> float:
        return self.w * self.d * self.h
    
    def __hash__(self):
        return hash((round(self.x, 3), round(self.y, 3), round(self.z, 3), 
                    round(self.w, 3), round(self.d, 3), round(self.h, 3)))
    
    def __eq__(self, other):
        if not isinstance(other, Candidate):
            return False
        return (abs(self.x - other.x) < 0.001 and abs(self.y - other.y) < 0.001 and 
                abs(self.z - other.z) < 0.001 and abs(self.w - other.w) < 0.001 and
                abs(self.d - other.d) < 0.001 and abs(self.h - other.h) < 0.001)

class CandidateGenerator:
    def __init__(self, max_candidates: int = 200):
        self.max_candidates = max_candidates
        
        # 6 axis-aligned orientations: (w,d,h) -> (w',d',h')
        self.orientations = [
            (0, 1, 2),  # original (w,d,h)
            (0, 2, 1),  # (w,h,d)  
            (1, 0, 2),  # (d,w,h)
            (1, 2, 0),  # (d,h,w)
            (2, 0, 1),  # (h,w,d)
            (2, 1, 0),  # (h,d,w)
        ]
    
    def generate_candidates(self, box: Box, state: PackingState) -> List[Candidate]:
        """Generate all feasible placement candidates for the given box in current state."""
        candidates = set()  # Use set for deduplication
        
        # Get box dimensions for all orientations
        original_dims = [box.w, box.d, box.h]
        
        for orientation_id, (i, j, k) in enumerate(self.orientations):
            w, d, h = original_dims[i], original_dims[j], original_dims[k]
            
            # Skip if box doesn't fit in container in this orientation
            if w > state.container_x or d > state.container_y or h > state.container_z:
                continue
            
            # Generate placement positions for this orientation
            positions = self._generate_positions(w, d, h, state)
            
            for x, y, z in positions:
                # Create candidate
                candidate = Candidate(x, y, z, w, d, h, orientation_id)
                
                # Basic feasibility check
                if self._is_candidate_feasible(candidate, state):
                    candidates.add(candidate)
                    
                    # Limit candidates for performance
                    if len(candidates) >= self.max_candidates:
                        break
            
            if len(candidates) >= self.max_candidates:
                break
        
        return list(candidates)[:self.max_candidates]
    
    def _generate_positions(self, w: float, d: float, h: float, state: PackingState) -> List[Tuple[float, float, float]]:
        """Generate candidate positions using multiple strategies."""
        positions = set()
        
        # Strategy 1: Corner positions from existing boxes
        positions.update(self._get_corner_positions(w, d, h, state))
        
        # Strategy 2: Empty Maximal Spaces (EMS) approximation
        positions.update(self._get_ems_positions(w, d, h, state))
        
        # Strategy 3: Heightmap-derived positions  
        positions.update(self._get_heightmap_positions(w, d, h, state))
        
        # Strategy 4: Grid-based systematic positions (fallback)
        if len(positions) < 50:  # Ensure minimum diversity
            positions.update(self._get_grid_positions(w, d, h, state))
        
        return list(positions)
    
    def _get_corner_positions(self, w: float, d: float, h: float, state: PackingState) -> Set[Tuple[float, float, float]]:
        """Generate corner positions from existing box placements."""
        positions = set()
        
        # Always include container corners
        positions.add((0.0, 0.0, 0.0))  # Origin
        
        # Add corners from each placed box
        for box in state.placed_boxes:
            corners = [
                (box.x + box.w, box.y, box.z),          # Right edge
                (box.x, box.y + box.d, box.z),          # Back edge  
                (box.x, box.y, box.z + box.h),          # Top
                (box.x + box.w, box.y + box.d, box.z),  # Back-right edge
                (box.x + box.w, box.y, box.z + box.h),  # Right-top
                (box.x, box.y + box.d, box.z + box.h),  # Back-top
                (box.x + box.w, box.y + box.d, box.z + box.h),  # Back-right-top
            ]
            
            for x, y, z in corners:
                # Check if position allows box to fit in container
                if (x + w <= state.container_x and 
                    y + d <= state.container_y and
                    z + h <= state.container_z):
                    positions.add((x, y, z))
        
        return positions
    
    def _get_ems_positions(self, w: float, d: float, h: float, state: PackingState) -> Set[Tuple[float, float, float]]:
        """Generate positions using Empty Maximal Spaces approximation."""
        positions = set()
        
        if not state.placed_boxes:
            positions.add((0.0, 0.0, 0.0))
            return positions
        
        # Simple EMS approximation: find gaps between boxes
        x_coords = {0.0, state.container_x}
        y_coords = {0.0, state.container_y}
        z_coords = {0.0, state.container_z}
        
        # Collect coordinate boundaries from placed boxes
        for box in state.placed_boxes:
            x_coords.update([box.x, box.x + box.w])
            y_coords.update([box.y, box.y + box.d])  
            z_coords.update([box.z, box.z + box.h])
        
        x_list = sorted(x_coords)
        y_list = sorted(y_coords)
        z_list = sorted(z_coords)
        
        # Check potential placements at coordinate intersections
        for i, x in enumerate(x_list[:-1]):
            for j, y in enumerate(y_list[:-1]):
                for k, z in enumerate(z_list[:-1]):
                    # Check if box fits in this space
                    if (x + w <= state.container_x and 
                        y + d <= state.container_y and
                        z + h <= state.container_z):
                        positions.add((x, y, z))
        
        return positions
    
    def _get_heightmap_positions(self, w: float, d: float, h: float, state: PackingState) -> Set[Tuple[float, float, float]]:
        """Generate positions based on heightmap analysis."""
        positions = set()
        
        # Sample positions on heightmap grid
        resolution = state.heightmap_resolution
        step = max(1, resolution // 8)  # Sample every few cells for efficiency
        
        for i in range(0, resolution, step):
            for j in range(0, resolution, step):
                x = i * state.cell_size_x
                y = j * state.cell_size_y
                
                # Check if box fits in container from this position
                if x + w <= state.container_x and y + d <= state.container_y:
                    # Get support height from heightmap sampling
                    support_info = state.sample_support_at_position(x, y, w, d)
                    z = support_info['support_height']
                    
                    # Check if box fits vertically
                    if z + h <= state.container_z:
                        positions.add((x, y, z))
        
        return positions
    
    def _get_grid_positions(self, w: float, d: float, h: float, state: PackingState) -> Set[Tuple[float, float, float]]:
        """Generate systematic grid positions as fallback."""
        positions = set()
        
        # Coarse grid for systematic coverage
        x_steps = max(3, int((state.container_x - w) / (w * 0.5)) + 1) if w > 0 else 1
        y_steps = max(3, int((state.container_y - d) / (d * 0.5)) + 1) if d > 0 else 1
        z_steps = max(2, int((state.container_z - h) / (h * 0.5)) + 1) if h > 0 else 1
        
        for i in range(x_steps):
            for j in range(y_steps):
                for k in range(z_steps):
                    x = i * (state.container_x - w) / max(x_steps - 1, 1) if x_steps > 1 else 0
                    y = j * (state.container_y - d) / max(y_steps - 1, 1) if y_steps > 1 else 0
                    z = k * (state.container_z - h) / max(z_steps - 1, 1) if z_steps > 1 else 0
                    
                    positions.add((x, y, z))
        
        return positions
    
    def _is_candidate_feasible(self, candidate: Candidate, state: PackingState) -> bool:
        """Quick feasibility check for candidate placement."""
        # Check container bounds
        if (candidate.x < 0 or candidate.y < 0 or candidate.z < 0 or
            candidate.x + candidate.w > state.container_x or
            candidate.y + candidate.d > state.container_y or
            candidate.z + candidate.h > state.container_z):
            return False
        
        # Quick overlap check with existing boxes (simplified)
        for box in state.placed_boxes:
            if self._boxes_overlap(candidate, box):
                return False
        
        return True
    
    def _boxes_overlap(self, cand: Candidate, box: Box) -> bool:
        """Check if candidate overlaps with existing box."""
        return not (cand.x + cand.w <= box.x or box.x + box.w <= cand.x or
                   cand.y + cand.d <= box.y or box.y + box.d <= cand.y or
                   cand.z + cand.h <= box.z or box.z + box.h <= cand.z)
    
    def get_orientation_name(self, orientation_id: int) -> str:
        """Get human-readable name for orientation."""
        names = ["w×d×h", "w×h×d", "d×w×h", "d×h×w", "h×w×d", "h×d×w"]
        return names[orientation_id] if 0 <= orientation_id < len(names) else "unknown"






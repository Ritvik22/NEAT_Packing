"""
FeatureExtractor: Builds global feature vector and candidate feature matrix for NEAT input.
"""
import numpy as np
from typing import List, Tuple, Dict
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Box import Box
from packing.state import PackingState
from packing.candidates import Candidate

class FeatureExtractor:
    def __init__(self, heightmap_resolution: int = 24, voxel_enabled: bool = True,
                 voxel_resolution: Tuple[int, int, int] = (24, 24, 12)):
        self.heightmap_resolution = heightmap_resolution
        self.voxel_enabled = voxel_enabled
        self.voxel_resolution = voxel_resolution
        
        # Calculate feature dimensions
        self._calculate_dimensions()
        
    def _calculate_dimensions(self):
        """Calculate and cache feature dimensions."""
        # Global features
        heightmap_features = self.heightmap_resolution * self.heightmap_resolution  # Flattened heightmap
        heightmap_stats = 7  # mean, std, max, p90, p99, roughness_mean, roughness_max, flat_area_ratio
        
        voxel_features = 0
        if self.voxel_enabled:
            # Can use full voxel grid or summary slices - using slice summaries for efficiency
            voxel_features = sum(self.voxel_resolution)  # Layer sums for each axis
        
        void_features = 2  # trapped_void_ratio, accessible_void_ratio
        remaining_box_stats = 24  # min/mean/std/max + quantiles for w,d,h,vol (6 each)
        top5_volumes = 5
        hardness_fractions = 4  # too-tall, too-wide, large-footprint, misc
        progress_features = 4  # packed_vol_ratio, remaining_space_ratio, placed_count_ratio, remaining_count_ratio
        pressure_features = 3  # pressure, log1p(pressure), clipped_pressure
        
        self.global_feature_dim = (heightmap_features + heightmap_stats + voxel_features + 
                                  void_features + remaining_box_stats + top5_volumes +
                                  hardness_fractions + progress_features + pressure_features)
        
        # Candidate features  
        feasibility_flags = 3  # fits, no_overlap, in_bounds
        margins = 3  # x_margin, y_margin, z_margin
        support_stability = 6  # support_area_ratio, overhang_ratio, support_edge_ratio, max_overhang_x, max_overhang_y, contact_patches
        surface_impact = 4  # delta_max_height, delta_roughness, delta_flat_ratio, delta_trapped_void
        local_void = 1  # local_void_ratio
        candidate_metadata = 9  # orientation_onehot(6) + position(3)
        
        self.candidate_feature_dim = (feasibility_flags + margins + support_stability + 
                                     surface_impact + local_void + candidate_metadata)
        
        print(f"Global feature dim: {self.global_feature_dim}")
        print(f"Candidate feature dim: {self.candidate_feature_dim}")
    
    def extract_global_features(self, state: PackingState, remaining_boxes: List[Box]) -> np.ndarray:
        """Extract global state features."""
        features = []
        
        # 1. Heightmap (flattened and normalized)
        heightmap_norm = state.heightmap.flatten() / state.container_z
        features.extend(heightmap_norm)
        
        # 2. Heightmap statistics
        heightmap_stats = state.get_heightmap_stats()
        features.extend([
            heightmap_stats['mean'], heightmap_stats['std'], heightmap_stats['max'],
            heightmap_stats['p90'], heightmap_stats['p99'], heightmap_stats['roughness_mean'],
            heightmap_stats['roughness_max'], heightmap_stats['flat_area_ratio']
        ])
        
        # 3. Voxel features (if enabled)
        if self.voxel_enabled and state.voxel_grid is not None:
            # Use layer sums for efficiency instead of full grid
            x_layers = np.sum(state.voxel_grid, axis=(1, 2)) / (self.voxel_resolution[1] * self.voxel_resolution[2])
            y_layers = np.sum(state.voxel_grid, axis=(0, 2)) / (self.voxel_resolution[0] * self.voxel_resolution[2])
            z_layers = np.sum(state.voxel_grid, axis=(0, 1)) / (self.voxel_resolution[0] * self.voxel_resolution[1])
            features.extend(x_layers)
            features.extend(y_layers)  
            features.extend(z_layers)
        
        # 4. Void analysis
        features.extend([state.trapped_void_ratio, state.accessible_void_ratio])
        
        # 5. Remaining boxes statistics
        if remaining_boxes:
            remaining_stats = self._analyze_remaining_boxes(remaining_boxes, state)
            features.extend(remaining_stats)
        else:
            features.extend([0.0] * 33)  # 24 + 5 + 4
        
        # 6. Progress and utilization
        total_boxes = len(state.placed_boxes) + len(remaining_boxes)
        progress = state.get_progress_ratios(total_boxes, len(remaining_boxes))
        features.extend([progress['packed_vol_ratio'], progress['remaining_space_ratio'],
                        progress['placed_count_ratio'], progress['remaining_count_ratio']])
        
        # 7. Packing pressure
        remaining_vol = sum(box.get_volume() for box in remaining_boxes)
        remaining_space = state.get_remaining_space()
        pressure = remaining_vol / max(remaining_space, 1e-12)
        features.extend([pressure, np.log1p(pressure), min(pressure, 10.0)])
        
        return np.array(features, dtype=np.float32)
    
    def extract_candidate_features(self, candidates: List[Candidate], current_box: Box, 
                                 state: PackingState) -> np.ndarray:
        """Extract feature matrix for all candidates."""
        if not candidates:
            return np.zeros((0, self.candidate_feature_dim), dtype=np.float32)
        
        candidate_features = []
        
        for candidate in candidates:
            features = []
            
            # 1. Feasibility flags (should all be 1 for valid candidates)
            fits_flag = 1.0 if (candidate.x + candidate.w <= state.container_x and
                               candidate.y + candidate.d <= state.container_y and
                               candidate.z + candidate.h <= state.container_z) else 0.0
            overlap_flag = 1.0 if not self._has_overlap(candidate, state.placed_boxes) else 0.0
            in_bounds_flag = 1.0 if (candidate.x >= 0 and candidate.y >= 0 and candidate.z >= 0) else 0.0
            features.extend([fits_flag, overlap_flag, in_bounds_flag])
            
            # 2. Normalized margins
            x_margin = (state.container_x - candidate.x - candidate.w) / state.container_x
            y_margin = (state.container_y - candidate.y - candidate.d) / state.container_y  
            z_margin = (state.container_z - candidate.z - candidate.h) / state.container_z
            features.extend([x_margin, y_margin, z_margin])
            
            # 3. Support and stability analysis
            support_info = self._analyze_support(candidate, state)
            features.extend([
                support_info['support_area_ratio'], support_info['overhang_ratio'],
                support_info['support_edge_ratio'], support_info['max_overhang_x'],
                support_info['max_overhang_y'], support_info['contact_patches']
            ])
            
            # 4. Surface impact analysis
            impact = self._analyze_surface_impact(candidate, state)
            features.extend([
                impact['delta_max_height'], impact['delta_roughness'],
                impact['delta_flat_ratio'], impact['delta_trapped_void']
            ])
            
            # 5. Local void quality
            local_void = self._analyze_local_void(candidate, state)
            features.append(local_void)
            
            # 6. Candidate metadata
            # Orientation one-hot (6 dimensions)
            orientation_onehot = [0.0] * 6
            if 0 <= candidate.orientation < 6:
                orientation_onehot[candidate.orientation] = 1.0
            features.extend(orientation_onehot)
            
            # Normalized position
            features.extend([
                candidate.x / state.container_x,
                candidate.y / state.container_y,
                candidate.z / state.container_z
            ])
            
            candidate_features.append(features)
        
        return np.array(candidate_features, dtype=np.float32)
    
    def _analyze_remaining_boxes(self, remaining_boxes: List[Box], state: PackingState) -> List[float]:
        """Analyze statistics of remaining boxes."""
        if not remaining_boxes:
            return [0.0] * 33
        
        # Normalize dimensions by container
        widths = np.array([box.w / state.container_x for box in remaining_boxes])
        depths = np.array([box.d / state.container_y for box in remaining_boxes])
        heights = np.array([box.h / state.container_z for box in remaining_boxes])
        volumes = np.array([box.get_volume() / state.max_volume for box in remaining_boxes])
        
        stats = []
        
        # Statistics for each dimension
        for dim_array in [widths, depths, heights, volumes]:
            stats.extend([
                np.min(dim_array), np.mean(dim_array), np.std(dim_array), np.max(dim_array),
                np.percentile(dim_array, 25), np.percentile(dim_array, 75)
            ])
        
        # Top-5 volumes (padded with zeros if fewer than 5)
        sorted_volumes = sorted([box.get_volume() / state.max_volume for box in remaining_boxes], reverse=True)
        top5 = (sorted_volumes + [0.0] * 5)[:5]
        stats.extend(top5)
        
        # Hardness fractions
        too_tall = sum(1 for box in remaining_boxes if box.h > state.container_z - np.max(state.heightmap)) / len(remaining_boxes)
        too_wide = sum(1 for box in remaining_boxes if box.w > state.container_x * 0.8 or box.d > state.container_y * 0.8) / len(remaining_boxes)  
        large_footprint = sum(1 for box in remaining_boxes if box.w * box.d > (state.container_x * state.container_y) * 0.5) / len(remaining_boxes)
        misc_hard = sum(1 for box in remaining_boxes if box.get_volume() > state.max_volume * 0.3) / len(remaining_boxes)
        stats.extend([too_tall, too_wide, large_footprint, misc_hard])
        
        return stats
    
    def _analyze_support(self, candidate: Candidate, state: PackingState) -> Dict[str, float]:
        """Analyze support and stability for candidate placement."""
        # Sample support using heightmap
        support_info = state.sample_support_at_position(candidate.x, candidate.y, candidate.w, candidate.d)
        
        # Calculate additional support metrics
        footprint_area = candidate.w * candidate.d
        
        # Overhang analysis (simplified)
        edge_support = 0.8  # Assume good edge support for now
        overhang_ratio = max(0.0, 1.0 - support_info['support_uniformity'])
        
        return {
            'support_area_ratio': min(1.0, footprint_area / max(footprint_area, 0.01)),  # Simplified
            'overhang_ratio': overhang_ratio,
            'support_edge_ratio': edge_support,
            'max_overhang_x': overhang_ratio * candidate.w / state.container_x,
            'max_overhang_y': overhang_ratio * candidate.d / state.container_y,
            'contact_patches': 1.0  # Simplified
        }
    
    def _analyze_surface_impact(self, candidate: Candidate, state: PackingState) -> Dict[str, float]:
        """Analyze impact on surface properties if candidate is placed."""
        current_stats = state.get_heightmap_stats()
        
        # Estimate changes (simplified approximation)
        new_height = candidate.z + candidate.h
        current_max = current_stats['max'] * state.container_z
        
        delta_max_height = (new_height - current_max) / state.container_z if new_height > current_max else 0.0
        
        # Rough estimates for other metrics
        delta_roughness = 0.1 if delta_max_height > 0.05 else 0.0
        delta_flat_ratio = -0.05 if delta_max_height > 0.05 else 0.0
        delta_trapped_void = 0.02 if candidate.z > 0 else 0.0
        
        return {
            'delta_max_height': delta_max_height,
            'delta_roughness': delta_roughness,
            'delta_flat_ratio': delta_flat_ratio,
            'delta_trapped_void': delta_trapped_void
        }
    
    def _analyze_local_void(self, candidate: Candidate, state: PackingState) -> float:
        """Analyze local void ratio around candidate position."""
        if not state.voxel_enabled:
            # Heightmap approximation
            neighborhood_size = max(1, int(candidate.w / state.cell_size_x))
            hi = int(candidate.x / state.cell_size_x)
            hj = int(candidate.y / state.cell_size_y)
            
            total_cells = 0
            empty_cells = 0
            
            for di in range(-neighborhood_size, neighborhood_size + 1):
                for dj in range(-neighborhood_size, neighborhood_size + 1):
                    ni, nj = hi + di, hj + dj
                    if 0 <= ni < state.heightmap_resolution and 0 <= nj < state.heightmap_resolution:
                        total_cells += 1
                        if state.heightmap[ni, nj] < candidate.z + candidate.h * 0.5:
                            empty_cells += 1
            
            return empty_cells / max(total_cells, 1.0)
        
        # Voxel-based analysis
        # Convert candidate to voxel coordinates
        vx = int(candidate.x / state.voxel_size_x)
        vy = int(candidate.y / state.voxel_size_y) 
        vz = int(candidate.z / state.voxel_size_z)
        
        # Sample neighborhood around candidate
        neighborhood_radius = 2
        total_voxels = 0
        empty_voxels = 0
        
        for dx in range(-neighborhood_radius, neighborhood_radius + 1):
            for dy in range(-neighborhood_radius, neighborhood_radius + 1):
                for dz in range(-neighborhood_radius, neighborhood_radius + 1):
                    nx, ny, nz = vx + dx, vy + dy, vz + dz
                    if (0 <= nx < state.voxel_resolution[0] and
                        0 <= ny < state.voxel_resolution[1] and
                        0 <= nz < state.voxel_resolution[2]):
                        total_voxels += 1
                        if not state.voxel_grid[nx, ny, nz]:
                            empty_voxels += 1
        
        return empty_voxels / max(total_voxels, 1.0)
    
    def _has_overlap(self, candidate: Candidate, placed_boxes: List[Box]) -> bool:
        """Check if candidate overlaps with any placed boxes."""
        for box in placed_boxes:
            if not (candidate.x + candidate.w <= box.x or box.x + box.w <= candidate.x or
                   candidate.y + candidate.d <= box.y or box.y + box.d <= candidate.y or
                   candidate.z + candidate.h <= box.z or box.z + box.h <= candidate.z):
                return True
        return False
    
    def get_feature_dimensions(self) -> Tuple[int, int]:
        """Get dimensions of global and candidate features."""
        return self.global_feature_dim, self.candidate_feature_dim






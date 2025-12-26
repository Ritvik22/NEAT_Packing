"""
PackingState: Maintains current packing state including placed boxes, heightmap, and optional voxel occupancy.
"""
import numpy as np
from typing import List, Tuple, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Box import Box

class PackingState:
    def __init__(self, container_x: float, container_y: float, container_z: float, 
                 heightmap_resolution: int = 24, voxel_enabled: bool = True,
                 voxel_resolution: Tuple[int, int, int] = (24, 24, 12)):
        self.container_x = container_x
        self.container_y = container_y
        self.container_z = container_z
        
        # Placed boxes and volume tracking
        self.placed_boxes: List[Box] = []
        self.packed_volume = 0.0
        self.max_volume = container_x * container_y * container_z
        
        # Heightmap for 2D floor representation
        self.heightmap_resolution = heightmap_resolution
        self.heightmap = np.zeros((heightmap_resolution, heightmap_resolution), dtype=np.float32)
        self.cell_size_x = container_x / heightmap_resolution
        self.cell_size_y = container_y / heightmap_resolution
        
        # Optional 3D voxel occupancy
        self.voxel_enabled = voxel_enabled
        if voxel_enabled:
            self.voxel_resolution = voxel_resolution
            self.voxel_grid = np.zeros(voxel_resolution, dtype=np.bool_)
            self.voxel_size_x = container_x / voxel_resolution[0]
            self.voxel_size_y = container_y / voxel_resolution[1] 
            self.voxel_size_z = container_z / voxel_resolution[2]
        
        # Accessibility tracking
        self.accessible_from_top = None
        self.trapped_void_ratio = 0.0
        self.accessible_void_ratio = 1.0
        self.flood_fill_counter = 0
        self.flood_fill_interval = 5
        
        # Recent placement history for incremental updates
        self.recent_placements = []
    
    def add_box(self, box: Box) -> None:
        """Add a box to the packing state and update all derived structures."""
        self.placed_boxes.append(box)
        self.packed_volume += box.get_volume()
        self.recent_placements.append(box)
        
        # Update heightmap incrementally
        self._update_heightmap_for_box(box)
        
        # Update voxel grid if enabled
        if self.voxel_enabled:
            self._update_voxel_for_box(box)
            
            # Periodically update flood fill
            self.flood_fill_counter += 1
            if self.flood_fill_counter >= self.flood_fill_interval:
                self._update_flood_fill()
                self.flood_fill_counter = 0
    
    def _update_heightmap_for_box(self, box: Box) -> None:
        """Update heightmap with new box placement."""
        # Convert box coordinates to heightmap indices
        start_i = max(0, int(box.x / self.cell_size_x))
        end_i = min(self.heightmap_resolution - 1, int((box.x + box.w) / self.cell_size_x))
        start_j = max(0, int(box.y / self.cell_size_y))  
        end_j = min(self.heightmap_resolution - 1, int((box.y + box.d) / self.cell_size_y))
        
        # Update height values
        box_top = box.z + box.h
        for i in range(start_i, end_i + 1):
            for j in range(start_j, end_j + 1):
                self.heightmap[i, j] = max(self.heightmap[i, j], box_top)
    
    def _update_voxel_for_box(self, box: Box) -> None:
        """Update voxel occupancy grid with new box placement."""
        if not self.voxel_enabled:
            return
            
        # Convert box coordinates to voxel indices
        start_x = max(0, int(box.x / self.voxel_size_x))
        end_x = min(self.voxel_resolution[0] - 1, int((box.x + box.w) / self.voxel_size_x))
        start_y = max(0, int(box.y / self.voxel_size_y))
        end_y = min(self.voxel_resolution[1] - 1, int((box.y + box.d) / self.voxel_size_y))
        start_z = max(0, int(box.z / self.voxel_size_z))
        end_z = min(self.voxel_resolution[2] - 1, int((box.z + box.h) / self.voxel_size_z))
        
        # Mark voxels as occupied
        self.voxel_grid[start_x:end_x+1, start_y:end_y+1, start_z:end_z+1] = True
    
    def _update_flood_fill(self) -> None:
        """Update trapped void analysis using flood fill from top boundary."""
        if not self.voxel_enabled:
            # Use heightmap approximation
            self._update_trapped_void_heightmap()
            return
            
        # 3D flood fill from top boundary
        accessible = np.zeros_like(self.voxel_grid)
        queue = []
        
        # Start from top boundary (all unoccupied voxels at top layer)
        for i in range(self.voxel_resolution[0]):
            for j in range(self.voxel_resolution[1]):
                if not self.voxel_grid[i, j, -1]:  # Top layer, unoccupied
                    accessible[i, j, -1] = True
                    queue.append((i, j, self.voxel_resolution[2] - 1))
        
        # Flood fill in 6-connected neighborhood
        directions = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
        
        while queue:
            x, y, z = queue.pop(0)
            
            for dx, dy, dz in directions:
                nx, ny, nz = x + dx, y + dy, z + dz
                
                # Check bounds
                if (0 <= nx < self.voxel_resolution[0] and 
                    0 <= ny < self.voxel_resolution[1] and
                    0 <= nz < self.voxel_resolution[2]):
                    
                    # If unoccupied and not yet accessible
                    if not self.voxel_grid[nx, ny, nz] and not accessible[nx, ny, nz]:
                        accessible[nx, ny, nz] = True
                        queue.append((nx, ny, nz))
        
        self.accessible_from_top = accessible
        
        # Calculate ratios
        total_empty_voxels = np.sum(~self.voxel_grid)
        accessible_voxels = np.sum(accessible)
        
        if total_empty_voxels > 0:
            self.accessible_void_ratio = accessible_voxels / total_empty_voxels
            self.trapped_void_ratio = 1.0 - self.accessible_void_ratio
        else:
            self.accessible_void_ratio = 0.0
            self.trapped_void_ratio = 0.0
    
    def _update_trapped_void_heightmap(self) -> None:
        """Approximate trapped void using heightmap analysis."""
        # Simple heuristic: look for enclosed low areas in heightmap
        h = self.heightmap
        rows, cols = h.shape
        
        enclosed_area = 0
        total_area = rows * cols
        
        # Check each cell for being "trapped" (surrounded by higher cells)
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                current_height = h[i, j]
                neighbors = [h[i-1,j], h[i+1,j], h[i,j-1], h[i,j+1]]
                min_neighbor = min(neighbors)
                
                # If current cell is significantly lower than all neighbors
                if current_height < min_neighbor - 0.1:  # 0.1 threshold
                    enclosed_area += 1
        
        self.trapped_void_ratio = enclosed_area / total_area if total_area > 0 else 0.0
        self.accessible_void_ratio = 1.0 - self.trapped_void_ratio
    
    def get_heightmap_stats(self) -> dict:
        """Get statistical summary of heightmap."""
        h = self.heightmap.flatten()
        h_norm = h / self.container_z  # Normalize by container height
        
        # Basic statistics
        stats = {
            'mean': np.mean(h_norm),
            'std': np.std(h_norm),
            'max': np.max(h_norm),
            'p90': np.percentile(h_norm, 90),
            'p99': np.percentile(h_norm, 99)
        }
        
        # Roughness (gradient magnitude)
        grad_x, grad_y = np.gradient(self.heightmap)
        roughness = np.sqrt(grad_x**2 + grad_y**2) / self.container_z
        stats['roughness_mean'] = np.mean(roughness)
        stats['roughness_max'] = np.max(roughness)
        
        # Flat area ratio (low gradient areas)
        flat_threshold = 0.01  # Normalized gradient threshold
        flat_area = np.sum(roughness < flat_threshold)
        stats['flat_area_ratio'] = flat_area / roughness.size
        
        return stats
    
    def get_utilization_ratio(self) -> float:
        """Get current volume utilization ratio."""
        return self.packed_volume / self.max_volume
    
    def get_remaining_space(self) -> float:
        """Get remaining available space."""
        return self.max_volume - self.packed_volume
    
    def get_progress_ratios(self, total_boxes: int, remaining_boxes: int) -> dict:
        """Get progress tracking ratios."""
        return {
            'packed_vol_ratio': self.get_utilization_ratio(),
            'remaining_space_ratio': self.get_remaining_space() / self.max_volume,
            'placed_count_ratio': len(self.placed_boxes) / total_boxes if total_boxes > 0 else 0.0,
            'remaining_count_ratio': remaining_boxes / total_boxes if total_boxes > 0 else 0.0
        }
    
    def sample_support_at_position(self, x: float, y: float, footprint_w: float, footprint_d: float,
                                 grid_size: int = 6) -> dict:
        """Sample support quality at given position using heightmap."""
        support_samples = []
        
        # Sample grid points within footprint
        for i in range(grid_size):
            for j in range(grid_size):
                sample_x = x + (i + 0.5) * footprint_w / grid_size
                sample_y = y + (j + 0.5) * footprint_d / grid_size
                
                # Convert to heightmap coordinates
                hi = int(sample_x / self.cell_size_x)
                hj = int(sample_y / self.cell_size_y)
                
                if 0 <= hi < self.heightmap_resolution and 0 <= hj < self.heightmap_resolution:
                    support_samples.append(self.heightmap[hi, hj])
                else:
                    support_samples.append(0.0)  # Ground level support
        
        if not support_samples:
            return {'support_height': 0.0, 'support_uniformity': 1.0}
        
        support_height = np.max(support_samples)  # Height to place box
        support_uniformity = 1.0 - (np.std(support_samples) / max(np.mean(support_samples), 0.01))
        
        return {
            'support_height': support_height,
            'support_uniformity': max(0.0, min(1.0, support_uniformity))
        }






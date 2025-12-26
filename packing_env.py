import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Box import Box
from packing.candidates import CandidateGenerator, Candidate
from packing.state import PackingState

def rectangle_overlap_area(a, b):
    ax1, ax2 = a.x, a.x + a.w
    ay1, ay2 = a.y, a.y + a.d
    bx1, bx2 = b.x, b.x + b.w
    by1, by2 = b.y, b.y + b.d
    ow = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    od = max(0.0, min(ay2, by2) - max(ay1, by1))
    return ow * od

def eval_drop(a, x, y, placed, envelope_x, envelope_y, envelope_z, tolerance=0.01):
    if x < 0 or y < 0 or x + a.w > envelope_x or y + a.d > envelope_y:
        return None

    old = (a.x, a.y, a.z)
    a.x, a.y = x, y

    support_z = 0.0
    for b in placed:
        if rectangle_overlap_area(a, b) > 0.0:
            support_z = max(support_z, b.get_max_height())

    a.z = support_z
    height = a.get_max_height()
    if height > envelope_z:
        a.x, a.y, a.z = old
        return None

    total_overlap_area = 0.0
    for b in placed:
        if abs(a.z - b.get_max_height()) <= tolerance:
            total_overlap_area += rectangle_overlap_area(a, b)

    support_pct = total_overlap_area / max(a.get_footprint(), 1e-12)
    a.x, a.y, a.z = old
    return (height, support_pct, support_z)

# Removed unused analysis functions - now only using placed box positions

def extract_placed_box_positions(placed, envelope_x, envelope_y, envelope_z, max_boxes=50):
    """Extract normalized positions of all placed boxes.
    Returns a fixed-size vector with x, y, z, w, d, h for each box (normalized).
    Pads with zeros if fewer than max_boxes boxes are placed.
    """
    # Each box has 6 values: x, y, z (normalized), w, d, h (normalized)
    # Total: max_boxes * 6 values
    positions = []
    
    for i in range(max_boxes):
        if i < len(placed):
            box = placed[i]
            # Normalize positions and dimensions
            positions.extend([
                box.x / envelope_x,           # Normalized x position
                box.y / envelope_y,           # Normalized y position
                box.z / envelope_z,           # Normalized z position
                box.w / envelope_x,           # Normalized width
                box.d / envelope_y,           # Normalized depth
                box.h / envelope_z            # Normalized height
            ])
        else:
            # Pad with zeros
            positions.extend([0.0] * 6)
    
    return positions

def extract_summary_features(state, placed, envelope_x, envelope_y, envelope_z, max_vol):
    """Extract compact summary features from packing state (6 features total)."""
    features = []
    
    if len(placed) > 0:
        # Heightmap statistics (2 features)
        heightmap_stats = state.get_heightmap_stats()
        features.append(heightmap_stats['mean'])      # Mean height ratio
        features.append(heightmap_stats['max'])       # Max height ratio
        
        # Max height ratio
        max_height = max(b.get_max_height() for b in placed)
        max_height_ratio = max_height / envelope_z
        features.append(max_height_ratio)
        
        # Packed volume ratio
        packed_vol_ratio = state.packed_volume / max_vol
        features.append(packed_vol_ratio)
        
        # Free-space summary (2 features: remaining height ratio and utilization)
        remaining_height = envelope_z - max_height
        remaining_height_ratio = remaining_height / envelope_z
        features.append(remaining_height_ratio)
        
        # Compactness: how well-packed (lower is better)
        avg_height = sum(b.get_max_height() for b in placed) / len(placed)
        compactness = avg_height / envelope_z
        features.append(compactness)
    else:
        # No boxes placed yet - all zeros
        features = [0.0] * 6
    
    return features

def pack_with_candidates(net, boxes, envelope_x, envelope_y, envelope_z, 
                        max_candidates=25, embedding_size=8, support_tolerance=0.01):
    """Pack boxes using candidate-based placement with embedding scoring."""
    # Initialize packing state and candidate generator
    state = PackingState(envelope_x, envelope_y, envelope_z, 
                        heightmap_resolution=24, voxel_enabled=False)
    candidate_generator = CandidateGenerator(max_candidates=max_candidates)
    
    placed = []
    packed_vol = 0.0
    fails = 0
    max_vol = envelope_x * envelope_y * envelope_z
    
    for i, current_box in enumerate(boxes):
        # Generate candidates for current box
        candidates = candidate_generator.generate_candidates(current_box, state)
        
        if not candidates:
            fails += 1
            continue
        
        # Extract input features
        # Current box info (4 inputs)
        current_box_inputs = [
            current_box.w / envelope_x,
            current_box.d / envelope_y,
            current_box.h / envelope_z,
            current_box.get_volume() / max_vol,
        ]
        
        # Placed box positions (50 boxes * 6 = 300 inputs)
        placed_positions = extract_placed_box_positions(placed, envelope_x, envelope_y, envelope_z, max_boxes=50)
        
        # Summary features (6 inputs)
        summary_features = extract_summary_features(state, placed, envelope_x, envelope_y, envelope_z, max_vol)
        
        # Combine all inputs: 4 (current box) + 300 (placed boxes) + 6 (summary) = 310 inputs
        
        inp = tuple(current_box_inputs + placed_positions + summary_features)
        
        # Get network embedding output
        network_output = net.activate(inp)
        embedding = np.array(network_output[:embedding_size])  # Ensure correct size
        
        # Score each candidate using embedding
        best_candidate = None
        best_score = float('-inf')
        
        for candidate in candidates:
            # Extract candidate features (normalized)
            candidate_features = np.array([
                candidate.x / envelope_x,           # Normalized x
                candidate.y / envelope_y,           # Normalized y
                candidate.z / envelope_z,           # Normalized z
                candidate.w / envelope_x,           # Normalized width
                candidate.d / envelope_y,           # Normalized depth
                candidate.h / envelope_z,           # Normalized height
                candidate.get_volume() / max_vol,   # Volume ratio
            ])
            
            # Pad or truncate to match embedding size
            if len(candidate_features) < embedding_size:
                candidate_features = np.pad(candidate_features, (0, embedding_size - len(candidate_features)))
            else:
                candidate_features = candidate_features[:embedding_size]
            
            # Score: dot product of embedding and candidate features
            score = np.dot(embedding, candidate_features)
            
            # Validate candidate placement
            temp_box = Box(candidate.x, candidate.y, candidate.z, 
                          candidate.w, candidate.d, candidate.h, current_box.ID)
            validation = eval_drop(temp_box, candidate.x, candidate.y, placed,
                                  envelope_x, envelope_y, envelope_z, tolerance=support_tolerance)
            
            if validation is not None:
                # Valid candidate - check if it's the best so far
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
        
        # Place the best candidate if found
        if best_candidate is not None:
            placed_box = Box(best_candidate.x, best_candidate.y, best_candidate.z,
                           best_candidate.w, best_candidate.d, best_candidate.h,
                           current_box.ID)
            state.add_box(placed_box)
            placed.append(placed_box)
            packed_vol += placed_box.get_volume()
        else:
            fails += 1
    
    return packed_vol, fails, placed

def pack_with_net(net, boxes, envelope_x, envelope_y, envelope_z):
    placed = []
    packed_vol = 0.0
    fails = 0
    max_vol = envelope_x * envelope_y * envelope_z

    for i, a in enumerate(boxes):
        # Current box information (4 inputs)
        current_box_inputs = [
            a.w / envelope_x,                    # Box width ratio
            a.d / envelope_y,                    # Box depth ratio  
            a.h / envelope_z,                    # Box height ratio
            a.get_volume() / max_vol,            # Box volume ratio
        ]
        
        # Extract placed box positions (50 boxes * 6 values = 300 inputs)
        placed_positions = extract_placed_box_positions(placed, envelope_x, envelope_y, envelope_z, max_boxes=50)
        
        # Combine inputs (total: 4 + 600 = 604 inputs)
        inp = tuple(current_box_inputs + placed_positions)

        # Get NEAT's output: position + rotation + strategy
        output = net.activate(inp)
        x_norm, y_norm, rotation_choice = output[0], output[1], output[2]
        
        # Convert normalized coordinates to actual coordinates
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        
        # Handle rotation (0.5 threshold for 90-degree rotation)
        if rotation_choice > 0.5 and a.w != a.d:  # Only rotate if box isn't square
            a.w, a.d = a.d, a.w  # Swap width and depth
        
        x = x_norm * max(0, envelope_x - a.w)
        y = y_norm * max(0, envelope_y - a.d)

        # Validate the placement
        cand = eval_drop(a, x, y, placed, envelope_x, envelope_y, envelope_z)
        if cand is None:
            # If rotation failed, try without rotation
            if rotation_choice > 0.5 and a.w != a.d:
                a.w, a.d = a.d, a.w  # Swap back
                x = x_norm * max(0, envelope_x - a.w)
                y = y_norm * max(0, envelope_y - a.d)
                cand = eval_drop(a, x, y, placed, envelope_x, envelope_y, envelope_z)
            
            if cand is None:
                fails += 1
                continue

        # Place the box
        height, support_pct, support_z = cand
        a.x, a.y, a.z = x, y, support_z
        placed.append(a)
        packed_vol += a.get_volume()

    return packed_vol, fails, placed

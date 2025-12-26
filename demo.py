from greedyAlgorithm import drop_box_with_overlap_area_check, find_best_position
from Box import Box
import json
import os
import random
import Sort


def create_visualization_data(boxList, container_width=10, container_depth=10, container_height=10):
    """
    Convert Box objects to the JSON format expected by the Pack Formation Visualizer
    """
    # Create packing items in the format expected by the visualizer
    vPackingItems = []
    
    for i, box in enumerate(boxList):
        # Convert Box coordinates to the format expected by visualizer
        # The visualizer expects: [qw, qx, qy, qz, x, z, y] for aabbPoseInContainer
        # where qw, qx, qy, qz are quaternion components and x, z, y are position
        packing_item = {
            "partType": f"Box_{box.ID}",
            "partFullSize": [box.w, box.d, box.h],  # [width, depth, height]
            "aabbPoseInContainer": [1, 0, 0, 0, box.x+box.w/2-container_width/2, box.y+box.d/2-container_depth/2, box.z+box.h/2],  # [qw, qx, qy, qz, x, z, y]
            "mass": 1.0,  # Default mass
            "density": 1.0,  # Default density
            "partDescription": f"Box with ID {box.ID}",
            "notes": f"Generated from demo.py - Box {box.ID}"
        }
        vPackingItems.append(packing_item)
    
    # Create the complete packing data structure
    packing_data = {
        "packContainerType": "Custom Container",
        "containerInnerFullSize": [container_width, container_depth, container_height],
        "vPackingItems": vPackingItems
    }
    
    return packing_data


def save_visualization_data(packing_data, filename="demo_boxes.json"):
    """
    Save the packing data to a JSON file
    """
    with open(filename, 'w') as f:
        json.dump(packing_data, f, indent=2)
    print(f"Visualization data saved to {filename}")


# Create the box list

def run_greedy_algorithm(boxList, sorting_method, num_boxes, container_width, container_depth, container_height):
    boxQueue = []
    for i in range(num_boxes):
        boxQueue.append(Box(0, 0, 0, random.random() + 2, random.random() + 2, random.random()*0.1 + 1, i/3))

    boxList = []

    CONTAINER_WIDTH = container_width
    CONTAINER_DEPTH = container_depth
    CONTAINER_HEIGHT = container_height


    boxQueue = sorting_method(boxQueue)


    for box in boxQueue:
        result = find_best_position(box, boxList, 1000, 1, 50, 50, CONTAINER_WIDTH, CONTAINER_DEPTH)
        if result[0]:
            boxList.append(result[1])
            print("Greedy algorithm result:", result[1].z, result[1].x, result[1].y)
        else:
            print("Greedy algorithm result: Failed to place box")
    return boxList



# Generate visualization data
#visualization_data = create_visualization_data(boxList, CONTAINER_WIDTH, CONTAINER_DEPTH, CONTAINER_HEIGHT)

# Save to JSON file for the visualizer
#save_visualization_data(visualization_data)

#print(f"Generated {len(boxList)} boxes for visualization")
#print("Open Pack_Formation_Visualizer_1.4.html in a web browser and load the 'demo_boxes.json' file to visualize the boxes.")
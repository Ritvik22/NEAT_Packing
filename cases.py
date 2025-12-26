import random
from Box import Box

def make_case(n, envelope_x, envelope_y, envelope_z, seed=0):
    rng = random.Random(seed)
    boxes = []
    for i in range(n):
        w = rng.uniform(0.10 * envelope_x, 0.35 * envelope_x)
        d = rng.uniform(0.10 * envelope_y, 0.35 * envelope_y)
        h = rng.uniform(0.05 * envelope_z, 0.30 * envelope_z)
        boxes.append(Box(0.0, 0.0, 0.0, w, d, h, i))
    rng.shuffle(boxes)
    return boxes

def clone_boxes(boxes):
    return [Box(0.0, 0.0, 0.0, b.w, b.d, b.h, b.ID) for b in boxes]

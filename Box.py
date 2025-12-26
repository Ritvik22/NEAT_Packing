import numpy as np

#Add weight

class Box:

    def __init__(self, x, y, z, w, d, h, ID):
        self.x = x
        self.y = y
        self.z = z
        self.w = w
        self.h = h
        self.d = d
        self.ID = ID
        
    def get_vertices(self):
        return [
            [self.x, self.y, self.z],
            [self.x + self.w, self.y, self.z],
            [self.x + self.w, self.y, self.z+self.h],
            [self.x, self.y, self.z+self.h],
            [self.x, self.y + self.d, self.z],
            [self.x + self.w, self.y+self.d, self.z],
            [self.x + self.w, self.y+self.d, self.z+self.h],
            [self.x, self.y+self.d, self.z+self.h]
        ]
    
    def get_key(self):
        return([self.x, self.y, self.ID])

    def get_ID(self):
        return self.ID
    
    def get_footprint(self):
        return(self.w * self.d)
    
    def get_volume(self):
        return(self.w * self.h * self.d)
    
    def get_max_height(self):
        return(self.h + self.z)
    
    #python equivalent of toString
    def __str__(self):
        return(f"Box(x={self.x}, y={self.y}, z={self.z}, w={self.w}, h={self.h}, d={self.d}, ID={self.ID})")

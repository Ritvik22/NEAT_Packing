class BoxList:
   #boxList is a dictionary with ID as the key and Box as the value
    def __init__(self):
        self.boxList = {}

    def add_box(self, box):
        self.boxList[box.get_ID()] = box

    def get_box(self, ID):
        return self.boxList[ID]

    def get_box_list(self):
        return list(self.boxList.values())
        
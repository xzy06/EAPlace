from placedb import PlaceDB
from canvas import Canvas
import numpy as np
import random
import time
import matplotlib.pyplot as plt
import os

def greedy_place(chip:Canvas, module_list):
    for module_name in module_list:
        if chip.four_orientations:
            sites, angle_at = chip.get_oriented_sites(module_name)
            site = sites[random.randrange(len(sites))]
            angle = angle_at[site]
        else:
            sites = chip.get_greedy_sites(module_name)
            site = int(sites[random.randrange(len(sites))])
            angle = 0
        x, y = divmod(site, chip.grid)
        chip.place_module(module_name, x, y, angle)
    chip.overlap = np.maximum(0, chip.overlap - 1)
    chip.hpwl *= chip.ratio
    return chip

# def rand_place(chip:Canvas, module_list):
#     for i, module_name in enumerate(module_list):
#         overlap = chip.get_overlap(module_name)
#         min_indices = np.where(overlap == np.min(overlap))
#         idx = random.randint(0, len(min_indices[0])-1)
#         chip.place_module(module_name, min_indices[0][idx], min_indices[1][idx])
#     chip.overlap = np.maximum(0, chip.overlap - 1)
#     chip.hpwl *= chip.ratio
#     return chip

def place(chip:Canvas, module_list, position):
    for module_name in module_list:
        x = position[module_name]['x']
        y = position[module_name]['y']
        angle = position[module_name].get('angle', 0)
        chip.place_module(module_name, x, y, angle)
    return chip
import numpy as np
from plyfile import PlyData
import os
from os.path import join as osp

def convert_ply_to_obj(ply_filename, obj_filename):
    ply_data = PlyData.read(ply_filename)
    vertex = ply_data['vertex']

    x = vertex['x']
    y = vertex['y']
    z = vertex['z']

    # .obj 
    with open(obj_filename, 'w') as obj_file:
        # vertex wrtie
        for i in range(len(x)):
            obj_file.write(f'v {x[i]} {y[i]} {z[i]}\n')

        if 'face' in ply_data:
            for face in ply_data['face']:
                indices = face[0]
                obj_file.write(f'f {" ".join(str(idx + 1) for idx in indices)}\n')
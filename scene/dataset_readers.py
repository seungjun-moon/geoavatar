import os
from tqdm import tqdm
from PIL import Image
from typing import NamedTuple, Optional
from utils.graphics_utils import getWorld2View2, focal2fov
import numpy as np
import json
import logging
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud
from pytorch3d.io import load_objs_as_meshes
import pytorch3d

from scipy.spatial.transform import Slerp, Rotation

class CameraInfo(NamedTuple):
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    mask_path: str
    image_path: str
    image_name: str
    bg: np.array
    width: int
    height: int
    fid: float
    exp: np.array
    shape: np.array
    eyes: np.array
    eyelids: np.array
    jaw: np.array
    neck: np.array
    translation: np.array
    rotation: np.array
    static_offset: np.array
    v_teeth_upper_translation: np.array
    v_teeth_lower_translation: np.array
    viewpoint: int
    timestep: int
    depth: Optional[np.array] = None

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def load_K_Rt_from_P(filename, P=None):
    if P is None:
        lines = open(filename).read().splitlines()
        if len(lines) == 4:
            lines = lines[1:]
        lines = [[x[0], x[1], x[2], x[3]]
                 for x in (x.split(" ") for x in lines)]
        P = np.asarray(lines).astype(np.float32).squeeze()

    out = cv.decomposeProjectionMatrix(P)
    K = out[0]
    R = out[1]
    t = out[2]

    K = K / K[2, 2]

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.transpose()
    pose[:3, 3] = (t[:3] / t[3])[:, 0]

    return K, pose

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']

    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    # colors = np.vstack([vertices['red'], vertices['green'],
    #                     vertices['blue']]).T / 255.0
    colors = np.ones((vertices['x'].shape[0], 3)) * 0.5
    # normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    normals = np.ones(positions.shape) * 0.5
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
             ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readCamerasFromTransforms(path, file_name, is_eval, novel_view, view_selection, white_background):

    with open(os.path.join(path, file_name), 'r') as f:
        meta_json = json.load(f)

    h, w = meta_json['h'], meta_json['w']
    shape = np.array(meta_json['shape'])
    static_offset = np.array(meta_json['static_offset'])

    exps  = np.array(meta_json['exp'])
    eyess = np.array(meta_json['eyes'])
    eyelidss = np.array(meta_json['eyelids'])
    jaws = np.array(meta_json['jaw'])
    necks = np.array(meta_json['neck'])
    translations = np.array(meta_json['translation'])
    rotations = np.array(meta_json['rotation'])

    if 'v_teeth_upper_translation' in meta_json.keys() and 'v_teeth_lower_translation' in meta_json.keys():
        v_teeth_upper_translations = np.array(meta_json['v_teeth_upper_translation'])
        v_teeth_lower_translations = np.array(meta_json['v_teeth_lower_translation'])
    else:
        v_teeth_upper_translations = np.zeros((exps.shape[0], 3))
        v_teeth_lower_translations = np.zeros((exps.shape[0], 3))

    views = []
    for key in meta_json:
        if 'view' in key:
            views.append(key)

    if novel_view:
        views = [views[0]]
    
    cam_infos = []
    for view in views:

        test_frames = -1 #temporary
        # test_frames = -350
        frames = meta_json[view]['frames']
        total_frames = len(frames)

        view_path = os.path.join(path, view)

        if not is_eval:
            print(f'Loading train dataset from {view_path}...')
            frames = frames[0 : (total_frames + test_frames)]

        else:
            print(f'Loading test dataset from {view_path}...')
            frames = frames[test_frames:]

        timesteps = []
        for i in range(len(frames)):
            timesteps.append(frames[i]['timestep'])

        fx, fy, cx, cy = meta_json[view]['fx'], meta_json[view]['fy'], meta_json[view]['cx'], meta_json[view]['cy']
        fovx = focal2fov(fx, pixels=w)
        fovy = focal2fov(fy, h)
        bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

        for idx, frame in enumerate(tqdm(frames, desc="Loading data into memory in advance")):

            image_name = str(frame['timestep']).zfill(5)
            image_path = os.path.join(view_path, "images", str(image_name).zfill(5)+'.png')
            mask_path  = os.path.join(view_path, "masks",  str(image_name).zfill(5)+'.png')

            exist_transform_matrix = True
            # expression = np.array(frame['exp_ori']) 
            if novel_view:
                from utils.general_utils import iter_in_the_range

                deg = 30
                vec=np.array([0,0,1.0])
                rot_cycle=100
                rot = iter_in_the_range(idx, rot_cycle)

                tmp_pose=np.identity(4,dtype=np.float32)
                r1 = Rotation.from_euler('y', deg+(-deg*2)*(rot/rot_cycle), degrees=True)
                tmp_pose[:3,:3]=r1.as_matrix()
                trans=tmp_pose[:3,:3]@vec
                tmp_pose[0:3,3]=trans
                c2w = tmp_pose
            else:
                try:
                    c2w = np.array(frame['transform_matrix'])
                except:
                    exist_transform_matrix = False
                    R = np.array(frame['R']).transpose()
                    T = np.array(frame['t'])

            if exist_transform_matrix:
                c2w[:3, 1:3] *= -1
                w2c = np.linalg.inv(c2w)
                R = np.transpose(w2c[:3,:3])
                T = w2c[:3, 3]

            exp = exps[timesteps[idx]]
            eyes = eyess[timesteps[idx]]
            eyelids = eyelidss[timesteps[idx]]
            jaw = jaws[timesteps[idx]]
            neck = necks[timesteps[idx]]
            translation = translations[timesteps[idx]]
            rotation = rotations[timesteps[idx]]
            v_teeth_upper_translation = v_teeth_upper_translations[timesteps[idx]]
            v_teeth_lower_translation = v_teeth_lower_translations[timesteps[idx]]

            viewpoint = int(view[-3:])
            timestep = np.array(frame['timestep'])

            cam_infos.append(CameraInfo(R=R, T=T, FovX=fovx, FovY=fovy, image_path=image_path, bg=bg, mask_path=mask_path,
                                        image_name=image_name, width=w, height=h, fid=image_name, exp=exp, shape=shape,
                                        eyes=eyes, eyelids=eyelids, jaw=jaw, neck=neck, translation=translation, rotation=rotation, static_offset=static_offset,
                                        v_teeth_upper_translation=v_teeth_upper_translation, v_teeth_lower_translation=v_teeth_lower_translation,
                                        viewpoint=viewpoint, timestep=timestep))
    '''finish load all data'''
    return cam_infos

def readNerfSyntheticInfo(path, file_name, eval, novel_view, view_selection=[], white_background=False):

    print("Load NeRFBlendShape Train Dataset")
    train_cam_infos = readCamerasFromTransforms(path=path, file_name=file_name, is_eval=False, novel_view=novel_view, view_selection=view_selection, white_background=white_background)
    print("Load NeRFBlendShape Test Dataset")
    test_cam_infos = readCamerasFromTransforms(path=path, file_name=file_name, is_eval=True, novel_view=novel_view, view_selection=view_selection, white_background=white_background)

    nerf_normalization = getNerfppNorm(train_cam_infos)
    ply_path = ''

    scene_info = SceneInfo(point_cloud=None,
                           train_cameras=train_cam_infos, 
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization, 
                           ply_path=ply_path)

    return scene_info

sceneLoadTypeCallbacks = {"Blender":readNerfSyntheticInfo,}
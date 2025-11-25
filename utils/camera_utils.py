#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr

from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch, ArrayToTorch
from utils.graphics_utils import fov2focal
import json
import torch
import logging
from torchvision import transforms

def loadCam(args, id, cam_info, resolution_scale):
    orig_w, orig_h = cam_info.width, cam_info.height

    if args.resolution in [1, 2, 4, 8]:
        image_width, image_height = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution

        scale = float(global_down) * float(resolution_scale)
        image_width, image_height = (int(orig_w / scale), int(orig_h / scale))

    # resized_image_rgb = PILtoTorch(cam_info.image, resolution)

    # gt_image = resized_image_rgb[:3, ...]
    # loaded_mask = None

    # try:
    #     loaded_mask = cv2.cvtColor(cam_info.mask.astype(np.uint8), cv2.COLOR_BGR2RGB)
    #     transform = transforms.ToTensor()
    #     loaded_mask = transform(loaded_mask) * 255

    # except:
    #     logging.warning('Loaded mask not found!')
    #     if resized_image_rgb.shape[1] == 4:
    #         loaded_mask = resized_image_rgb[3:4, ...]

    # verts = torch.from_numpy(cam_info.verts)
    # faces = torch.from_numpy(cam_info.faces)

    exp = torch.from_numpy(cam_info.exp).unsqueeze(0).float()
    shape = torch.from_numpy(cam_info.shape).unsqueeze(0).float()
    eyes = torch.from_numpy(cam_info.eyes).unsqueeze(0).float()
    eyelids = torch.from_numpy(cam_info.eyelids).unsqueeze(0).float()
    jaw = torch.from_numpy(cam_info.jaw).unsqueeze(0).float()
    neck = torch.from_numpy(cam_info.neck).unsqueeze(0).float()
    translation = torch.from_numpy(cam_info.translation).unsqueeze(0).float()
    rotation = torch.from_numpy(cam_info.rotation).unsqueeze(0).float()
    static_offset = torch.from_numpy(cam_info.static_offset).unsqueeze(0).float()
    v_teeth_upper_translation = torch.from_numpy(cam_info.v_teeth_upper_translation).unsqueeze(0).float()
    v_teeth_lower_translation = torch.from_numpy(cam_info.v_teeth_lower_translation).unsqueeze(0).float()

    viewpoint = cam_info.viewpoint
    timestep = cam_info.timestep

    return Camera(R=cam_info.R, T=cam_info.T,
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY,
                  image_path=cam_info.image_path,
                  mask_path = cam_info.mask_path,
                  width=cam_info.width, height=cam_info.height,
                  exp=exp, shape=shape, eyes=eyes, eyelids=eyelids, jaw=jaw, neck=neck,
                  viewpoint=viewpoint, timestep = timestep,
                  translation = translation, rotation=rotation,
                  static_offset=static_offset,
                  v_teeth_upper_translation=v_teeth_upper_translation,
                  v_teeth_lower_translation=v_teeth_lower_translation,
                  image_name=cam_info.image_name,
                  bg=cam_info.bg,
                  data_device=args.data_device if not args.load2gpu_on_the_fly else 'cpu',
                  depth=cam_info.depth)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list


def camera_to_JSON(id, camera: Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0  

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id': id,
        'img_name': camera.image_name,
        'width': camera.width,
        'height': camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy': fov2focal(camera.FovY, camera.height),
        'fx': fov2focal(camera.FovX, camera.width)
    }
    return camera_entry


def camera_nerfies_from_JSON(path, scale):
    """Loads a JSON camera into memory."""
    with open(path, 'r') as fp:
        camera_json = json.load(fp)

    # Fix old camera JSON.
    if 'tangential' in camera_json:
        camera_json['tangential_distortion'] = camera_json['tangential']

    return dict(
        orientation=np.array(camera_json['orientation']),
        position=np.array(camera_json['position']),
        focal_length=camera_json['focal_length'] * scale,
        principal_point=np.array(camera_json['principal_point']) * scale,
        skew=camera_json['skew'],
        pixel_aspect_ratio=camera_json['pixel_aspect_ratio'],
        radial_distortion=np.array(camera_json['radial_distortion']),
        tangential_distortion=np.array(camera_json['tangential_distortion']),
        image_size=np.array((int(round(camera_json['image_size'][0] * scale)),
                             int(round(camera_json['image_size'][1] * scale)))),
    )

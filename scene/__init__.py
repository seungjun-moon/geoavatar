import os
import torch
import numpy as np
import random
import json
from PIL import Image
from typing import Union, List
from copy import deepcopy

from scene.cameras import Camera
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from scene.flame_gaussian_model import FlameGaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.general_utils import PILtoTorch

class CameraDataset(torch.utils.data.Dataset):
    def __init__(self, cameras: List[Camera], key_timesteps=[], exc_timesteps=[], views=[i for i in range(-1,20)], subset=[i for i in range(10000)], length=None):

        self.cameras_raw = cameras
        self.key_timesteps = key_timesteps
        self.exc_timesteps = exc_timesteps
        if views == []:
            views = [i for i in range(-1,20)]

        self.views = views
        self.max_timestep=0
        self.initialize_dataset(subset=subset, length=length)

    def initialize_dataset(self, subset=[i for i in range(10)], length=None):
        print("Total Input Frame Length : {}".format(len(self.cameras_raw)))
        idx = []

        for i, camera in enumerate(self.cameras_raw):
            if camera.timestep > self.max_timestep:
                self.max_timestep = camera.timestep

            if camera.viewpoint not in self.views or camera.timestep in self.exc_timesteps:
                continue
            else:
                idx.append(i)

        self.cameras = [self.cameras_raw[i] for i in idx]

        print("Frame Length After Data Processing : {}".format(len(self.cameras)))

    def initialize_flame_parameters(self):

        T = self.max_timestep+1

        exp = torch.zeros(self.cameras[0].exp.shape).repeat(T,1)
        eyes = torch.zeros(self.cameras[0].eyes.shape).repeat(T,1)
        eyelids = torch.zeros(self.cameras[0].eyelids.shape).repeat(T,1)
        jaw = torch.zeros(self.cameras[0].jaw.shape).repeat(T,1)
        neck = torch.zeros(self.cameras[0].neck.shape).repeat(T,1)
        translation = torch.zeros(self.cameras[0].translation.shape).repeat(T,1)
        rotation = torch.zeros(self.cameras[0].rotation.shape).repeat(T,1)

        v_teeth_upper_translation = torch.zeros(self.cameras[0].v_teeth_upper_translation.shape).repeat(T,1)
        v_teeth_lower_translation = torch.zeros(self.cameras[0].v_teeth_lower_translation.shape).repeat(T,1)

        for i, camera in enumerate(self.cameras_raw):
            exp[camera.timestep] = camera.exp
            eyes[camera.timestep] = camera.eyes
            eyelids[camera.timestep] = camera.eyelids
            jaw[camera.timestep] = camera.jaw
            neck[camera.timestep] = camera.neck
            translation[camera.timestep] = camera.translation
            rotation[camera.timestep] = camera.rotation

            # v_teeth_upper_translation[camera.timestep] = camera.v_teeth_upper_translation
            # v_teeth_lower_translation[camera.timestep] = camera.v_teeth_lower_translation

        # v_teeth_lower_translation = torch.Tensor([0,0.02,0]).repeat(T,1)

        flame_dict = {}
        flame_dict['exp']=exp
        flame_dict['eyes']=eyes
        flame_dict['eyelids']=eyelids
        flame_dict['jaw']=jaw
        flame_dict['neck']=neck
        flame_dict['translation']=translation
        flame_dict['rotation'] = rotation
        flame_dict['v_teeth_upper_translation'] = v_teeth_upper_translation
        flame_dict['v_teeth_lower_translation'] = v_teeth_lower_translation

        return flame_dict

    def __len__(self):
        return len(self.cameras)

    def __getitem__(self, idx):
        if isinstance(idx, int):
            # ---- from readCamerasFromTransforms() ----
            camera = deepcopy(self.cameras[idx])

            image = Image.open(camera.image_path)
            mask  = Image.open(camera.mask_path)
            # im_data = np.array(image.convert("RGBA")) # not working
            image = np.array(image)
            mask  = np.repeat(np.array(mask)[:,:,None], 3, axis=2) / 255.0       

            # norm_data = im_data / 255.0
            # arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + camera.bg * (1 - norm_data[:, :, 3:4])
            # image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            norm_data = image / 255.0
            arr = norm_data * mask + camera.bg * (1-mask)
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            resized_image_rgb = PILtoTorch(image, (camera.image_width, camera.image_height))
            image = resized_image_rgb[:3, ...]

            if resized_image_rgb.shape[1] == 4:
                gt_alpha_mask = resized_image_rgb[3:4, ...]
                image *= gt_alpha_mask
            
            camera.original_image = image.clamp(0.0, 1.0)
            camera.image_width = camera.original_image.shape[2]
            camera.image_height = camera.original_image.shape[1]

            data_dict = {
                'camera' : camera,
                'index' : idx
            }

            return data_dict
        elif isinstance(idx, slice):
            return CameraDataset(self.cameras[idx])
        else:
            raise TypeError("Invalid argument type")

    def timesteps(self):
        return self.max_timestep

class Scene:
    gaussians: GaussianModel

    def __init__(self, args: ModelParams, gaussians: Union[GaussianModel, FlameGaussianModel], flame_year=2023, novel_view=False, load_iteration=None, shuffle=True,
                 resolution_scales=[1.0], view_selection=[]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.view_selection = view_selection

        if load_iteration:
            if load_iteration == -1:
                # self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
                pass
            else:
                self.loaded_iter = load_iteration
                print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        
        if os.path.exists(os.path.join(args.source_path, "transforms.json")):
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, "transforms.json", args.eval, novel_view, view_selection, args.white_background)
            print('Successfully load {}'.format(os.path.join(args.source_path, "transforms.json")))
        else:
            print('Fail to load  {}'.format(os.path.join(args.source_path, "transforms.json")))
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file: 
                json.dump(json_cams, file, indent=2)

        self.cameras_extent = scene_info.nerf_normalization["radius"]
        for resolution_scale in resolution_scales:
            # Setting up a dataloader will reduce the memory footprint but slow it down slightly, if hardware limits, try it
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale,
                                                                            args)

            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale,
                                                                           args)


        # self.gaussians.create_from_pcd(pcd=None, spatial_lr_scale=self.cameras_extent)
        self.gaussians.create_from_mesh(spatial_lr_scale=self.cameras_extent, initialize = not args.eval)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return CameraDataset(self.train_cameras[scale], views=self.view_selection)

    def getTestCameras(self, scale=1.0):
        return CameraDataset(self.test_cameras[scale], views=self.view_selection)

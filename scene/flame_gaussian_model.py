from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .gaussian_model import GaussianModel
from utils.sh_utils import RGB2SH
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.graphics_utils import compute_face_orientation
from roma import rotmat_to_unitquat, quat_xyzw_to_wxyz

from submodules.vhap_optimizer.flame.FLAME import FLAME
from submodules.vhap_optimizer.configs.config import get_cfg_defaults

from pytorch3d.transforms import matrix_to_rotation_6d, rotation_6d_to_matrix, axis_angle_to_matrix, matrix_to_axis_angle
from pytorch3d.structures import Meshes

class FlameGaussianModel(GaussianModel):
    def __init__(self, sh_degree: int, flame_year: int, part_r=[], not_finetune_flame_params=False):
        super().__init__(sh_degree)

        self.FACTOR=4 # quatruple
        self.not_finetune_flame_params = not_finetune_flame_params

        config = get_cfg_defaults()
        config.flame_year = flame_year

        if config.flame_year==2023:
            config.flame_geom_path = config.flame_geom_path_2023
        elif config.flame_year==2020:
            config.flame_geom_path = config.flame_geom_path_2020

        self.flame_model = FLAME(config=config, rot6d=False).cuda()
        self.flame_param = None
        self.flame_param_orig = None

        # binding is initialized once the mesh topology is known
        if self.binding is None:
            self.binding = torch.arange(len(self.flame_model.faces)).repeat_interleave(self.FACTOR).cuda()
            self.binding_counter = (torch.ones(len(self.flame_model.faces), dtype=torch.long)*self.FACTOR).cuda()

        self.part_r = part_r

        self.set_laplacian()
        self.set_parts()

    def set_laplacian(self):
        flame_mesh = Meshes(self.flame_model.v_template.unsqueeze(0), self.flame_model.faces.unsqueeze(0))
        self.laplacian_matrix = flame_mesh.laplacian_packed()

    def set_parts(self):
        self.part = torch.ones(len(self.flame_model.faces) * self.FACTOR, dtype=torch.long).cuda()
        self.part_filter = torch.ones(len(self.flame_model.faces) * self.FACTOR, dtype=torch.bool).cuda() # 0(False) for rigid, 1(True) for flexible
        self.part *= 10 # default is 10 (others)
        

        self.part_dict = {
            'face': 9, # Since this stands for the last
            'forehead': 0,
            'nose': 1,
            'right_eyeball': 2,
            'left_eyeball': 2,
            'eye_region': 2,
            # 'teeth': 3,
            'lips': 4,
            'right_ear': 5,
            'left_ear': 5,
            'scalp': 6,
            'boundary': 7,
            'neck': 8,
            }

        self.num_parts = 10 + 1 # one for teeth

        try:
            flame_mask = np.load('/home/june1212/datasets/FLAME/flame/FLAME_face_masks.pkl', allow_pickle=True, encoding='latin1')

            for key in list(self.part_dict.keys()):
                factor_flame_mask = [x * self.FACTOR for x in flame_mask[key]]
                for i in range(self.FACTOR):
                    self.part[[x+i for x in factor_flame_mask]] = self.part_dict[key]

            self.part[9976*self.FACTOR:] = 3 # after 9976, we assume teeth faces
            for idx, part_idx in enumerate(self.part):
                if part_idx in self.part_r:
                    self.part_filter[idx] = False

            for i in range(self.num_parts):
                print(i, torch.sum(self.part==i).item())

        except FileNotFoundError:
            print('mask file is not found. Inference without part assignment.')

    def assign_standard_per_part(self):
        self.part_r = []
        self.part_f = []
        means = []
        for i in range(self.num_parts):
            indices = (self.part == i).nonzero(as_tuple=True)
            mean = abs(torch.mean(torch.norm(self._xyz[indices], dim=1)))
            means.append(mean)
            print("Mean of {}: {}".format(i, mean))
        t_part = sum(means)/len(means)

        for i in range(self.num_parts):
            if means[i] <= t_part:
                self.part_r.append(i)
            else:
                self.part_f.append(i)

        if 3 not in self.part_r:
            self.part_r.append(3)
        if 3 in self.part_f:
            self.part_f.remove(3)

        print("Rigid : {}".format(self.part_r))
        print("Flexible : {}".format(self.part_f))

    def load_flame_params(self, flame_param_dict):
        if self.flame_param is None:
            self.flame_param = flame_param_dict
            self.num_timesteps = flame_param_dict['exp'].shape[0]

            for k, v in self.flame_param.items():
                self.flame_param[k] = v.float().cuda()
            
            self.flame_param_orig = {k: v.clone() for k, v in self.flame_param.items()}
        else:
            self.flame_param = flame_param_dict
            self.num_timesteps = flame_param_dict['exp'].shape[0]

            for k, v in self.flame_param.items():
                self.flame_param[k] = v.float().cuda()
            
            self.flame_param_orig = {k: v.clone() for k, v in self.flame_param.items()}

    def init_xyz_on_mesh(self, v_init, faces, init_type='face', init=False):
        if init_type=='vertex':
            xyz_init = v_init.cuda()
        else:
            triangles = v_init[faces]
            self.face_center = triangles.mean(dim=-2).squeeze(0)

        if init:
            self.binding = torch.arange(len(self.flame_model.faces)).repeat_interleave(self.FACTOR).cuda()
            self.binding_counter = (torch.ones(len(self.flame_model.faces), dtype=torch.long)*self.FACTOR).cuda()
            self.faces = faces

        return self.face_center

    def create_from_mesh(self, spatial_lr_scale: float, initialize=True):
        self.spatial_lr_scale = spatial_lr_scale
        print('Create from Mesh Template')

        f = self.flame_model.faces.cuda()
        v = self.flame_model.v_template.cuda()

        fused_point_cloud = self.init_xyz_on_mesh(v,f, init_type='face', init=initialize).cuda()
        self.face_orien_mat, self.face_scaling = compute_face_orientation(v,f, return_scale=True, permute=False)
        self.face_orien_quat = quat_xyzw_to_wxyz(rotmat_to_unitquat(self.face_orien_mat))

        if initialize:
            num_pts = self.binding.shape[0]

            fused_point_cloud = torch.zeros((num_pts, 3)).float().cuda()
            fused_color = torch.tensor(np.random.random((num_pts, 3)) / 255.0).float().cuda()

            features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
            features[:, :3, 0 ] = fused_color
            features[:, 3:, 1:] = 0.0
            self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
            self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
            self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
            print("Number of points at initialization: ", self.get_xyz.shape[0])

            scales = torch.log(torch.ones((self.get_xyz.shape[0], 3), device="cuda"))
            rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
            rots[:, 0] = 1

            # opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
            opacities = inverse_sigmoid(0.99 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

            self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
            self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
            self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
            self._scaling = nn.Parameter(scales.requires_grad_(True))
            self._rotation = nn.Parameter(rots.requires_grad_(True))
            self._opacity = nn.Parameter(opacities.requires_grad_(True))
            self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def select_mesh_by_timestep(self, timestep, viewpoint, original=False, not_finetune_teeth_deform=False):
        self.timestep = timestep
        flame_param = self.flame_param_orig if original and self.flame_param_orig != None else self.flame_param

        # v_teeth_upper_translation = torch.clamp(flame_param['v_teeth_upper_translation'], min=-0.05, max=0.05)
        # v_teeth_lower_translation = torch.clamp(flame_param['v_teeth_lower_translation'], min=-0.05, max=0.05)

        # print(flame_param['v_teeth_lower_translation'][[timestep]])

        if not_finetune_teeth_deform:
            v_teeth_upper_translation = None
            v_teeth_lower_translation = None
        else:
            v_teeth_upper_translation = flame_param['v_teeth_upper_translation'][[timestep]].unsqueeze(0)
            v_teeth_lower_translation = flame_param['v_teeth_lower_translation'][[timestep]].unsqueeze(0)
        
        verts, verts_cano, _, _ = self.flame_model(
            cameras=torch.eye(3).cuda(),
            shape_params=flame_param['shape'].unsqueeze(0),
            rot_params=flame_param['rotation'][[timestep]].unsqueeze(0).cuda(),
            trans_params=flame_param['translation'][[timestep]].unsqueeze(0),
            expression_params=flame_param['exp'][[timestep]].unsqueeze(0),
            eye_pose_params=flame_param['eyes'][[timestep]].unsqueeze(0),
            jaw_pose_params=flame_param['jaw'][[timestep]].unsqueeze(0),
            eyelid_params=flame_param['eyelids'][[timestep]].unsqueeze(0),
            neck_pose_params=flame_param['neck'][[timestep]].unsqueeze(0),
            offset=flame_param['static_offset'].unsqueeze(0),
            v_teeth_upper_translation = v_teeth_upper_translation,
            v_teeth_lower_translation = v_teeth_lower_translation,
            return_verts_cano=True,
            pose6d=False
        )

        self.update_mesh_properties(verts, verts_cano)
    
    def update_mesh_properties(self, verts, verts_cano):
        faces = self.flame_model.faces
        triangles = verts[:, faces]

        # position
        self.face_center = triangles.mean(dim=-2).squeeze(0)

        # orientation and scale
        # self.face_orien_mat, self.face_scaling = compute_face_orientation(verts.squeeze(0), faces.squeeze(0), return_scale=True)
        self.face_orien_mat, self.face_scaling = compute_face_orientation(verts.squeeze(0), faces.squeeze(0), return_scale=True, permute=False)
        self.face_orien_quat = quat_xyzw_to_wxyz(rotmat_to_unitquat(self.face_orien_mat))  # roma

        # for mesh rendering
        self.verts = verts
        self.faces = faces

        # for mesh regularization
        self.verts_cano = verts_cano
        return verts[0], faces

    def reenact_with_flame_dict(self, flame_param):

        if len(self.flame_param['static_offset'].shape) == 3: #official
            offset = self.flame_param['static_offset']
        elif len(self.flame_param['static_offset'].shape) == 2: #moon
            offset = self.flame_param['static_offset'].unsqueeze(0)
        else:
            print(self.flame_param['static_offset'].shape)

        try:
            neck = flame_param['neck'].unsqueeze(0)
        except:
            neck = None

        try:
            rotation = flame_param['rotation'].unsqueeze(0)
        except:
            rotation = None

        try:
            translation = flame_param['translation'].unsqueeze(0)
        except:
            translation = None

        v_teeth_upper_translation = flame_param['v_teeth_upper_translation'].unsqueeze(0)
        v_teeth_lower_translation = flame_param['v_teeth_lower_translation'].unsqueeze(0)

        verts, verts_cano, _, _ = self.flame_model(
            cameras=torch.eye(3).cuda(),
            shape_params=self.flame_param['shape'].unsqueeze(0),
            trans_params=translation,
            expression_params=flame_param['exp'].unsqueeze(0),
            eye_pose_params=flame_param['eyes'].unsqueeze(0),
            jaw_pose_params=flame_param['jaw'].unsqueeze(0),
            eyelid_params=flame_param['eyelids'].unsqueeze(0),
            neck_pose_params=neck,
            rot_params=rotation,
            offset=offset,
            v_teeth_upper_translation = v_teeth_upper_translation,
            v_teeth_lower_translation = v_teeth_lower_translation,
            return_verts_cano=True,
            pose6d=False
        )

        verts, faces = self.update_mesh_properties(verts, verts_cano)
        return verts, faces

    def update_mesh_by_param_dict_6d(self, flame_param):
        if 'shape' in flame_param:
            shape = flame_param['shape']
        else:
            shape = self.flame_param['shape']

        if 'static_offset' in flame_param:
            static_offset = flame_param['static_offset']
        else:
            static_offset = self.flame_param['static_offset']

        
        flame_param['_rotation'] = axis_angle_to_matrix(flame_param['rotation']).cuda()
        flame_param['_jaw'] = axis_angle_to_matrix(flame_param['jaw']).cuda()
        flame_param['_neck'] = axis_angle_to_matrix(flame_param['neck']).cuda()
        eyes_l = matrix_to_rotation_6d(axis_angle_to_matrix(flame_param['eyes'][:,:3])).cuda()
        eyes_r = matrix_to_rotation_6d(axis_angle_to_matrix(flame_param['eyes'][:,3:])).cuda()
        flame_param['_eyes'] = torch.cat((eyes_l, eyes_r), dim=1)
        
        jaw  = matrix_to_rotation_6d((rotation_6d_to_matrix(self.flame_param['jaw'][0])  @ flame_param['_jaw']))
        neck = matrix_to_rotation_6d((rotation_6d_to_matrix(self.flame_param['neck'][0]) @ flame_param['_neck']))
        
        verts, verts_cano, _, _ = self.flame_model(
            cameras=torch.eye(3).cuda(),
            shape_params=self.flame_param['shape'].unsqueeze(0),
            expression_params=self.flame_param['exp'][0].unsqueeze(0) + flame_param['exp'].cuda(),
            rot_params=self.flame_param['rotation'][0].unsqueeze(0).cuda(),
            neck_pose_params=neck,
            jaw_pose_params=jaw,
            eye_pose_params=flame_param['_eyes'].cuda(),
            trans_params=self.flame_param['translation'][0].unsqueeze(0).cuda(),
            return_verts_cano=True,
            offset = self.flame_param['static_offset'].unsqueeze(0),
            pose6d=False
        )
        
        self.update_mesh_properties(verts, verts_cano)


    def update_mesh_by_param_dict(self, flame_param):
        if 'shape' in flame_param:
            shape = flame_param['shape']
        else:
            shape = self.flame_param['shape']

        if 'static_offset' in flame_param:
            static_offset = flame_param['static_offset']
        else:
            static_offset = self.flame_param['static_offset']

        
        flame_param['_rotation'] = axis_angle_to_matrix(flame_param['rotation']).cuda()
        flame_param['_jaw'] = axis_angle_to_matrix(flame_param['jaw']).cuda()
        flame_param['_neck'] = axis_angle_to_matrix(flame_param['neck']).cuda()
        eyes_l = axis_angle_to_matrix(flame_param['eyes'][:,:3]).cuda()
        eyes_r = axis_angle_to_matrix(flame_param['eyes'][:,3:]).cuda()
        
        jaw  = matrix_to_axis_angle((axis_angle_to_matrix(self.flame_param['jaw'][0])  @ flame_param['_jaw']))
        neck = matrix_to_axis_angle((axis_angle_to_matrix(self.flame_param['neck'][0]) @ flame_param['_neck']))

        eyes_l = matrix_to_axis_angle((axis_angle_to_matrix(self.flame_param['eyes'][0,:3]) @ eyes_l))
        eyes_r = matrix_to_axis_angle((axis_angle_to_matrix(self.flame_param['eyes'][0,3:]) @ eyes_r))
        
        print(self.flame_param['eyes'][:,:3].shape, eyes_l.shape)

        eyes = torch.cat((eyes_l, eyes_r), dim=1)
        
        
        print(jaw.shape, neck.shape, eyes.shape)

        verts, verts_cano, _, _ = self.flame_model(
            cameras=torch.eye(3).cuda(),
            shape_params=self.flame_param['shape'].unsqueeze(0),
            expression_params=self.flame_param['exp'][0].unsqueeze(0) + flame_param['exp'].cuda(),
            rot_params=self.flame_param['rotation'][0].unsqueeze(0).cuda(),
            neck_pose_params=neck,
            jaw_pose_params=jaw,
            eye_pose_params=eyes,
            trans_params=self.flame_param['translation'][0].unsqueeze(0).cuda(),
            return_verts_cano=True,
            offset = self.flame_param['static_offset'].unsqueeze(0),
            pose6d=False
        )
        
        self.update_mesh_properties(verts, verts_cano)
    
    def compute_dynamic_offset_loss(self):
        # loss_dynamic = (self.flame_param['dynamic_offset'][[self.timestep]] - self.flame_param_orig['dynamic_offset'][[self.timestep]]).norm(dim=-1)
        loss_dynamic = self.flame_param['dynamic_offset'][[self.timestep]].norm(dim=-1)
        return loss_dynamic.mean()
    
    def compute_laplacian_loss(self):
        # offset = self.flame_param['static_offset'] + self.flame_param['dynamic_offset'][[self.timestep]]
        offset = self.flame_param['static_offset']
        verts_wo_offset = (self.verts_cano - offset).detach()
        verts_w_offset = verts_wo_offset + offset

        L = self.laplacian_matrix[None, ...].detach()  # (1, V, V)
        lap_wo = L.bmm(verts_wo_offset).detach()
        lap_w = L.bmm(verts_w_offset)
        diff = (lap_wo - lap_w) ** 2
        diff = diff.sum(dim=-1, keepdim=True)
        return diff.mean()
    
    def training_setup(self, training_args, optimize_shape=False):
        super().training_setup(training_args)

        if self.not_finetune_flame_params:
            print('FREEZE FLAME PARAMETERS! Do you mean it?')
            return

        if optimize_shape:
            # shape
            self.flame_param['shape'].requires_grad = True
            param_shape = {'params': [self.flame_param['shape']], 'lr': 1e-5, "name": "shape"}
            self.optimizer.add_param_group(param_shape)
            print('Optimize FLAME shape.')

        # pose
        self.flame_param['neck'].requires_grad = True
        self.flame_param['jaw'].requires_grad = True
        # self.flame_param['eyes'].requires_grad = True
        params = [
            self.flame_param['neck'],
            self.flame_param['jaw'],
            # self.flame_param['eyes']
        ]
        param_pose = {'params': params, 'lr': training_args.flame_pose_lr, "name": "pose"}
        self.optimizer.add_param_group(param_pose)

        # eyes
        self.flame_param['eyes'].requires_grad = True
        param_eyes = {'params': [self.flame_param['eyes']], 'lr': training_args.flame_pose_lr * 10, "name": "eyes"}
        self.optimizer.add_param_group(param_eyes)

        # eyelids
        self.flame_param['eyelids'].requires_grad = True
        param_eyelids = {'params': [self.flame_param['eyelids']], 'lr': training_args.flame_pose_lr, "name": "eyelids"}
        self.optimizer.add_param_group(param_eyelids)

        # translation
        self.flame_param['translation'].requires_grad = True
        param_trans = {'params': [self.flame_param['translation']], 'lr': training_args.flame_trans_lr, "name": "trans"}
        self.optimizer.add_param_group(param_trans)

        self.flame_param['rotation'].requires_grad = True
        param_rot = {'params': [self.flame_param['rotation']], 'lr': training_args.flame_pose_lr, "name": "rot"}
        self.optimizer.add_param_group(param_rot)
        
        # expression
        self.flame_param['exp'].requires_grad = True
        param_expr = {'params': [self.flame_param['exp']], 'lr': training_args.flame_expr_lr, "name": "exp"}
        self.optimizer.add_param_group(param_expr)

        #teeth_translation
        self.flame_param['v_teeth_upper_translation'].requires_grad = True
        param_trans_upper_teeth = {'params': [self.flame_param['v_teeth_upper_translation']], 'lr': training_args.flame_trans_lr*10, "name": "trans_upper_teeth"}
        self.optimizer.add_param_group(param_trans_upper_teeth)

        self.flame_param['v_teeth_lower_translation'].requires_grad = True
        param_trans_lower_teeth = {'params': [self.flame_param['v_teeth_lower_translation']], 'lr': training_args.flame_trans_lr*10, "name": "trans_lower_teeth"}
        self.optimizer.add_param_group(param_trans_lower_teeth)

    def save_ply(self, path, iteration):
        super().save_ply(path)

        npz_path = Path(path).parent / "flame_param_{}.npz".format(str(iteration).zfill(6))
        flame_param = {k: v.cpu().numpy() for k, v in self.flame_param.items()}
        # flame_param['v_teeth_upper_translation'] = self.v_teeth_upper_translation.detach().cpu().numpy()
        # flame_param['v_teeth_lower_translation'] = self.v_teeth_lower_translation.detach().cpu().numpy()

        np.savez(str(npz_path), **flame_param)

    def load_ply(self, path, iteration, **kwargs):
        super().load_ply(path)
        
        try:
            npz_path = Path(path).parent / "flame_param_{}.npz".format(str(iteration).zfill(6))
            flame_param = np.load(str(npz_path))
        except:
            npz_path = Path(path).parent / "flame_param.npz"
            flame_param = np.load(str(npz_path))
        flame_param = {k: torch.from_numpy(v).cuda() for k, v in flame_param.items()}

        self.flame_param = flame_param
        try:
            self.num_timesteps = self.flame_param['exp'].shape[0]  # required by viewers
        except: # When load from the original Gaussians
            self.num_timesteps = self.flame_param['expr'].shape[0]  # required by viewers
        
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        # if 'motion_path' in kwargs and kwargs['motion_path'] is not None:
        #     motion_path = Path(kwargs['motion_path'])
        #     flame_param = np.load(str(motion_path))
        #     flame_param = {k: torch.from_numpy(v).cuda() for k, v in flame_param.items() if v.dtype == np.float32}

        #     self.flame_param['translation'] = flame_param['translation']
        #     # self.flame_param['rotation'] = flame_param['rotation']
        #     self.flame_param['neck'] = flame_param['neck']
        #     self.flame_param['jaw'] = flame_param['jaw']
        #     self.flame_param['eyes'] = flame_param['eyes']
        #     self.flame_param['eyelids'] = flame_param['eyelids']
        #     self.flame_param['exp'] = flame_param['exp']
        #     self.num_timesteps = self.flame_param['exp'].shape[0]  # required by viewers
        
        # if 'disable_fid' in kwargs and len(kwargs['disable_fid']) > 0:
        #     mask = (self.binding[:, None] != kwargs['disable_fid'][None, :]).all(-1)

        #     self.binding = self.binding[mask]
        #     self._xyz = self._xyz[mask]
        #     self._features_dc = self._features_dc[mask]
        #     self._features_rest = self._features_rest[mask]
        #     self._scaling = self._scaling[mask]
        #     self._rotation = self._rotation[mask]
        #     self._opacity = self._opacity[mask]

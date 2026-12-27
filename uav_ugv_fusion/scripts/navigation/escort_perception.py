"""Existing full-point DINO heads and pretrained RoMa, adapted to live frames."""
from pathlib import Path
import json
import time
import numpy as np
from PIL import Image
import run_fullpoint_semantics as full
import run_resampled_full_pipeline as base
from uav_ugv_fusion.geometry import transform_points
from uav_ugv_fusion.spatial_inputs import native_geometry
from uav_ugv_fusion.lidar_projection import ue_body_world_ned, depth_residuals
from uav_ugv_fusion.recording import snapshot_camera, sha256_file
from uav_ugv_fusion.metric_registration import visible_native, correspondences, estimate_one


def read_native_rgb(folder,name,camera):
    raw=folder/(name+'_rgb.bgra8')
    if raw.exists():
        data=raw.read_bytes();size=(camera['width'],camera['height'])
        if len(data)!=size[0]*size[1]*4:raise ValueError('Incomplete native BGRA8 RGB')
        return Image.frombytes('RGBA',size,data,'raw','BGRA').convert('RGB')
    with Image.open(folder/(name+'_rgb.png')) as image:return image.convert('RGB')


class Perception:
    def __init__(self, config, registration_config, resident=False, cooperative=True, fast_inputs=False, registration_runtime=None, geometry_only=False):
        import torch
        runtime = dict(registration_runtime or dict(mode='precise', backend='native'))
        use_roma = cooperative and runtime.get('mode') != 'semantic_cloud'
        if use_roma:
            from romav2 import RoMaV2
            from uav_ugv_fusion.roma_memory import install_chunked_correlation
            install_chunked_correlation(32)
        self.torch = torch
        self.cfg = config
        self.resident=resident;self.fast_inputs=fast_inputs
        self.health_config = {}; self.rgb_gain = 1.
        self.sem = base.load(config['semantic_config'])
        base.initialize(self.sem)
        self.geometry_only=geometry_only
        self.offnet = None
        if config.get('perception_backend', {}).get('mode') == 'offnet':
            if cooperative or geometry_only:
                raise ValueError('OFF-Net baseline requires the independent ground-only arm')
            from uav_ugv_fusion.offnet_perception import OffNet
            self.offnet = OffNet(config['perception_backend'])
            self.heads = {}; self.dino = self.roma = None
            self.registration = registration_config; self.registration_runtime = runtime
            self._semantic_cuda = True; self._roma_cuda = False
            return
        if geometry_only:
            if cooperative:raise ValueError('Geometry baseline is ground-only')
            self.heads={};self.dino=self.roma=None
            self.registration=registration_config;self.registration_runtime=runtime
            self._semantic_cuda=True;self._roma_cuda=False
            return
        semantic_root = Path(config.get('semantic_layer_root', config['semantic_root']))
        self.heads = {s: full.model(self.sem, semantic_root, 'full', s) for s in (['ugv', 'uav'] if cooperative else ['ugv'])}
        self.dino = torch.hub.load(self.sem['dino_repo'], 'dinov3_vitb16', source='local', pretrained=False).cuda().eval().requires_grad_(False)
        assert sha256_file(self.sem['dino_weights']) == self.sem['dino_sha256']
        self.dino.load_state_dict(torch.load(self.sem['dino_weights'], map_location='cpu', weights_only=True), strict=True)
        self.dino.cpu()
        for head in self.heads.values(): head.cpu()
        torch.cuda.empty_cache()
        self.roma = RoMaV2() if use_roma else None
        if self.roma is not None:self.roma.apply_setting('precise');self.roma.cpu()
        torch.cuda.empty_cache()
        self.registration = registration_config
        self.registration_runtime = runtime
        self._semantic_cuda=False;self._roma_cuda=False

    def active_files(self):
        """Bind logical roles to the files used by this model instance."""
        import inspect
        from uav_ugv_fusion.models import pillar_semantic
        files = {}
        if self.cfg.get('ground_sensor_model'):
            from uav_ugv_fusion.ground_sensor_visibility import limit_ground_returns
            files['ground_sensor_visibility'] = inspect.getfile(limit_ground_returns)
        if self.registration_runtime.get('planar_heading'):
            from uav_ugv_fusion.planar_registration import register_planar_scan
            files['planar_registration'] = inspect.getfile(register_planar_scan)
        if self.offnet is not None:
            files['offnet_weights'] = self.offnet.cfg['weights']
            files['offnet_adapter'] = inspect.getfile(type(self.offnet))
        if self.heads:
            root = Path(self.cfg.get('semantic_layer_root', self.cfg['semantic_root']))
            files['semantic_features'] = full.__file__
            files['semantic_model'] = pillar_semantic.__file__
            files['semantic_encoder_weights'] = self.sem['dino_weights']
            for source in self.heads:
                files[source + '_semantic_head'] = full.checkpoint(self.sem, root, 'full', source)
        if self.roma is not None:
            files['registration_model'] = inspect.getfile(type(self.roma))
            files['registration_solver'] = inspect.getfile(estimate_one)
            files['registration_weights'] = Path(self.torch.hub.get_dir())/'checkpoints'/'romav2.0.1.pt'
        elif self.registration_runtime.get('surface_rotation'):
            from uav_ugv_fusion import surface_rotation
            files['registration_solver'] = surface_rotation.__file__
            files['gicp_backend'] = surface_rotation.small_gicp.__file__
        elif 'uav' in self.heads and self.registration_runtime.get('mode') == 'semantic_cloud':
            from uav_ugv_fusion import semantic_registration
            files['registration_solver'] = semantic_registration.__file__
        return {role: str(Path(path).resolve()) for role, path in files.items()}

    def configure_registration(self, runtime):
        """Configure before starting workers; only the receiver calls register."""
        import importlib, sys
        runtime = dict(runtime)
        if runtime.get('mode') == 'semantic_cloud':
            from uav_ugv_fusion.semantic_registration import DEFAULTS
            if runtime.get('surface_rotation') and (not runtime.get('relative_position_yaw') or runtime.get('planar_heading')):
                raise ValueError('Surface rotation requires a 3D scan and a relative position measurement')
            extra = set(runtime.get('cloud', {})) - set(DEFAULTS)
            if extra: raise ValueError('Unknown semantic cloud settings: '+str(sorted(extra)))
            self.registration_runtime = runtime
            return
        if runtime.get('mode','precise') not in ('precise','guarded_turbo','sparse_precise'):
            raise ValueError('Unsupported registration runtime mode')
        backend = runtime.get('backend','native')
        high_resolution = runtime.get('high_resolution', 1280)
        if type(high_resolution) is not int or high_resolution < 800 or high_resolution > 1280 or high_resolution % 16:
            raise ValueError('High-resolution refinement must be a multiple of 16 in [800,1280]')
        if runtime.get('mode', 'precise') != 'precise' and high_resolution != 1280:
            raise ValueError('Fallback modes require the original 1280 refinement')
        module = importlib.import_module('romav2.local_correlation')
        if backend == 'fused':
            path = runtime.get('fused_path')
            if not path: raise ValueError('Explicit fused correlation dependency required')
            if path not in sys.path: sys.path.insert(0,path)
            module.local_corr = importlib.import_module('local_corr')
        elif backend == 'native': module.local_corr = None
        else: raise ValueError('Unsupported correlation backend')
        from uav_ugv_fusion.roma_execution import configure_execution
        if self.roma is not None:
            configure_execution(self.roma,
                descriptor_prefix=runtime.get('descriptor_prefix', False),
                channels_last=runtime.get('channels_last', False),
                compile_hidden=runtime.get('compile_hidden', False))
        self.registration_runtime = runtime

    def warm_registration(self):
        """Compile fixed inference shapes while startup hover holds the UAV."""
        if self.roma is None or not self.registration_runtime.get('compile_hidden'):
            return None
        tick = time.perf_counter()
        self.roma.cuda(); self._roma_cuda = True
        image = Image.new('RGB', (1504, 960))
        # Two full forwards cover cold compilation and a completed warm pass.
        elapsed = []
        for _ in range(2):
            start = time.perf_counter()
            self._registration_warp(image, image, 'precise')
            elapsed.append((time.perf_counter()-start)*1000)
        return dict(total_ms=(time.perf_counter()-tick)*1000, forward_ms=elapsed,
                    input='synthetic black 1504x960 RGB; no registration/map write',
                    runtime=self.registration_runtime)

    def _registration_warp(self, ground_rgb, aerial_rgb, setting):
        self.roma.apply_setting(setting)
        if setting == 'precise':
            self.roma.H_hr = self.roma.W_hr = self.registration_runtime.get('high_resolution', 1280)
        # Keep the original cycle-consistency check even in the fast mode.
        self.roma.bidirectional = True
        torch = self.torch
        caller = torch.cuda.current_stream()
        # fused_local_corr 0.3.211 launches its kernels on the default stream.
        # Keep its tensor creation, kernels and CPU reads on that same stream.
        # Model copies may have been queued on the receiver's caller stream.
        work = (torch.cuda.default_stream(caller.device)
                if self.registration_runtime.get('backend') == 'fused' else caller)
        if work != caller:
            work.wait_stream(caller)
        with torch.cuda.stream(work), torch.inference_mode():
            pred = self.roma.match(ground_rgb, aerial_rgb)
            # Only completed CPU arrays leave this scope; no unsynchronized GPU
            # result or allocator lifetime crosses back into the caller stream.
            return {k:pred[k].float().cpu().numpy() for k in
                    ['warp_AB','warp_BA','overlap_AB','overlap_BA']}

    def predict(self, observations, snapshot, origins, folder, register=True, on_ground=None, sources=('ugv','uav'), prepare_registration=True, *, defer_aerial_cloud=False):
        torch = self.torch
        cameras = {c['name']: c for c in snapshot['request']['cameras']}
        output, times = {}, {}
        if not self._semantic_cuda:
            self.dino.cuda()
            for head in self.heads.values(): head.cuda()
            self._semantic_cuda=True
        for source, name in [('ugv', 'Husky1'), ('uav', 'Drone1')]:
            if source not in sources:continue
            tick = time.perf_counter()
            body = np.asarray(cameras[name]['vehicle_position_cm'])/100*[1, 1, -1]
            sensor_model = self.cfg.get('ground_sensor_model') if source == 'ugv' else None
            if sensor_model == 'front_depth_planar_v1':
                from uav_ugv_fusion.ground_sensor_visibility import limit_ground_returns, verify_model_rays
                limit_ground_returns(observations[name])
            elif sensor_model not in (None, 'camera_visible_lidar'):
                raise ValueError(f'Unknown ground sensor model {sensor_model!r}')
            g = native_geometry(observations[name], cameras[name], origins[name], body, width=752, height=480)
            if sensor_model == 'front_depth_planar_v1':
                verify_model_rays(g, observations[name]['ground_sensor_response'], observations[name]['lidar_acquisition']['channels'])
            elif sensor_model == 'camera_visible_lidar':
                from uav_ugv_fusion.ground_sensor_visibility import camera_visible_returns
                g = camera_visible_returns(g, observations[name])
            times[source+'_native_geometry_ms']=(time.perf_counter()-tick)*1000
            rgb_tick=time.perf_counter()
            tc, k = snapshot_camera(cameras[name]); tb = ue_body_world_ned(cameras[name])
            full_rgb=read_native_rgb(folder,name,cameras[name])
            if self.rgb_gain != 1.:
                full_rgb = Image.fromarray(np.clip(np.asarray(full_rgb).astype(float)*self.rgb_gain,0,255).astype(np.uint8))
            from uav_ugv_fusion.observation_health import image_health
            health = image_health(full_rgb, self.health_config)
            rgb = np.asarray(full_rgb.resize((752, 480), Image.Resampling.BILINEAR))
            times[source+'_rgb_decode_resize_ms']=(time.perf_counter()-rgb_tick)*1000
            a = {key: g[key] for key in ['points_sensor_m','uv','rgb_visible','geometric_quality','ray_index']}
            a['statistics'] = np.empty((len(a['ray_index']), 0), np.float32)
            layered = getattr(self.heads.get(source), 'kind', None) == 'layered_pillar'
            if layered:
                from uav_ugv_fusion.models.layered_pillar import layer_coordinates
                own_body = transform_points(g['points_camera'], np.linalg.inv(tb) @ tc)
                a['layer_points'] = layer_coordinates(own_body, tb[:3, :3].T @ np.array([0., 0., 1.]))
            if len(g['ray_index']) and self.fast_inputs and self.offnet is None and not layered:
                from uav_ugv_fusion.models.pillar_semantic import pillar_inputs
                grouping_start=time.perf_counter()
                a['_pillar_grouping']=pillar_inputs(a['points_sensor_m'],packed=True)
                times[source+'_pillar_grouping_ms']=(time.perf_counter()-grouping_start)*1000
            times[source+'_native_prepare_ms'] = (time.perf_counter()-tick)*1000
            tick = time.perf_counter()
            rgbt = torch.as_tensor(rgb.transpose(2, 0, 1).copy(), device='cuda').float()[None]/255
            mean = rgbt.new_tensor([.485,.456,.406])[None,:,None,None]
            std = rgbt.new_tensor([.229,.224,.225])[None,:,None,None]
            if not len(g['ray_index']):
                probability = np.empty((0, 24), np.float32)
                patch = tokens = None
            elif self.offnet is not None:
                probability, external_timing, _ = self.offnet.predict(full_rgb, g['points_camera'], k)
                times.update({source+'_offnet_'+key: value for key, value in external_timing.items()})
                patch = tokens = None
            elif self.geometry_only or (self.health_config.get('skip_degraded_model') and not health['healthy']):
                probability=np.full((len(g['ray_index']),24),1/24.,np.float32)
                patch=tokens=None
            else:
                with torch.inference_mode():
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        tokens = self.dino.forward_features((rgbt-mean)/std)['x_norm_patchtokens']
                    patch = tokens.float().transpose(1, 2).reshape(1, 768, 30, 47)
                    head = self.heads[source]
                    args = full.frame_args(a, patch, model=head, rgb_projection=head.rgb)
                    probability = head.forward_projected(*args).softmax(1).cpu().numpy()
                    del args
            # probability.cpu() above already waits for this stream only.
            # A device-wide fence would make UGV wait for concurrent RoMa.
            times[source+'_semantic_ms'] = (time.perf_counter()-tick)*1000
            registration_tick=time.perf_counter()
            if self.registration_runtime.get('fixed_camera_mount'):
                from uav_ugv_fusion.registration_observation import calibrated_camera_in_body
                mount = calibrated_camera_in_body(cameras[name])
            else:
                mount = np.linalg.inv(tb) @ tc
            local_body = transform_points(g['points_camera'], mount)
            if self.registration_runtime.get('mode') == 'semantic_cloud':
                from uav_ugv_fusion.semantic_registration import prepare_cloud
                defer_ground = source == 'ugv' and not prepare_registration and self.registration_runtime.get('defer_ground_cloud')
                if defer_ground or (source == 'uav' and defer_aerial_cloud):
                    reg, counts = None, dict(native_points=len(local_body), deferred=True)
                else:
                    reg = prepare_cloud(local_body, probability, tb[:3,:3].T@np.array([0.,0.,1.]),
                                        self.registration_runtime.get('cloud'))
                    counts = dict(native_points=len(local_body), cloud_points=len(reg['cloud_xyz']))
            else:
                reg, counts = (visible_native(g['points_camera'], g['ray_index'], g['chunk_index'],
                                        np.zeros(len(g['ray_index'])), k, np.array([1504, 960]), self.registration)
                           if prepare_registration else (None, None))
            output[source] = dict(geometry=g, probability=probability, body_pose=tb, camera_pose=tc,
                camera_in_body=mount, gravity_body=tb[:3,:3].T@np.array([0.,0.,1.]),
                body=local_body,
                world=transform_points(g['points_camera'], tc), reg=reg, reg_counts=counts, k=k,decoded_rgb=full_rgb, image_health=health)
            if source == 'ugv' and self.registration_runtime.get('planar_heading'):
                response = observations[name]['ground_sensor_response']
                channels = observations[name]['lidar_acquisition']['channels']
                output[source]['planar_body'] = local_body[g['ray_index'] % channels == response['beam']]
            if getattr(self,'fusion_context_enabled',False):
                from uav_ugv_fusion.evidence_fusion import observation_context
                output[source]['fusion_context']=observation_context(local_body,g['rgb_visible'])
            if getattr(self, 'navigation_evidence_enabled', False):
                from uav_ugv_fusion.navigation_evidence import native_ray_groups
                output[source]['ray_groups'] = native_ray_groups(observations[name], g, origins[name])
            times[source+'_registration_inputs_ms']=(time.perf_counter()-registration_tick)*1000
            if source == 'ugv' and on_ground is not None:
                # Publish local navigation before starting the independent UAV
                # inference. The callback owns no model tensors or GT labels.
                callback_start = time.perf_counter()
                times.update(on_ground(output[source]))
                times['ground_publish_callback_ms'] = (time.perf_counter()-callback_start)*1000
        tick = time.perf_counter()
        # UE shares the 16 GB GPU. Keep only the active perception network there.
        del probability, patch, tokens, rgbt, mean, std
        if not self.resident and not self.geometry_only and self.offnet is None:
            self.dino.cpu()
            for head in self.heads.values(): head.cpu()
            torch.cuda.empty_cache()
            self._semantic_cuda=False
        if not register:
            times['network_transfer_ms'] = (time.perf_counter()-tick)*1000
            return output, dict(accepted=False, rejection_reasons=['not_requested']), times
        rec, registration_times = self.register(output['ugv'], output['uav'], output['ugv']['decoded_rgb'], output['uav']['decoded_rgb'])
        times.update(registration_times)
        return output, rec, times

    def register(self, g, u, ground_rgb=None, aerial_rgb=None, *, translation_prior=None):
        """Receiver-side RoMa; u may be a decoded message with body calibration."""
        if self.registration_runtime.get('mode') == 'semantic_cloud':
            if translation_prior is not None and self.registration_runtime.get('surface_rotation'):
                from uav_ugv_fusion.surface_rotation import register_surface_rotation
                return register_surface_rotation(g['body'], g['gravity_body'], u['body'],
                                                 u['reg']['cloud_gravity'], *translation_prior)
            from uav_ugv_fusion.semantic_registration import prepare_cloud, register_semantic_clouds
            tick = time.perf_counter()
            pack = g.get('reg')
            if pack is None and translation_prior is None:
                # Use this task's bound local observation, never a newer frame.
                pack = prepare_cloud(g['body'], g['probability'],
                    g['gravity_body'], self.registration_runtime.get('cloud'))
            preparation = 1000*(time.perf_counter()-tick)
            if translation_prior is None:
                record, timing = register_semantic_clouds(pack, u['reg'], self.registration_runtime.get('cloud'))
            else:
                from uav_ugv_fusion.partial_registration import register_partial_clouds, prepare_partial_pair
                measurement, bound = translation_prior
                pack, air_pack, partial_cfg = prepare_partial_pair(g, u, measurement, bound,
                                                                   self.registration_runtime.get('cloud'))
                preparation = 1000*(time.perf_counter()-tick)
                record, timing = register_partial_clouds(pack, air_pack, measurement, bound, partial_cfg)
            timing['ground_registration_prepare_ms'] = preparation
            return record, timing
        torch = self.torch
        times = {}
        tick = time.perf_counter()
        if g.get('reg') is None:
            geometry=g['geometry']
            g['reg'],g['reg_counts']=visible_native(geometry['points_camera'],geometry['ray_index'],geometry['chunk_index'],
                np.zeros(len(geometry['ray_index'])),g['k'],np.array([1504,960]),self.registration)
        times['ground_registration_prepare_ms']=(time.perf_counter()-tick)*1000
        tick = time.perf_counter()
        if not self._roma_cuda:
            self.roma.cuda();self._roma_cuda=True
        times['network_transfer_ms'] = (time.perf_counter()-tick)*1000
        tick = time.perf_counter()
        mode = self.registration_runtime.get('mode','precise')
        warp = self._registration_warp(ground_rgb, aerial_rgb, 'turbo' if mode=='guarded_turbo' else 'precise')
        times['roma_rgb_ms'] = (time.perf_counter()-tick)*1000
        tick = time.perf_counter()
        if mode in ('guarded_turbo','sparse_precise'):
            from uav_ugv_fusion.metric_registration import sparse_validated_fit
            rec, counts = sparse_validated_fit(g['reg'], u['reg'], warp, self.registration,
                budget=self.registration_runtime.get('source_budget',1024))
        else:
            matches, counts = correspondences(g['reg'], u['reg'], warp, 'AB', self.registration)
            rec, _ = estimate_one(matches, u['k'], 'rigid_ransac', self.registration)
        times['native_correspondence_fit_ms'] = (time.perf_counter()-tick)*1000
        if mode=='guarded_turbo' and not rec['accepted']:
            fast_record=rec
            tick=time.perf_counter()
            # The quality reference remains native precise, regardless of the
            # fast path's optional fused backend. Only this worker owns RoMa.
            import importlib
            module=importlib.import_module('romav2.local_correlation');backend=module.local_corr
            try:
                module.local_corr=None
                warp=self._registration_warp(ground_rgb,aerial_rgb,'precise')
            finally:module.local_corr=backend
            times['roma_fallback_ms']=(time.perf_counter()-tick)*1000
            tick=time.perf_counter()
            matches,counts=correspondences(g['reg'],u['reg'],warp,'AB',self.registration)
            rec,_=estimate_one(matches,u['k'],'rigid_ransac',self.registration)
            times['fallback_correspondence_fit_ms']=(time.perf_counter()-tick)*1000
            rec['fast_attempt']=fast_record;rec['precise_fallback']=True
        else:rec['precise_fallback']=False
        if 'candidate_t_target_source' in rec:
            from uav_ugv_fusion.registration_observation import camera_in_body
            tcg = camera_in_body(g)
            tcu = camera_in_body(u)
            rec['candidate_t_ugv_body_uav_body'] = (tcg@np.linalg.inv(np.asarray(rec['candidate_t_target_source']))@np.linalg.inv(tcu)).tolist()
        rec['support'] = counts
        times['registration_compute_ms']=sum(times[k] for k in
            ['roma_rgb_ms','native_correspondence_fit_ms','roma_fallback_ms','fallback_correspondence_fit_ms'] if k in times)
        rec['execution_site']='ground_receiver';rec['runtime_mode']=mode
        rec['correlation_stream_policy']=('default_guarded' if self.registration_runtime.get('backend')=='fused' else 'caller')
        del warp
        if not self.resident:self.roma.cpu(); torch.cuda.empty_cache();self._roma_cuda=False
        return rec, times


def score_labels(outputs, label_folder):
    """Explicit post-prediction projection. Never called by a planner/model."""
    result = {}
    for source, name in [('ugv', 'Husky1'), ('uav', 'Drone1')]:
        y = label_folder[name] if isinstance(label_folder,dict) else base.read(label_folder/(name+'.npz'))
        a = outputs[source]
        d = depth_residuals(a['geometry']['points_camera'], a['k'], y['depth_planar_m'])
        uv = np.rint(np.nan_to_num(d['uv'], nan=-1e9)).astype(int)
        labels = np.zeros(len(uv), np.uint8)
        idx = np.flatnonzero(d['matched_mask'])
        native = np.where(y['valid_mask'], y['semantic_class'], 0)
        labels[idx] = native[uv[idx, 1], uv[idx, 0]]
        result[source] = labels
    return result


def decode_evaluation_arrays(folder):
    """Same accepted decoder and gates, without temporary NPZ serialization."""
    from uav_ugv_fusion.render_labels import decode_snapshot, decode_basecolor_ids, validate_manifest, read_depth
    manifest=json.loads((folder/'snapshot.json').read_text());validate_manifest(manifest)
    arrays,metrics={},{}
    for c in manifest['request']['cameras']:
        name,h,w=c['name'],c['height'],c['width']
        raw=np.fromfile(folder/(name+'_semantic.rgba32f'),dtype='<f4').reshape(h,w,4)
        depth=read_depth(folder,name,'depth',h,w,manifest)
        label_depth=read_depth(folder,name,'label_depth',h,w,manifest)
        raw=decode_basecolor_ids(raw,label_depth,stride=4 if 'stride4' in manifest['encoding'] else 1)
        checks=[read_depth(folder,name,kind+'_depth',h,w,manifest) for kind in ['repeat','restored']]
        arrays[name],metrics[name]=decode_snapshot(raw,depth,manifest['sources'],manifest['request']['rules'],c['fov'],checks)
    return arrays,dict(accepted=all(m['near_gate_passed'] for m in metrics.values()),frames=metrics)

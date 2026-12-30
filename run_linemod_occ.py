# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from Utils import *
import json,uuid,joblib,os,sys
import scipy.spatial as spatial
from multiprocessing import Pool
import multiprocessing
from functools import partial
from itertools import repeat
import itertools
from datareader import *
from estimater import *
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/mycpp/build')
import yaml



def get_mask(reader, i_frame, ob_id, detect_type):
  if detect_type=='box':
    mask = reader.get_mask(i_frame, ob_id)
    H,W = mask.shape[:2]
    vs,us = np.where(mask>0)
    umin = us.min()
    umax = us.max()
    vmin = vs.min()
    vmax = vs.max()
    valid = np.zeros((H,W), dtype=bool)
    valid[vmin:vmax,umin:umax] = 1
  elif detect_type=='mask':
    mask = reader.get_mask(i_frame, ob_id)
    if mask is None:
      return None
    valid = mask>0
  elif detect_type=='detected':
    mask = cv2.imread(reader.color_files[i_frame].replace('rgb','mask_cosypose'), -1)
    valid = mask==ob_id
  else:
    raise RuntimeError
  return valid



def run_pose_estimation_worker(reader, i_frames, est:FoundationPose=None, debug=0, ob_id=None, device='cuda:0', writer=None):
  torch.cuda.set_device(device)
  est.to_device(device)
  est.glctx = dr.RasterizeCudaContext(device=device)

  result = NestDict()

  for i, i_frame in enumerate(i_frames):
    logging.info(f"{i}/{len(i_frames)}, i_frame:{i_frame}, ob_id:{ob_id}")
    video_id = reader.get_video_id()
    id_str = reader.id_strs[i_frame]
    if writer is not None:
      frame_id = int(id_str)
      cached = writer.cached_pose(ob_id, frame_id)
      if cached is not None:
        writer.record(ob_id, frame_id, "success")
        result[video_id][id_str][ob_id] = cached
        continue
    color = reader.get_color(i_frame)
    depth = reader.get_depth(i_frame)
    H,W = color.shape[:2]

    debug_dir =est.debug_dir

    ob_mask = get_mask(reader, i_frame, ob_id, detect_type=detect_type)
    if ob_mask is None:
      logging.info("ob_mask not found, skip")
      if writer is not None:
        writer.record(ob_id, frame_id, "mask_missing")
      result[video_id][id_str][ob_id] = np.eye(4)
      continue

    est.gt_pose = reader.get_gt_pose(i_frame, ob_id)

    trace_args = {}
    if writer is not None:
      trace_args = dict(trajectory={}, iteration=writer.num_iters)
    try:
      pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=ob_mask, ob_id=ob_id, **trace_args)
    except Exception:
      if writer is not None:
        writer.record(ob_id, frame_id, "inference_error")
      raise
    if writer is not None:
      trajectory = trace_args["trajectory"]
      if "pose_history" in trajectory:
        writer.save(reader, ob_id, frame_id, ob_mask, est, trajectory, pose)
      else:
        writer.record(ob_id, frame_id, "invalid_depth" if ob_mask.any() else "mask_empty")
    logging.info(f"pose:\n{pose}")

    if debug>=3:
      m = est.mesh_ori.copy()
      tmp = m.copy()
      tmp.apply_transform(pose)
      tmp.export(f'{debug_dir}/model_tf.obj')

    result[video_id][id_str][ob_id] = pose

  return result


def run_pose_estimation(ablation=None):
  wp.force_load(device='cuda')
  reader_tmp = LinemodOcclusionReader(f'{opt.linemod_occ_dir}/lmo_test_all/test/000002')

  debug = opt.debug
  use_reconstructed_mesh = opt.use_reconstructed_mesh
  debug_dir = opt.debug_dir

  res = NestDict()
  glctx = dr.RasterizeCudaContext()
  mesh_tmp = trimesh.primitives.Box(extents=np.ones((3)), transform=np.eye(4)).to_mesh()
  est = FoundationPose(model_pts=mesh_tmp.vertices.copy(), model_normals=mesh_tmp.vertex_normals.copy(), symmetry_tfs=None, mesh=mesh_tmp, scorer=None, refiner=None, glctx=glctx, debug_dir=debug_dir, debug=debug)

  # Select image indices once so every object uses exactly the same frames.
  total = len(reader_tmp.color_files)
  frame_indices = range(total)
  if 0 < opt.num_frames < total:
    frame_indices = np.linspace(0, total - 1, opt.num_frames, dtype=int).tolist()
  if ablation is not None:
    from pose_selection.lmo import run_ablation
    return run_ablation(reader_tmp, frame_indices, est, ablation, opt.eval_models)

  writer = None
  if opt.save_trajectory:
    from lmo_trajectory import LmoTrajectoryWriter
    writer = LmoTrajectoryWriter(opt.trajectory_dir, reader_tmp, frame_indices, est,
                                 detect_type, use_reconstructed_mesh)

  for ob_id in reader_tmp.ob_ids:
    ob_id = int(ob_id)
    if use_reconstructed_mesh:
      mesh = reader_tmp.get_reconstructed_mesh(ob_id, ref_view_dir=opt.ref_view_dir)
    else:
      mesh = reader_tmp.get_gt_mesh(ob_id)
    symmetry_tfs = reader_tmp.symmetry_tfs[ob_id]

    args = []

    video_dir = f'{opt.linemod_occ_dir}/lmo_test_all/test/000002'
    reader = LinemodOcclusionReader(video_dir)
    video_id = reader.get_video_id()
    est.reset_object(model_pts=mesh.vertices.copy(), model_normals=mesh.vertex_normals.copy(), symmetry_tfs=symmetry_tfs, mesh=mesh)

    for i in frame_indices:
      args.append((reader, [i], est, debug, ob_id, "cuda:0"))

    outs = []
    for arg in args:
      out = run_pose_estimation_worker(*arg, writer=writer)
      outs.append(out)

    for out in outs:
      for video_id in out:
        for id_str in out[video_id]:
          for ob_id in out[video_id][id_str]:
            res[video_id][id_str][ob_id] = out[video_id][id_str][ob_id]

  # Keep sampled results separate from an existing full evaluation.
  result_dir = writer.root if writer is not None else opt.debug_dir
  with open(f'{result_dir}/linemod_occ_res.yml','w') as ff:
    yaml.safe_dump(make_yaml_dumpable(res), ff)


if __name__=='__main__':
  parser = argparse.ArgumentParser()
  code_dir = os.path.dirname(os.path.realpath(__file__))
  parser.add_argument('--linemod_occ_dir', type=str, default="/mnt/9a72c439-d0a7-45e8-8d20-d7a235d02763/DATASET/LINEMOD", help="linemod occ root dir")
  parser.add_argument('--use_reconstructed_mesh', type=int, default=0)
  parser.add_argument('--ref_view_dir', type=str, default="/mnt/9a72c439-d0a7-45e8-8d20-d7a235d02763/DATASET/YCB_Video/bowen_addon/ref_views_16")
  parser.add_argument('--debug', type=int, default=0)
  parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug')
  parser.add_argument('--config', help='First-round ablation YAML. Defaults to param/lmo.yaml with --experiment')
  parser.add_argument('--experiment', help='all or one group in the YAML, e.g. soft_16')
  parser.add_argument('--output_dir', help='Override the ablation results root')
  parser.add_argument('--eval_models', help='Optional BOP models_eval directory or lmo_models.zip')
  parser.add_argument('--save_trajectory', type=int, choices=(0, 1), nargs='?', const=1, default=0,
                      help='Save one candidate trajectory NPZ per valid frame/object pair')
  parser.add_argument('--trajectory_dir', default=f'{code_dir}/pose_trajectory_lmo',
                      help='Output directory for one trajectory run')
  parser.add_argument('--num_frames', type=int, default=None,
                      help='Number of evenly spaced images across the scene (-1: all, default: 5 with trajectory capture, otherwise all)')
  opt = parser.parse_args()
  ablation = None
  if opt.config or opt.experiment:
    if opt.save_trajectory or opt.use_reconstructed_mesh:
      parser.error('The LM-O ablation uses CAD meshes and does not capture trajectories')
    from pose_selection.config import load_config
    try:
      ablation = load_config(opt.config or f'{code_dir}/param/lmo.yaml',
                             opt.experiment or 'all', opt.num_frames, opt.output_dir)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
      parser.error(f'Invalid ablation configuration: {exc}')
    opt.num_frames = ablation['num_frames']
    if not BOP_DIR:
      parser.error('Set BOP_DIR to the directory containing lm_models/models/')
  elif opt.output_dir or opt.eval_models:
    parser.error('--output_dir and --eval_models require --experiment or --config')
  if opt.num_frames is None:
    opt.num_frames = 5 if opt.save_trajectory else -1
  if opt.num_frames == 0 or opt.num_frames < -1:
    parser.error('--num_frames must be positive or -1 for all images')
  set_seed(0)

  detect_type = 'mask'   # mask / box / detected

  run_pose_estimation(ablation)

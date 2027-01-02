# LM-O、YCBV、T-LESS 和 IC-BIN 第一轮候选筛选实验

## YCBV、T-LESS、IC-BIN

三个入口复用下方的六组筛选配置和统计方式。分别读取 `param/ycbv.yaml`、
`param/tless.yaml` 和 `param/icbin.yaml`。不传 `--experiment` 和 `--config`
时仍运行各数据集的原始推理流程。消融实验使用 CAD、GT 可见掩码和逐帧内参。

在服务器工程根目录运行，先把 BOP_DIR 设为实际数据集父目录。

```bash
export BOP_DIR=/path/to/bop_datasets
python run_ycb_video.py --ycbv_dir "$BOP_DIR/ycbv" --experiment all --num_frames 5
python run_tless.py --tless_dir "$BOP_DIR/tless" --experiment all --num_frames 5
python run_icbin.py --icbin_dir "$BOP_DIR/icbin" --experiment all --num_frames 5
```

| 数据集 | 图像目录 | CAD 目录（含 models_info.json） | 每组输出 |
|---|---|---|---|
| YCBV | test | ycbv_models/models 或 models | ycbv_res.yml |
| T-LESS | test_primesense | models_cad | tless_res.yml |
| IC-BIN | test | models | icbin_res.yml |

场景目录要包含 rgb、depth、mask_visib、scene_camera.json 和 scene_gt.json。
按场景号和帧号排序后跨场景等间隔抽帧，默认整个数据集共 5 张。
`--num_frames -1` 使用所有图像，`--experiment soft_16` 只运行对应单组。
YCBV 保留原入口 1.5 米深度上限。连续旋转对称物体以对称轴夹角计算
最小等效旋转距离，筛选及软抑制共用该定义。

结果在 `experiment_results/<数据集>/<时间戳>/`，可用 `--output_dir` 改变时间戳目录的父目录。
`config.yaml` 记录每个场景的实际帧号。`instances.csv` 的 gt_id 对应场景标注中的实例下标。
同一帧同一物体的多个实例按可见掩码面积降序分别保存，单实例为 4×4 矩阵，多实例为矩阵列表。
转换时按顺序分配 1、1/2、1/3 等排序分数，仅用于区分同类实例的优先级。
本地 coverage_pct 和 top1_pct 使用 ADD(-S) < 0.1D，有离散或连续对称标注的模型使用 ADD-S。
正式 AR 由 BOP Toolkit 计算。抽帧调试结果不宜作为完整测试集 AR。

以下示例转换同一批次的全部分组，并按官方目标清单评估。将 RUN 改为实际时间戳目录。

```bash
DS=tless  # ycbv / tless / icbin
RUN="experiment_results/$DS/实际时间戳"
python convert2csv.py -i "$RUN" --output-dir "$RUN/csv"
python zxf_utils/scripts/evaluate_bop.py --dataset "$DS" --dataset-dir "$BOP_DIR/$DS" -i "$RUN/csv" -o "$RUN/bop"
```

评估需要对应数据集的 models_eval、test_targets_bop19.json、场景深度与标注（含 scene_gt_info.json）。
可在评估环境单独执行，详见 `zxf_utils/scripts/evaluate_bop.md`。

## LM-O

在 Linux 服务器的工程根目录使用原有 FoundationPose 环境、权重和已编译的 mycpp。
沿用原工程的 BOP_DIR 设置。以下示例假定工程下有 bop_datasets/lm_models/models
以及 bop_datasets/lmo/lmo_test_all/test/000002。数据放在其他位置时修改这两个路径。

```bash
export BOP_DIR="$PWD/bop_datasets"
LMO="$BOP_DIR/lmo"
python run_linemod_occ.py --linemod_occ_dir "$LMO" --experiment all --num_frames 5
```

## 实验配置

默认读取 param/lmo.yaml。只传 --config 时运行该文件中的全部组。
不传 --experiment 和 --config 时走原有的 LM-O 入口。
不在消融实验中使用 --save_trajectory 或 --use_reconstructed_mesh。

| --experiment | 首轮筛选 | 后续四轮及 ScoreNet 的输入数量 |
|---|---|---:|
| delta_r_32 | ΔR 降序 | 32 |
| delta_r_16 | ΔR 降序 | 16 |
| delta_r_8 | ΔR 降序 | 8 |
| soft_32 | ΔR 加位姿软抑制 | 32 |
| soft_16 | ΔR 加位姿软抑制 | 16 |
| soft_8 | ΔR 加位姿软抑制 | 8 |
| all | 按同一份图像列表依次运行全部组 | 各组独立执行完整推理 |

```bash
# 单组，200 张图
python run_linemod_occ.py --linemod_occ_dir "$LMO" --experiment soft_16 --num_frames 200

# 全部六组，1000 张图
python run_linemod_occ.py --linemod_occ_dir "$LMO" --experiment all --num_frames 1000

# 完整场景，自定义配置及输出根目录
python run_linemod_occ.py --linemod_occ_dir "$LMO" --config param/lmo.yaml --experiment all --num_frames -1 --output_dir experiment_results
```

使用 --num_frames 覆盖 YAML 的 num_frames，默认 5，正数表示从整个场景等间隔抽取图像。
initial_candidates 默认 63，按原始候选编号等间隔取整，复用离线分析的采样方式。
keep_after_iteration 的列表长度为总轮数。本轮实验只在首轮更新后筛选一次，
后续数量必须保持不变。比如 [16,16,16,16,16] 对应 Refiner 输入 [63,16,16,16,16]。
三个 K 都直接从 63 个候选中选取。

soft_pose 在 63 个候选内按对称感知的 ΔR 排名，优先数值大的候选。
第一名直接保留，后续按基础分减去与已选集合的最大相似度惩罚逐个选取。
strength 为抑制强度 λ，sigma_rotation_deg 是更新后旋转距离的尺度（度），
sigma_translation_ratio 是平移更新向量距离的尺度（物体直径的倍数）。
默认 0.5、45、0.2。为比较不同 K，默认三组使用同一套参数。

## 结果

每次运行在输出根目录新建时间戳目录，不保存完整轨迹，不复用以前的结果。主要文件如下。

- 每组的 `<实验名>/linemod_occ_res.yml` 保存最终位姿，层级为场景、帧号字符串、物体编号，位姿为原 CAD 到相机的 4×4 矩阵，平移单位为米。可单独交给原来的评价流程。
- config.yaml 记录实际参数、帧号列表、初始候选编号、模型及评价网格来源。
- instances.csv 包含状态、候选原始编号、ScoreNet 最佳编号和最终位姿。仅处理场景 GT 中存在的物体。缺失或空掩码在 YML 中写单位矩阵，无效深度保留原有回退位姿。CSV 中这些状态不计入有效实例统计。
- summary.csv 为各组汇总，per_object.csv 按物体统计。coverage_pct 为至少一个最终候选正确的百分比，top1_pct 为 ScoreNet 选出的最终位姿正确的百分比。使用 GT 可见掩码和 ADD(-S) < 0.1D，eggbox、glue 使用从估计点到真值点的 ADD-S。
- mean_ms 为同步后的 register 平均耗时，含首轮筛选和 ScoreNet，不含读取图像、评价和写文件。peak_allocated_mib 为 PyTorch 峰值已分配显存。每组前 warmup_instances 个有效实例仅排除在计时及显存统计外。比较速度时使用默认 --debug 0。

如需与旧离线分析使用同一套评价顶点，可额外传入
`--eval_models /实际路径/lmo_models.zip` 或 `--eval_models /实际路径/models_eval`。
未指定时优先使用 $BOP_DIR/lm_models/models_eval，若不存在则使用推理 CAD 顶点。
最终以服务器上的统一评估流程为准。

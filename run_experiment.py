"""
run_experiment.py - 实验主入口

用法示例：
  # 主要实验：三数据集合并(1144+419+100=1663)后的 Grouped CV（仅保留 cv_env：留出环境）
  python run_experiment.py --traits BW --models gxetransnet --cv_mode env --cv_folds 5 --chunk_size 43512 --objective pcc

  # 合并同名环境键（如 1144:AY_18 与 100:AY_18）并按 env_key 分组留出（更严格的环境泛化设置）
  python run_experiment.py --traits BW --models gxetransnet --cv_mode env --env_group_by env --merge_envs_by_key

  # 仅运行特定性状 / 模型
  python run_experiment.py --traits SI FL BW --models gxetransnet deepgxe geformer

  # 使用GPU
  python run_experiment.py --device cuda --traits BW --models gxetransnet --cv_mode env
"""
import argparse
import torch
from pathlib import Path

from data_loader import TRAITS
from evaluate import run_grouped_cv_experiment

def parse_args():
    p = argparse.ArgumentParser(description='G×E 表型预测实验')
    p.add_argument('--traits', nargs='+', default=None,
                   help='要运行的性状列表，默认=419和100共有性状')
    p.add_argument('--models', nargs='+', default=['gxetransnet'],
                   choices=['gxetransnet', 'deepgxe', 'geformer'],
                   help='深度学习模型类型（gxetransnet为主模型）')
    p.add_argument('--device', default='auto',
                   help='cpu / cuda / auto（自动检测）')
    p.add_argument('--skip_baselines', action='store_true',
                   help='跳过基线模型（GBLUP/GxEBLUP/RF）')
    p.add_argument('--baselines_only', action='store_true',
                   help='仅运行基线模型（GBLUP/GxEBLUP/RF），不运行深度模型。Grouped CV 模式下可用于快速对比基线。')
    p.add_argument('--finetune_epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--batch_size_finetune', type=int, default=64)
    p.add_argument('--lr_other', type=float, default=5e-4,
                   help='微调学习率（全量分块训练建议从 1e-5~1e-4 尝试）')
    p.add_argument('--lr_geno', type=float, default=None,
                   help='微调时 geno_enc 的学习率（默认=lr_other*0.1；通常建议比lr_other小一个数量级以增强泛化稳定性）')
    p.add_argument('--weight_decay', type=float, default=0.0,
                   help='AdamW 权重衰减（建议 1e-4~1e-2 之间尝试）')
    p.add_argument('--weight_decay_geno', type=float, default=None,
                   help='geno_enc 的权重衰减（默认与weight_decay相同；可设为0以保护预训练表示）')
    p.add_argument('--freeze_geno_epochs', type=int, default=0,
                   help='前N个epoch冻结 geno_enc（常用于保护预训练表示，避免微调破坏泛化）')
    p.add_argument('--objective', default='additive',
                   choices=['additive', 'mse', 'pcc', 'pcc_global'],
                   help='深度模型训练目标：additive=分块加和目标(默认)；mse=标准MSE回归；pcc=环境内PCC(与按环境评估一致)；pcc_global=全局PCC(跨环境混合batch，更稳定)')
    p.add_argument('--env_dropout', type=float, default=0.0,
                   help='训练时随机将部分样本的环境特征置零（0~0.95），用于抑制“只学环境均值、忽略基因型”的塌陷')
    p.add_argument('--aux_1144_weight', type=float, default=0.0,
                   help='微调阶段加入1144辅助监督（只用于增强基因型表示，不并入实验一训练集）；0表示关闭，建议从0.05~0.2尝试')
    p.add_argument('--aux_1144_max_chunks', type=int, default=1,
                   help='1144辅助监督每轮最多使用前K个基因型chunk（用于控制耗时与稳定性）')
    p.add_argument('--env_feat_method', default='stats',
                   choices=['stats', 'mean', 'flatten'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--chunk_size', type=int, default=2000, 
                   help='每批处理的SNP数量，默认为2000，可根据GPU内存调整')
    p.add_argument('--debug_max_chunks', type=int, default=None,
                   help='调试用：每轮最多使用前K个基因型chunk（显著加速，但精度会下降）')
    p.add_argument('--debug_max_chunks_predict', type=int, default=None,
                   help='调试用：预测时最多使用前K个基因型chunk（显著加速，但精度会下降）')
    p.add_argument('--residual_gxeblup', action='store_true',
                   help='对 gxetransnet 启用残差学习：预测 = GxEBLUP + GxETransNet(残差)')
    p.add_argument('--use_memmap', action='store_true',
                   help='显式启用memmap缓存（默认已启用；可用 --no_memmap 关闭）')
    p.add_argument('--no_memmap', action='store_true',
                   help='禁用memmap缓存，强制走txt流式读取')
    p.add_argument('--build_memmap', action='store_true',
                   help='强制重建memmap缓存（会生成/覆盖 cache/*.npy 文件）')
    p.add_argument('--cv_mode', default='env',
                   choices=['env'],
                   help='三数据集合并后的 Grouped CV 模式：仅保留 env（留出环境）')
    p.add_argument('--cv_folds', type=int, default=5,
                   help='Grouped CV 的折数')
    p.add_argument('--env_group_by', default='dataset_env',
                   choices=['dataset_env', 'env'],
                   help='Grouped CV 的 env 模式分组方式：dataset_env=按“数据集:环境”分组；env=按“环境键(如AY_18)”分组（会把1144:AY_18与100:AY_18视为同一环境一起留出）')
    p.add_argument('--merge_envs_by_key', action='store_true',
                   help='仅在 Grouped CV 下生效：把不同数据集里同名环境(如AY_18)合并成同一条环境行，使该环境的 n_valid 覆盖所有拥有该环境表型的群体；需要配合 --env_group_by env')
    p.add_argument('--run_shap', action='store_true',
                   help='在 Grouped CV 训练后额外输出 SHAP 可解释性分析结果（默认仅在指定 fold 上做一次）')
    p.add_argument('--shap_fold', type=int, default=0,
                   help='在哪一折上运行 SHAP（默认=0，只做一次，避免每折都非常耗时）')
    p.add_argument('--shap_n_background', type=int, default=50,
                   help='SHAP 背景样本数（越大越稳定但越慢）')
    p.add_argument('--shap_n_explain', type=int, default=100,
                   help='SHAP 解释样本数（越大越稳定但越慢）')
    p.add_argument('--shap_top_k', type=int, default=100,
                   help='输出前K个重要 SNP（按 mean |SHAP| 排序）')
    p.add_argument('--shap_chunk_id', type=int, default=0,
                   help='流式训练模型下解释哪个基因型块（chunk_id=0 表示第一个块；对应 chunk_size 个SNP）')
    return p.parse_args()


def main():
    args = parse_args()

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        # 检查指定的设备是否可用
        if args.device == 'cuda' and not torch.cuda.is_available():
            print('警告: CUDA不可用，自动切换到CPU')
            device = 'cpu'
        else:
            device = args.device
    print(f'使用设备: {device}')

    common_traits = sorted(set(TRAITS['419']) & set(TRAITS['100']))
    traits = args.traits if args.traits else common_traits
    print(f'运行性状: {traits}')
    print(f'运行模型: {args.models}')
    use_memmap = args.use_memmap or (not args.no_memmap)
    finetune_kwargs = dict(
        n_epochs=args.finetune_epochs,
        batch_size=args.batch_size_finetune,
        patience=args.patience + 5,
        seed=args.seed,
        use_memmap=use_memmap,
        build_memmap_if_missing=(args.build_memmap or use_memmap),
        residual_gxeblup=args.residual_gxeblup,
        debug_max_chunks=args.debug_max_chunks,
        debug_max_chunks_predict=(args.debug_max_chunks_predict if args.debug_max_chunks_predict is not None else args.debug_max_chunks),
        lr_other=args.lr_other,
        lr_geno=args.lr_geno,
        weight_decay=args.weight_decay,
        weight_decay_geno=args.weight_decay_geno,
        freeze_geno_epochs=args.freeze_geno_epochs,
        objective=args.objective,
        env_dropout=args.env_dropout,
        aux_1144_weight=args.aux_1144_weight,
        aux_1144_max_chunks=args.aux_1144_max_chunks,
        run_shap=bool(args.run_shap),
        shap_fold=int(args.shap_fold),
        shap_n_background=int(args.shap_n_background),
        shap_n_explain=int(args.shap_n_explain),
        shap_top_k=int(args.shap_top_k),
        shap_chunk_id=int(args.shap_chunk_id),
    )

    cv_mode = str(args.cv_mode).lower().strip()
    if cv_mode != 'env':
        raise ValueError(f'当前代码仅保留 cv_env（留出环境）实验，cv_mode 只能为 env，当前={cv_mode}')

    for trait in traits:
        print(f'\n{"#"*60}')
        print(f'# 性状: {trait}')
        print(f'{"#"*60}')

        if bool(args.baselines_only):
            print(f'\n>>> Grouped CV | {trait} | baselines_only | mode={args.cv_mode}')
            try:
                run_grouped_cv_experiment(
                    trait,
                    cv_mode=args.cv_mode,
                    datasets='1144+419+100',
                    n_splits=int(args.cv_folds),
                    model_type=str(args.models[0]) if args.models else 'gxetransnet',
                    device=device,
                    env_feat_method=args.env_feat_method,
                    finetune_kwargs=finetune_kwargs,
                    chunk_size=args.chunk_size,
                    run_baselines=True,
                    env_group_by=args.env_group_by,
                    merge_envs_by_key=bool(args.merge_envs_by_key),
                    run_deep=False,
                )
            except Exception as e:
                print(f'[错误] Grouped CV {trait}/baselines_only: {e}')
                import traceback; traceback.print_exc()
            continue

        for model_type in args.models:
            print(f'\n>>> Grouped CV | {trait} | {model_type} | mode={args.cv_mode}')
            try:
                run_grouped_cv_experiment(
                    trait,
                    cv_mode=args.cv_mode,
                    datasets='1144+419+100',
                    n_splits=int(args.cv_folds),
                    model_type=model_type,
                    device=device,
                    env_feat_method=args.env_feat_method,
                    finetune_kwargs=finetune_kwargs,
                    chunk_size=args.chunk_size,
                    run_baselines=not args.skip_baselines,
                    env_group_by=args.env_group_by,
                    merge_envs_by_key=bool(args.merge_envs_by_key),
                    run_deep=True,
                )
            except Exception as e:
                print(f'[错误] Grouped CV {trait}/{model_type}: {e}')
                import traceback; traceback.print_exc()

    print('\n全部实验完成！')
    print(f'结果目录: {Path("results").absolute()}')


if __name__ == '__main__':
    main()

"""
run_experiment.py - 实验主入口

三数据集合并(1144+419+100=1663)后的 Grouped CV（留出环境）。
以下三项（cv_mode=env、env_group_by=env、merge_envs_by_key=True）与评估指标 PCC 已固化为默认行为，
无需再在命令行传入。

用法示例：
  # 主模型（可配合 --models 运行对比模型 deepgxe/geformer）
  python run_experiment.py --traits BW --models gxetransnet --chunk_size 43512 --finetune_epochs 30 --batch_size_finetune 64 --env_dropout 0.1 --skip_baselines

  # 可解释性分析（SHAP）
  python run_experiment.py --traits FL --models gxetransnet --chunk_size 43512 --finetune_epochs 30 --batch_size_finetune 64 --env_dropout 0.1 --skip_baselines --run_shap --shap_fold 0 --shap_n_background 50 --shap_n_explain 100 --shap_top_k 100 --shap_chunk_id 0

  # 仅基线模型（GBLUP/GxEBLUP）
  python run_experiment.py --traits BW --models gxetransnet --baselines_only
"""
import argparse
import torch
from pathlib import Path

from data_loader import TRAITS
from evaluate import run_grouped_cv_experiment

# 固定实验设置（不再作为命令行参数）
CV_MODE = 'env'
ENV_GROUP_BY = 'env'
MERGE_ENVS_BY_KEY = True
OBJECTIVE = 'pcc'
DATASETS = '1144+419+100'


def parse_args():
    p = argparse.ArgumentParser(description='G×E 表型预测实验')
    p.add_argument('--traits', nargs='+', default=None,
                   help='要运行的性状列表，默认为 419 与 100 的共有性状')
    p.add_argument('--models', nargs='+', default=['gxetransnet'],
                   choices=['gxetransnet', 'deepgxe', 'geformer'],
                   help='深度学习模型类型（默认 gxetransnet）')
    p.add_argument('--skip_baselines', action='store_true',
                   help='跳过基线模型（GBLUP/GxEBLUP）')
    p.add_argument('--baselines_only', action='store_true',
                   help='只运行基线模型，不训练深度模型')
    p.add_argument('--finetune_epochs', type=int, default=80,
                   help='深度模型训练轮数')
    p.add_argument('--batch_size_finetune', type=int, default=64,
                   help='深度模型训练批次大小')
    p.add_argument('--env_dropout', type=float, default=0.0,
                   help='训练时随机将部分样本的环境特征置零（0~0.95），用于抑制“只学环境均值、忽略基因型”的塌陷')
    p.add_argument('--chunk_size', type=int, default=2000,
                   help='每批处理的SNP数量，可根据GPU内存调整')
    p.add_argument('--cv_folds', type=int, default=5,
                   help='Grouped CV 的折数')

    # 可解释性分析（SHAP）
    p.add_argument('--run_shap', action='store_true',
                   help='对指定折的深度模型运行 SHAP 分析')
    p.add_argument('--shap_fold', type=int, default=0,
                   help='在哪个折上运行 SHAP（0 基）')
    p.add_argument('--shap_n_background', type=int, default=50,
                   help='SHAP 背景样本数')
    p.add_argument('--shap_n_explain', type=int, default=100,
                   help='待解释样本数')
    p.add_argument('--shap_top_k', type=int, default=100,
                   help='输出前 K 个重要特征')
    p.add_argument('--shap_chunk_id', type=int, default=0,
                   help='在哪个 SNP chunk 上运行 SHAP（0 基）')
    return p.parse_args()


def main():
    args = parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备: {device}')

    common_traits = sorted(set(TRAITS['419']) & set(TRAITS['100']))
    traits = args.traits if args.traits else common_traits
    print(f'运行性状: {traits}')
    print(f'运行模型: {args.models}')

    finetune_kwargs = dict(
        n_epochs=args.finetune_epochs,
        batch_size=args.batch_size_finetune,
        objective=OBJECTIVE,
        env_dropout=args.env_dropout,
    )
    if args.run_shap:
        finetune_kwargs.update(
            run_shap=True,
            shap_fold=args.shap_fold,
            shap_n_background=args.shap_n_background,
            shap_n_explain=args.shap_n_explain,
            shap_top_k=args.shap_top_k,
            shap_chunk_id=args.shap_chunk_id,
        )

    if args.baselines_only:
        run_baselines, run_deep = True, False
    else:
        run_baselines, run_deep = (not args.skip_baselines), True

    for trait in traits:
        print(f'\n{"#"*60}')
        print(f'# 性状: {trait}')
        print(f'{"#"*60}')

        for model_type in args.models:
            print(f'\n>>> Grouped CV | {trait} | {model_type} | cv_mode={CV_MODE}')
            try:
                run_grouped_cv_experiment(
                    trait,
                    CV_MODE,
                    datasets=DATASETS,
                    n_splits=int(args.cv_folds),
                    model_type=model_type,
                    device=device,
                    env_feat_method='stats',
                    finetune_kwargs=finetune_kwargs,
                    chunk_size=args.chunk_size,
                    run_baselines=run_baselines,
                    env_group_by=ENV_GROUP_BY,
                    merge_envs_by_key=MERGE_ENVS_BY_KEY,
                    run_deep=run_deep,
                )
            except Exception as e:
                print(f'[错误] Grouped CV {trait}/{model_type}: {e}')
                import traceback; traceback.print_exc()

    print('\n全部实验完成！')
    print(f'结果目录: {Path("results").absolute()}')


if __name__ == '__main__':
    main()

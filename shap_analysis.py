"""
shap_analysis.py - SHAP 可解释性分析

对训练好的模型（DeepGXE/GEFormer）进行 SHAP 分析：
1. 计算每个 SNP 位点和环境变量的 SHAP 值
2. 输出前100个重要特征（位点/环境）及其贡献值
3. 生成可视化图表
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data_loader import build_trait_dataset, build_merged_dataset, DataScaler, get_genotype_info, SAMPLE_COUNTS

SHAP_DIR = Path('./shap_results')
SHAP_DIR.mkdir(exist_ok=True, parents=True)


# ============================================================
# 模型包装器（用于 SHAP）
# ============================================================
class GenoEnvWrapper(nn.Module):
    """
    将 geno 和 env 拼接为单一输入向量，供 SHAP 使用。
    SHAP 要求单一输入张量，此包装器在内部拆分后传给原始模型。
    """
    def __init__(self, model: nn.Module, geno_dim: int, chunk_id: Optional[int] = None):
        super().__init__()
        self.model  = model
        self.geno_dim = geno_dim
        self.chunk_id = (None if chunk_id is None else int(chunk_id))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        geno = x[:, :self.geno_dim]
        env  = x[:, self.geno_dim:]
        try:
            out = self.model(geno, env, chunk_id=self.chunk_id)
        except TypeError as e:
            msg = str(e)
            if 'chunk_id' in msg and 'unexpected keyword argument' in msg:
                out = self.model(geno, env)
            else:
                raise
        if out.ndim == 1:
            return out[:, None]
        if out.ndim == 2 and out.shape[1] == 1:
            return out
        return out.reshape(out.shape[0], -1)


class ModelPredictor:
    """
    numpy 接口包装，供 shap.KernelExplainer 使用。
    """
    def __init__(self, model: nn.Module, geno_dim: int,
                 device: str = 'cpu', batch_size: int = 128, chunk_id: Optional[int] = None):
        self.wrapped    = GenoEnvWrapper(model, geno_dim, chunk_id=chunk_id).eval().to(device)
        self.device     = device
        self.batch_size = batch_size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (N, n_snps + env_dim)"""
        outs = []
        t = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, len(x), self.batch_size):
                b = t[s:s+self.batch_size].to(self.device)
                outs.append(self.wrapped(b).cpu().numpy())
        return np.concatenate(outs, axis=0)  # (N, 1)


# ============================================================
# SHAP 分析主函数
# ============================================================
def run_shap_analysis(
        model: nn.Module,
        trait: str,
        dataset_name: str,
        scaler: DataScaler,
        env_feat_method: str = 'stats',
        max_snps: Optional[int] = None,
        n_background: int = 50,
        n_explain: int = 100,
        top_k: int = 100,
        device: str = 'cpu',
        seed: int = 42,
        chunk_size: Optional[int] = None,
        chunk_id: Optional[int] = 0,
        expected_env_dim: Optional[int] = None,
        scale_geno: bool = False,
        prefer_gradient: bool = True,
        nsamples: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    对指定模型和数据集运行 SHAP 分析。

    Args:
        model          : 已训练的深度学习模型（如 GxETransNet / DeepGXE / GEFormer）
        trait          : 性状名
        dataset_name   : '419' 或 '100'
        scaler         : 数据标准化器
        n_background   : SHAP 背景样本数（KernelExplainer）
        n_explain      : 待解释样本数
        top_k          : 输出前 K 个重要特征

    Returns:
        snp_importance : DataFrame，前 top_k 个 SNP 位点的 SHAP 均值
        env_importance : DataFrame，所有环境变量的 SHAP 均值
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f'\n[SHAP] trait={trait} dataset={dataset_name} chunk_id={chunk_id}')

    ds = str(dataset_name)
    if '+' in ds:
        ds_list = [p.strip() for p in ds.split('+') if p.strip()]
        if not ds_list:
            raise ValueError(f'无效 dataset_name: {dataset_name}')
        data = build_merged_dataset(ds_list, trait, env_feat_method=env_feat_method, max_snps=max_snps, load_geno=False)
        n_samples = int(data['n_samples'])
    else:
        data = build_trait_dataset(ds, trait, env_feat_method, max_snps=max_snps, load_geno=False)
        n_samples = int(data['n_samples'])

    ef = np.asarray(data['env_feats'], dtype=np.float32)
    pheno = np.asarray(data['pheno'], dtype=np.float32)
    env_dim_raw = int(ef.shape[1])
    if expected_env_dim is not None:
        expected_env_dim = int(expected_env_dim)
        if ef.shape[1] < expected_env_dim:
            ef = np.pad(ef, ((0, 0), (0, expected_env_dim - ef.shape[1])), 'constant')
        elif ef.shape[1] > expected_env_dim:
            ef = ef[:, :expected_env_dim]
    env_dim = int(ef.shape[1])

    if hasattr(scaler.env_scaler, 'mean_'):
        ef_s = scaler.transform_env(ef)
    else:
        ef_s = scaler.fit_transform_env(ef)

    if chunk_size is None:
        chunk_size = 2000
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError(f'chunk_size 必须为正数，当前={chunk_size}')

    geno_chunk = None
    snp_offset = 0
    if '+' in ds:
        parts = [p.strip() for p in ds.split('+') if p.strip()]
        ns_list = [int(SAMPLE_COUNTS[p]) for p in parts]
        from train import MultiDatasetChunkedGenoLoader
        loader = MultiDatasetChunkedGenoLoader(parts, ns_list, chunk_size=chunk_size, use_memmap=True, build_memmap_if_missing=True)
        chunk_iter = loader.get_chunk_generator()
    else:
        from train import ChunkedGenoLoader
        loader = ChunkedGenoLoader(ds, n_samples, chunk_size, use_memmap=True, build_memmap_if_missing=True)
        chunk_iter = loader.get_chunk_generator()

    target_chunk_id = 0 if chunk_id is None else int(chunk_id)
    for i, (g, start_snp, _) in enumerate(chunk_iter):
        if i == target_chunk_id:
            geno_chunk = np.asarray(g, dtype=np.float32)
            snp_offset = int(start_snp)
            break
    if geno_chunk is None:
        raise ValueError(f'无法取得 chunk_id={target_chunk_id} 的基因型块')
    geno_dim = int(geno_chunk.shape[1])
    n_snps = int(geno_dim // 3) if (geno_dim % 3 == 0) else int(geno_dim)

    if bool(scale_geno):
        if hasattr(scaler.geno_scaler, 'mean_'):
            geno_chunk_s = scaler.transform_geno(geno_chunk)
        else:
            geno_chunk_s = scaler.fit_transform_geno(geno_chunk)
    else:
        geno_chunk_s = geno_chunk.astype(np.float32, copy=False)

    E, N = pheno.shape
    valid_idx_by_env = []
    counts = []
    for ei in range(E):
        idx = np.where(np.isfinite(pheno[ei]))[0].astype(np.int64, copy=False)
        valid_idx_by_env.append(idx)
        counts.append(int(idx.size))
    total_valid = int(sum(counts))
    if total_valid <= 0:
        raise ValueError('没有有效表型位置，无法进行 SHAP')

    rng = np.random.default_rng(int(seed))
    probs = (np.asarray(counts, dtype=np.float64) / max(1.0, float(total_valid)))

    def _sample_pairs(n_pairs: int) -> List[Tuple[int, int]]:
        out = []
        tries = 0
        n_pairs = int(n_pairs)
        n_pairs = min(n_pairs, total_valid)
        while len(out) < n_pairs:
            tries += 1
            if tries > n_pairs * 50:
                break
            ei = int(rng.choice(E, p=probs))
            idxs = valid_idx_by_env[ei]
            if idxs.size == 0:
                continue
            ni = int(idxs[int(rng.integers(0, idxs.size))])
            out.append((ei, ni))
        if len(out) < n_pairs:
            for ei in range(E):
                idxs = valid_idx_by_env[ei]
                for ni in idxs[:max(0, n_pairs - len(out))]:
                    out.append((ei, int(ni)))
                if len(out) >= n_pairs:
                    break
        return out[:n_pairs]

    bg_pairs = _sample_pairs(n_background)
    expl_pairs = _sample_pairs(n_explain)
    if len(bg_pairs) == 0 or len(expl_pairs) == 0:
        raise ValueError('采样到的有效样本不足，无法进行 SHAP')

    def _build_X(pairs: List[Tuple[int, int]]) -> np.ndarray:
        X = np.zeros((len(pairs), geno_dim + env_dim), dtype=np.float32)
        for i, (ei, ni) in enumerate(pairs):
            X[i, :geno_dim] = geno_chunk_s[int(ni)]
            X[i, geno_dim:] = ef_s[int(ei)]
        return X

    bg = _build_X(bg_pairs)
    expl = _build_X(expl_pairs)

    print(f'  有效位置总数: {total_valid} | 背景={len(bg)} | 解释={len(expl)}')
    print(f'  特征维度: {bg.shape[1]} | geno_dim={geno_dim} (SNP={n_snps}, offset={snp_offset}) | env_dim={env_dim}')

    wrapped = GenoEnvWrapper(model, geno_dim, chunk_id=target_chunk_id).eval().to(device)
    shap_vals = None
    if bool(prefer_gradient):
        try:
            X_bg = torch.tensor(bg, dtype=torch.float32, device=device)
            X_ex = torch.tensor(expl, dtype=torch.float32, device=device)
            explainer = shap.GradientExplainer(wrapped, X_bg)
            shap_vals = explainer.shap_values(X_ex)
        except Exception as e:
            print(f'  [SHAP] GradientExplainer 失败，回退 KernelExplainer: {e}')

    if shap_vals is None:
        predictor = ModelPredictor(model, geno_dim, device=device, chunk_id=target_chunk_id)
        print(f'  使用 KernelExplainer（背景={len(bg)}, 解释={len(expl)} nsamples={int(nsamples)}）...')
        explainer = shap.KernelExplainer(predictor, bg)
        shap_vals = explainer.shap_values(expl, nsamples=int(nsamples))

    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 0]
    # shap_vals: (n_explain, geno_dim + env_dim)

    # 分离 SNP 和环境 SHAP 值
    shap_snp = shap_vals[:, :geno_dim]
    shap_env = shap_vals[:, geno_dim:]

    # --- SNP 重要性 ---
    if geno_dim % 3 == 0:
        shap_snp3 = shap_snp.reshape(shap_snp.shape[0], -1, 3)
        snp_mean_abs = np.abs(shap_snp3).mean(axis=(0, 2))
        snp_mean = shap_snp3.mean(axis=(0, 2))
    else:
        snp_mean_abs = np.abs(shap_snp).mean(axis=0)
        snp_mean = shap_snp.mean(axis=0)
    top_snp_idx  = np.argsort(snp_mean_abs)[::-1][:min(top_k, len(snp_mean_abs))]
    snp_df = pd.DataFrame({
        'snp_index_in_chunk': top_snp_idx.astype(int),
        'snp_index'        : (top_snp_idx.astype(int) + int(snp_offset)),
        'shap_mean_abs'    : snp_mean_abs[top_snp_idx],
        'shap_mean'        : snp_mean[top_snp_idx],
        'rank'             : np.arange(1, len(top_snp_idx) + 1),
    })

    # --- 环境变量重要性 ---
    env_mean_abs = np.abs(shap_env).mean(axis=0)  # (env_dim,)
    env_mean     = shap_env.mean(axis=0)
    required_columns = ['PRE_Time_2020', 'RHU_Avg', 'SSH', 'RAD', 'TEM_Avg', 'TEM_Max', 'TEM_Min']
    if env_feat_method == 'stats' and env_dim_raw >= 4 and (env_dim_raw % 4 == 0):
        base_n = int(env_dim_raw // 4)
        base_cols = required_columns[:min(len(required_columns), base_n)]
        if len(base_cols) < base_n:
            base_cols = base_cols + [f'var{i}' for i in range(len(base_cols), base_n)]
        stats_names = ['mean', 'std', 'max', 'min']
        env_var_names = [f'{col}_{s}' for s in stats_names for col in base_cols]
    else:
        env_var_names = [f'env_feat_{i}' for i in range(env_dim_raw)]
    if expected_env_dim is not None:
        if len(env_var_names) < env_dim:
            env_var_names = env_var_names + [f'env_feat_{i}' for i in range(len(env_var_names), env_dim)]
        env_var_names = env_var_names[:env_dim]
    env_df = pd.DataFrame({
        'env_feature'   : env_var_names,
        'shap_mean_abs' : env_mean_abs,
        'shap_mean'     : env_mean,
    }).sort_values('shap_mean_abs', ascending=False).reset_index(drop=True)
    env_df['rank'] = np.arange(1, len(env_df) + 1)

    safe_ds = str(dataset_name).replace(':', '_').replace('/', '_')

    comb_rows = []
    for i in range(int(len(snp_mean_abs))):
        comb_rows.append({
            'feature_type': 'SNP',
            'feature_name': f'SNP_{int(i) + int(snp_offset)}',
            'feature_index': int(i) + int(snp_offset),
            'feature_index_in_chunk': int(i),
            'shap_mean_abs': float(snp_mean_abs[int(i)]),
            'shap_mean': float(snp_mean[int(i)]),
        })
    for i in range(int(len(env_mean_abs))):
        comb_rows.append({
            'feature_type': 'ENV',
            'feature_name': str(env_var_names[int(i)]),
            'feature_index': int(i),
            'feature_index_in_chunk': np.nan,
            'shap_mean_abs': float(env_mean_abs[int(i)]),
            'shap_mean': float(env_mean[int(i)]),
        })
    top_df = pd.DataFrame(comb_rows).sort_values('shap_mean_abs', ascending=False).reset_index(drop=True)
    top_df = top_df.head(int(min(int(top_k), int(len(top_df))))).copy()
    top_df['rank'] = np.arange(1, len(top_df) + 1)
    env_top = top_df[top_df['feature_type'] == 'ENV'].copy()
    snp_top = top_df[top_df['feature_type'] == 'SNP'].copy()

    total_abs = float(top_df['shap_mean_abs'].sum()) if len(top_df) else 0.0
    env_abs = float(env_top['shap_mean_abs'].sum()) if len(env_top) else 0.0
    snp_abs = float(snp_top['shap_mean_abs'].sum()) if len(snp_top) else 0.0
    env_ratio = (env_abs / total_abs) if total_abs > 0 else float('nan')
    snp_ratio = (snp_abs / total_abs) if total_abs > 0 else float('nan')

    top_path = SHAP_DIR / f'shap_top{top_k}_{trait}_{safe_ds}_chunk{target_chunk_id}_off{snp_offset}.csv'
    top_png = SHAP_DIR / f'shap_top{top_k}_{trait}_{safe_ds}_chunk{target_chunk_id}_off{snp_offset}.png'
    top_df.to_csv(top_path, index=False)
    print(f'  综合Top{top_k}(ENV+SNP)保存: {top_path}')

    env_summary_path = SHAP_DIR / f'shap_top{top_k}_env_summary_{trait}_{safe_ds}_chunk{target_chunk_id}_off{snp_offset}.csv'
    env_summary_png = SHAP_DIR / f'shap_top{top_k}_env_summary_{trait}_{safe_ds}_chunk{target_chunk_id}_off{snp_offset}.png'

    env_detail = env_top.copy()
    env_detail['feature_level'] = 'detail'
    if env_feat_method == 'stats':
        parts = env_detail['feature_name'].astype(str).str.rsplit('_', n=1, expand=True)
        if parts.shape[1] == 2:
            env_detail['env_base'] = parts[0]
            env_detail['env_stat'] = parts[1]
        else:
            env_detail['env_base'] = env_detail['feature_name'].astype(str)
            env_detail['env_stat'] = ''
    else:
        env_detail['env_base'] = env_detail['feature_name'].astype(str)
        env_detail['env_stat'] = ''

    env_base = (
        env_detail
        .groupby('env_base', as_index=False)[['shap_mean_abs', 'shap_mean']]
        .sum()
        .sort_values('shap_mean_abs', ascending=False)
        .reset_index(drop=True)
    )
    env_base['feature_type'] = 'ENV'
    env_base['feature_name'] = env_base['env_base']
    env_base['feature_index'] = np.nan
    env_base['feature_index_in_chunk'] = np.nan
    env_base['rank'] = np.arange(1, len(env_base) + 1)
    env_base['feature_level'] = 'base'
    env_base['env_stat'] = ''
    env_base = env_base[['feature_type', 'feature_level', 'rank', 'feature_name', 'env_base', 'env_stat',
                         'shap_mean_abs', 'shap_mean', 'feature_index', 'feature_index_in_chunk']]
    env_detail = env_detail[['feature_type', 'feature_level', 'rank', 'feature_name', 'env_base', 'env_stat',
                             'shap_mean_abs', 'shap_mean', 'feature_index', 'feature_index_in_chunk']]
    env_summary_df = pd.concat([env_base, env_detail], axis=0, ignore_index=True)
    env_summary_df['topk_total_abs'] = total_abs
    env_summary_df['topk_env_abs'] = env_abs
    env_summary_df['topk_snp_abs'] = snp_abs
    env_summary_df['topk_env_ratio'] = env_ratio
    env_summary_df['topk_snp_ratio'] = snp_ratio
    env_summary_df.to_csv(env_summary_path, index=False)
    print(f'  Top{top_k}中的环境特征汇总保存: {env_summary_path}')

    snp_summary_path = SHAP_DIR / f'shap_top{top_k}_snp_summary_{trait}_{safe_ds}_chunk{target_chunk_id}_off{snp_offset}.csv'
    snp_summary_png = SHAP_DIR / f'shap_top{top_k}_snp_summary_{trait}_{safe_ds}_chunk{target_chunk_id}_off{snp_offset}.png'

    snp_detail = snp_top.copy()
    snp_detail['feature_level'] = 'detail'
    snp_detail['snp_index'] = snp_detail['feature_index'].astype('Int64')
    snp_detail = snp_detail[['feature_type', 'feature_level', 'rank', 'feature_name', 'snp_index',
                             'shap_mean_abs', 'shap_mean', 'feature_index_in_chunk']]
    snp_sum_row = pd.DataFrame([{
        'feature_type': 'SNP',
        'feature_level': 'summary',
        'rank': 0,
        'feature_name': 'SNP_TOTAL_IN_TOPK',
        'snp_index': pd.NA,
        'shap_mean_abs': snp_abs,
        'shap_mean': float(snp_top['shap_mean'].sum()) if len(snp_top) else 0.0,
        'feature_index_in_chunk': pd.NA,
        'topk_total_abs': total_abs,
        'topk_env_abs': env_abs,
        'topk_snp_abs': snp_abs,
        'topk_env_ratio': env_ratio,
        'topk_snp_ratio': snp_ratio,
        'snp_count_in_topk': int(len(snp_top)),
    }])
    snp_detail['topk_total_abs'] = total_abs
    snp_detail['topk_env_abs'] = env_abs
    snp_detail['topk_snp_abs'] = snp_abs
    snp_detail['topk_env_ratio'] = env_ratio
    snp_detail['topk_snp_ratio'] = snp_ratio
    snp_detail['snp_count_in_topk'] = int(len(snp_top))
    snp_summary_df = pd.concat([snp_sum_row, snp_detail], axis=0, ignore_index=True)
    snp_summary_df.to_csv(snp_summary_path, index=False)
    print(f'  Top{top_k}中的位点特征汇总保存: {snp_summary_path}')

    _plot_topk_combined(top_df, trait, safe_ds, target_chunk_id, snp_offset, top_png, env_abs, snp_abs)
    _plot_topk_env_summary(env_detail, env_base, trait, safe_ds, target_chunk_id, snp_offset, env_summary_png)
    _plot_topk_snp_summary(snp_top, trait, safe_ds, target_chunk_id, snp_offset, snp_summary_png)

    return snp_top, env_top


# ============================================================
# 可视化函数
# ============================================================
def _plot_topk_combined(
        top_df: pd.DataFrame,
        trait: str,
        dataset_name: str,
        chunk_id: int,
        snp_offset: int,
        out_path: Path,
        env_abs: float,
        snp_abs: float,
):
    total_abs = float(top_df['shap_mean_abs'].sum()) if len(top_df) else 0.0
    fig_h = max(6.0, float(len(top_df)) * 0.22)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, fig_h), gridspec_kw={'width_ratios': [3, 1]})
    df = top_df.sort_values('shap_mean_abs', ascending=True).reset_index(drop=True)
    colors = np.where(df['feature_type'].astype(str).values == 'ENV', '#1f77b4', '#ff7f0e')
    ax0.barh(np.arange(len(df)), df['shap_mean_abs'].values, color=colors)
    ax0.set_yticks(np.arange(len(df)))
    ax0.set_yticklabels(df['feature_name'].astype(str).values, fontsize=7)
    ax0.set_xlabel('Mean |SHAP value|')
    ax0.set_title(f'Top{len(df)} Features — {trait} ({dataset_name}) | chunk={int(chunk_id)} off={int(snp_offset)}')
    if total_abs > 0:
        ax1.pie([env_abs, snp_abs], labels=['ENV', 'SNP'], autopct='%1.1f%%', startangle=90,
                colors=['#1f77b4', '#ff7f0e'])
    else:
        ax1.text(0.5, 0.5, 'No valid SHAP', ha='center', va='center')
    ax1.set_title('Contribution in TopK')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_topk_env_summary(
        env_detail: pd.DataFrame,
        env_base: pd.DataFrame,
        trait: str,
        dataset_name: str,
        chunk_id: int,
        snp_offset: int,
        out_path: Path,
):
    ed = env_detail.sort_values('shap_mean_abs', ascending=True).reset_index(drop=True)
    eb = env_base.sort_values('shap_mean_abs', ascending=True).reset_index(drop=True)
    fig_h = max(5.0, float(max(len(ed), len(eb))) * 0.22)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, fig_h), gridspec_kw={'width_ratios': [2, 1]})
    if len(ed) > 0:
        ax0.barh(np.arange(len(ed)), ed['shap_mean_abs'].values, color='#1f77b4')
        ax0.set_yticks(np.arange(len(ed)))
        ax0.set_yticklabels(ed['feature_name'].astype(str).values, fontsize=7)
        ax0.set_xlabel('Mean |SHAP value|')
        ax0.set_title(f'ENV features in TopK — {trait} ({dataset_name})')
    else:
        ax0.text(0.5, 0.5, 'No ENV in TopK', ha='center', va='center')
        ax0.set_axis_off()
    if len(eb) > 0:
        ax1.barh(np.arange(len(eb)), eb['shap_mean_abs'].values, color='#2ca02c')
        ax1.set_yticks(np.arange(len(eb)))
        ax1.set_yticklabels(eb['feature_name'].astype(str).values, fontsize=8)
        ax1.set_xlabel('Sum Mean |SHAP|')
        ax1.set_title('ENV base aggregation')
    else:
        ax1.text(0.5, 0.5, 'No ENV base', ha='center', va='center')
        ax1.set_axis_off()
    fig.suptitle(f'TopK ENV Summary | chunk={int(chunk_id)} off={int(snp_offset)}', y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def _plot_topk_snp_summary(
        snp_top: pd.DataFrame,
        trait: str,
        dataset_name: str,
        chunk_id: int,
        snp_offset: int,
        out_path: Path,
):
    df = snp_top.sort_values('shap_mean_abs', ascending=False).reset_index(drop=True)
    show_n = int(min(30, len(df)))
    df = df.head(show_n).sort_values('shap_mean_abs', ascending=True).reset_index(drop=True)
    fig_h = max(5.0, float(len(df)) * 0.25)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    if len(df) > 0:
        ax.barh(np.arange(len(df)), df['shap_mean_abs'].values, color='#ff7f0e')
        ax.set_yticks(np.arange(len(df)))
        ax.set_yticklabels(df['feature_name'].astype(str).values, fontsize=8)
        ax.set_xlabel('Mean |SHAP value|')
        ax.set_title(f'Top {show_n} SNP features (within TopK) — {trait} ({dataset_name}) | chunk={int(chunk_id)} off={int(snp_offset)}')
    else:
        ax.text(0.5, 0.5, 'No SNP in TopK', ha='center', va='center')
        ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_snp_importance(snp_df: pd.DataFrame, trait: str,
                          dataset_name: str, top_k: int = 30):
    fig, ax = plt.subplots(figsize=(10, 6))
    df = snp_df.head(top_k)
    colors = ['#e74c3c' if v > 0 else '#3498db' for v in df['shap_mean']]
    ax.barh(range(len(df)), df['shap_mean_abs'].values, color=colors)
    ax.set_yticks(range(len(df)))
    if 'snp_index' in df.columns:
        ax.set_yticklabels([f'SNP_{int(i)}' for i in df['snp_index']], fontsize=8)
    else:
        ax.set_yticklabels([f'SNP_{int(i)}' for i in df['snp_index_in_chunk']], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title(f'Top {top_k} SNP Importance — {trait} ({dataset_name})')
    ax.axvline(0, color='black', linewidth=0.8)
    plt.tight_layout()
    path = SHAP_DIR / f'snp_importance_{trait}_{dataset_name}.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  SNP图保存: {path}')


def _plot_env_importance(env_df: pd.DataFrame, trait: str, dataset_name: str):
    fig, ax = plt.subplots(figsize=(10, max(4, len(env_df) * 0.3)))
    colors = ['#e74c3c' if v > 0 else '#3498db' for v in env_df['shap_mean']]
    ax.barh(range(len(env_df)), env_df['shap_mean_abs'].values, color=colors)
    ax.set_yticks(range(len(env_df)))
    ax.set_yticklabels(env_df['env_feature'].values, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title(f'Environment Feature Importance — {trait} ({dataset_name})')
    plt.tight_layout()
    path = SHAP_DIR / f'env_importance_{trait}_{dataset_name}.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  环境图保存: {path}')


def _plot_shap_summary(shap_vals: np.ndarray, geno_dim: int,
                        env_names: List[str], trait: str, dataset_name: str):
    """SHAP summary dot plot（仅展示环境特征，SNP太多不适合点图）。"""
    shap_env = shap_vals[:, geno_dim:]
    fig, ax  = plt.subplots(figsize=(8, max(4, len(env_names) * 0.4)))
    for i, name in enumerate(env_names):
        vals = shap_env[:, i]
        ax.scatter(vals, np.full_like(vals, i), alpha=0.4, s=10)
    ax.set_yticks(range(len(env_names)))
    ax.set_yticklabels(env_names, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xlabel('SHAP value')
    ax.set_title(f'SHAP Summary (Env Features) — {trait} ({dataset_name})')
    plt.tight_layout()
    path = SHAP_DIR / f'shap_summary_env_{trait}_{dataset_name}.png'
    plt.savefig(path, dpi=150)
    plt.close()


# ============================================================
# 批量分析入口
# ============================================================
def run_shap_for_all(
        model: nn.Module,
        trait: str,
        scaler: DataScaler,
        datasets: List[str] = None,
        device: str = 'cpu',
        **kwargs,
):
    """对多个数据集批量运行SHAP分析。"""
    if datasets is None:
        datasets = ['419', '100']
    results = {}
    for ds in datasets:
        try:
            snp_df, env_df = run_shap_analysis(
                model, trait, ds, scaler, device=device, **kwargs)
            results[ds] = (snp_df, env_df)
        except Exception as e:
            print(f'  [警告] {ds} SHAP分析失败: {e}')
    return results


if __name__ == '__main__':
    # 示例：加载微调后的模型进行SHAP分析
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from train import train_full_pipeline

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    TRAIT  = 'SI'

    print('训练模型（演示用，epochs较少）...')
    model, scaler = train_full_pipeline(
        TRAIT, model_type='deepgxe', device=DEVICE,
        pretrain_kwargs=dict(n_epochs=20, patience=8),
        finetune_kwargs=dict(n_epochs=20, patience=8),
    )
    print('开始SHAP分析...')
    run_shap_analysis(
        model, TRAIT, '419', scaler,
        n_background=30, n_explain=50, top_k=100, device=DEVICE)

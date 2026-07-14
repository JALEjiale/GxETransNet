"""
evaluate.py - 模型预测性能评估
三数据集合并(1144+419+100=1663)后的 Grouped CV（仅保留 cv_env：留出环境评估）
  - cv_env: 留出环境（评估跨环境泛化，支持 env_group_by 与 merge_envs_by_key）

评估指标：PCC、RMSE、MAE
"""
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim
import warnings
from scipy.stats import pearsonr
from pathlib import Path
from typing import Dict, List, Optional

from data_loader import DataScaler
from models import GBLUP, GxEBLUP, RandomForestGxE
from train import (
    train_full_pipeline,
    pretrain_on_1144,
    build_model_for_pretrain,
    build_model_for_finetune,
    StreamingTrainer,
    ChunkedGenoLoader,
    MultiDatasetChunkedGenoLoader,
    load_model_from_checkpoint,
)
from torch.utils.data import DataLoader

RESULT_DIR = Path('./results')
RESULT_DIR.mkdir(exist_ok=True, parents=True)

# 权重文件目录
from train import SAVE_DIR


def _export_per_sample_predictions(
        out_path: Path,
        dataset_name: str,
        trait: str,
        experiment: str,
        model_name: str,
        envs: List[str],
        y_true: np.ndarray,
        y_pred: np.ndarray,
) -> None:
    from data_loader import load_sample_ids

    if y_true.shape != y_pred.shape:
        raise ValueError(f'y_true/y_pred 形状不一致: {y_true.shape} vs {y_pred.shape}')

    E, N = y_true.shape
    ids = load_sample_ids(dataset_name)
    if ids is not None and len(ids) != N:
        ids = None

    recs = []
    for ei in range(E):
        yt = y_true[ei]
        yp = y_pred[ei]
        for si in range(N):
            recs.append({
                'model': model_name,
                'env': envs[ei],
                'trait': trait,
                'experiment': experiment,
                'dataset': dataset_name,
                'sample_idx': si,
                'sample_id': (ids[si] if ids is not None else ''),
                'y_true': float(yt[si]) if not np.isnan(yt[si]) else np.nan,
                'y_pred': float(yp[si]) if not np.isnan(yp[si]) else np.nan,
                'error': float(yp[si] - yt[si]) if (not np.isnan(yt[si]) and not np.isnan(yp[si])) else np.nan,
                'abs_error': float(abs(yp[si] - yt[si])) if (not np.isnan(yt[si]) and not np.isnan(yp[si])) else np.nan,
            })
    pd.DataFrame(recs).to_csv(out_path, index=False)


def _load_or_train_residual_model(
        trait: str,
        model_type: str,
        device: str,
        env_dim: int,
        chunk_size: int,
        pretrain_kwargs: Optional[Dict],
        finetune_kwargs: Optional[Dict],
) -> tuple[nn.Module, Path]:
    fk = finetune_kwargs or {}
    ckpt = SAVE_DIR / f'finetune_419_{model_type}_{trait}_residual_gxeblup_chunk{chunk_size}_env{env_dim}.pt'
    if ckpt.exists():
        print(f'  加载已有的残差微调权重: {ckpt}')
        m, _ = load_model_from_checkpoint(ckpt, device=device)
        return m, ckpt

    temp_model, _ = build_model_for_pretrain(trait, model_type, device, chunk_size=chunk_size)
    pt_env_dim = temp_model.env_enc.backbone[0].in_features
    pretrain_path = SAVE_DIR / f'pretrain_1144_{model_type}_{trait}_chunk{chunk_size}_env{pt_env_dim}.pt'
    legacy_pretrain_path = SAVE_DIR / f'pretrain_1201_{model_type}_{trait}_chunk{chunk_size}_env{pt_env_dim}.pt'
    if (not pretrain_path.exists()) and legacy_pretrain_path.exists():
        pretrain_path = legacy_pretrain_path
    if pretrain_path.exists():
        print(f'  加载已有的预训练权重: {pretrain_path}')
        try:
            m_pt, _ = load_model_from_checkpoint(pretrain_path, device=device)
        except Exception as e:
            print(f'  警告: 预训练权重加载失败，将重新预训练: {e}')
            m_pt, _, _ = pretrain_on_1144(
                trait,
                model_type=model_type,
                device=device,
                n_epochs=(pretrain_kwargs or {}).get('n_epochs', 50),
                chunk_size=chunk_size,
            )
    else:
        m_pt, _, _ = pretrain_on_1144(
            trait,
            model_type=model_type,
            device=device,
            n_epochs=(pretrain_kwargs or {}).get('n_epochs', 50),
            chunk_size=chunk_size,
        )

    model_kw = fk.get('model_kw')
    model, _ = build_model_for_finetune(trait, model_type, device, chunk_size=chunk_size, model_kw=model_kw)
    model.load_state_dict(m_pt.state_dict(), strict=False)
    return model, ckpt


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """计算 PCC、RMSE、MAE，自动过滤 NaN，并返回有效样本数。"""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
    n = int(len(yt))
    yt_std = float(np.std(yt)) if n else float('nan')
    yp_std = float(np.std(yp)) if n else float('nan')
    yt_min = float(np.min(yt)) if n else float('nan')
    yt_max = float(np.max(yt)) if n else float('nan')
    yp_min = float(np.min(yp)) if n else float('nan')
    yp_max = float(np.max(yp)) if n else float('nan')
    if n < 2:
        return {'PCC': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'n_valid': n, 'reason': 'n_valid<2',
                'yt_std': yt_std, 'yp_std': yp_std, 'yt_min': yt_min, 'yt_max': yt_max, 'yp_min': yp_min, 'yp_max': yp_max}
    if np.isclose(yt_std, 0.0, atol=1e-12):
        return {'PCC': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'n_valid': n, 'reason': 'y_true_constant',
                'yt_std': yt_std, 'yp_std': yp_std, 'yt_min': yt_min, 'yt_max': yt_max, 'yp_min': yp_min, 'yp_max': yp_max}
    if np.isclose(yp_std, 0.0, atol=1e-12):
        return {'PCC': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'n_valid': n, 'reason': 'y_pred_constant',
                'yt_std': yt_std, 'yp_std': yp_std, 'yt_min': yt_min, 'yt_max': yt_max, 'yp_min': yp_min, 'yp_max': yp_max}
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always')
        pcc, _ = pearsonr(yt, yp)
        if ws:
            msg = str(ws[-1].message)
            if 'constant' in msg.lower():
                return {'PCC': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'n_valid': n, 'reason': 'pearson_constant_warning',
                        'yt_std': yt_std, 'yp_std': yp_std, 'yt_min': yt_min, 'yt_max': yt_max, 'yp_min': yp_min, 'yp_max': yp_max}
    return {
        'PCC':  float(pcc),
        'RMSE': float(np.sqrt(np.mean((yt - yp) ** 2))),
        'MAE':  float(np.mean(np.abs(yt - yp))),
        'n_valid': n,
        'reason': '',
        'yt_std': yt_std, 'yp_std': yp_std, 'yt_min': yt_min, 'yt_max': yt_max, 'yp_min': yp_min, 'yp_max': yp_max,
    }


def aggregate_metrics(rows: List[Dict], group_col: str = 'model') -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df.groupby(group_col)[['PCC', 'RMSE', 'MAE']].agg(['mean', 'std'])


@torch.no_grad()
def dl_predict(model: nn.Module, geno_s: np.ndarray,
               env_s: np.ndarray, batch_size: int = 256,
               device: str = 'cpu', chunk_id: Optional[int] = None) -> np.ndarray:
    """批量预测 (E, N) 表型。"""
    model.eval().to(device)
    E, N = len(env_s), len(geno_s)
    preds = np.zeros((E, N), dtype=np.float32)
    for ei in range(E):
        out = []
        for s in range(0, N, batch_size):
            cid = None if chunk_id is None else int(chunk_id)
            bg = torch.tensor(geno_s[s:s + batch_size], dtype=torch.float32, device=device)
            be = torch.tensor(np.tile(env_s[ei], (bg.shape[0], 1)), dtype=torch.float32, device=device)
            if str(device).startswith('cuda') and torch.cuda.is_available():
                from torch.cuda.amp import autocast
                with autocast():
                    try:
                        p = model(bg, be, chunk_id=cid)
                    except TypeError as e:
                        msg = str(e)
                        if 'chunk_id' in msg and 'unexpected keyword argument' in msg:
                            p = model(bg, be)
                        else:
                            raise
            else:
                try:
                    p = model(bg, be, chunk_id=cid)
                except TypeError as e:
                    msg = str(e)
                    if 'chunk_id' in msg and 'unexpected keyword argument' in msg:
                        p = model(bg, be)
                    else:
                        raise
            out.append(p.float().cpu().numpy())
        preds[ei] = np.concatenate(out)
    model.cpu()
    return preds


@torch.no_grad()
def dl_predict_streaming(
        model: nn.Module,
        dataset_name: str,
        env_s: np.ndarray,
        n_samples: int,
        chunk_size: int,
        device: str = 'cpu',
        batch_size: int = 256,
        max_chunks: Optional[int] = None,
        geno_chunks: Optional[List[np.ndarray]] = None,
        use_memmap: bool = True,
        build_memmap_if_missing: bool = True,
        combine: str = 'mean',
) -> np.ndarray:
    model.eval().to(device)
    chunk_iter = None
    if geno_chunks is not None:
        chunk_iter = ((c, None, None) for c in geno_chunks)
    else:
        ds = str(dataset_name)
        if '+' in ds:
            parts = [p.strip() for p in ds.split('+') if p.strip()]
            from data_loader import SAMPLE_COUNTS
            ns_list = [int(SAMPLE_COUNTS[p]) for p in parts]
            loader = MultiDatasetChunkedGenoLoader(
                parts, ns_list, chunk_size=chunk_size,
                use_memmap=use_memmap,
                build_memmap_if_missing=build_memmap_if_missing,
            )
            chunk_iter = loader.get_chunk_generator()
        else:
            loader = ChunkedGenoLoader(
                dataset_name, n_samples, chunk_size,
                use_memmap=use_memmap,
                build_memmap_if_missing=build_memmap_if_missing,
            )
            chunk_iter = loader.get_chunk_generator()
    preds_sum = None
    used = 0
    for i, (geno_chunk, _, _) in enumerate(chunk_iter):
        if max_chunks is not None and i >= max_chunks:
            break
        p = dl_predict(
            model,
            geno_chunk.astype(np.float32, copy=False),
            env_s,
            batch_size=batch_size,
            device=device,
            chunk_id=i,
        )
        preds_sum = p if preds_sum is None else (preds_sum + p)
        used += 1
    if used <= 0:
        raise ValueError('没有生成任何基因型chunk，无法预测')
    model.cpu()
    if str(combine).lower() == 'sum':
        return preds_sum.astype(np.float32)
    return (preds_sum / used).astype(np.float32)


def _geno_onehot_to_dosage(X_onehot: np.ndarray) -> np.ndarray:
    X = np.asarray(X_onehot, dtype=np.float32)
    if X.ndim != 2 or (X.shape[1] % 3) != 0:
        raise ValueError(f'期望 onehot 基因型矩阵形状 (N, 3*SNP)，但得到: {X.shape}')
    N = int(X.shape[0])
    S = int(X.shape[1] // 3)
    x = X.reshape(N, S, 3)
    s = x.sum(axis=2)
    miss = (s == 0)
    idx = x.argmax(axis=2).astype(np.float32)
    idx[miss] = np.nan
    return idx


def _impute_nan_with_col_mean(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if not np.isnan(X).any():
        return X
    col_mean = np.nanmean(X, axis=0).astype(np.float32, copy=False)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0).astype(np.float32, copy=False)
    inds = np.where(~np.isfinite(X))
    if inds[0].size > 0:
        X = X.copy()
        X[inds] = col_mean[inds[1]]
    return X


def run_grouped_cv_experiment(
        trait: str,
        cv_mode: str,
        datasets: str = '1144+419+100',
        n_splits: int = 5,
        model_type: str = 'gxetransnet',
        device: str = 'cpu',
        env_feat_method: str = 'stats',
        finetune_kwargs: Optional[Dict] = None,
        chunk_size: int = 8000,
        run_baselines: bool = True,
        env_group_by: str = 'dataset_env',
        merge_envs_by_key: bool = False,
        run_deep: bool = True,
) -> pd.DataFrame:
    from sklearn.model_selection import GroupKFold
    from data_loader import build_merged_dataset, load_sample_ids
    from models import GBLUP, GxEBLUP, RandomForestGxE
    import inspect
    import data_loader as _dl

    cv_mode = str(cv_mode or '').lower().strip()
    if cv_mode != 'env':
        raise ValueError(f'当前代码仅保留 cv_env（留出环境）实验，cv_mode 只能为 env，当前={cv_mode}')
    env_group_by = str(env_group_by or 'dataset_env').lower().strip()
    if env_group_by not in ('dataset_env', 'env'):
        raise ValueError(f'env_group_by 仅支持 dataset_env|env，当前={env_group_by}')
    merge_envs_by_key = bool(merge_envs_by_key)
    if merge_envs_by_key and env_group_by != 'env':
        raise ValueError('当 merge_envs_by_key=True 时，env_group_by 必须为 env（因为环境行已按 env_key 合并）')
    ds_list = [p.strip() for p in str(datasets).split('+') if p.strip()]
    if not ds_list:
        raise ValueError('datasets 不能为空')

    print(f'\n[GroupedCV] trait={trait} mode={cv_mode} datasets={ds_list} splits={n_splits} model={model_type}')

    def _merge_env_rows_by_key_post(d0: Dict) -> Dict:
        envs0 = [str(x) for x in d0['envs']]
        base = [e.split(':', 1)[1] if ':' in e else e for e in envs0]
        uniq = list(dict.fromkeys(base))
        idx = {k: i for i, k in enumerate(uniq)}
        env_dim0 = int(d0['env_feats'].shape[1])
        N0 = int(d0['n_samples'])
        ef_new = np.zeros((len(uniq), env_dim0), dtype=np.float32)
        y_new = np.full((len(uniq), N0), np.nan, dtype=np.float32)

        for i, k in enumerate(base):
            j = idx[k]
            ef_i = d0['env_feats'][i].astype(np.float32, copy=False)
            cur = ef_new[j]
            if not np.any(cur):
                ef_new[j] = ef_i
            else:
                if np.max(np.abs(cur - ef_i)) > 1e-3:
                    ef_new[j] = (cur + ef_i) / 2.0
            yi = d0['pheno'][i].astype(np.float32, copy=False)
            m = np.isfinite(yi)
            if np.any(m):
                y_new[j, m] = yi[m]

        d1 = dict(d0)
        d1['envs'] = uniq
        d1['env_feats'] = ef_new
        d1['pheno'] = y_new
        d1['n_envs'] = int(len(uniq))
        d1['merge_envs_by_key'] = True
        return d1

    supports_merge_kw = 'merge_envs_by_key' in inspect.signature(build_merged_dataset).parameters
    print(f'[GroupedCV] data_loader={getattr(_dl, "__file__", "unknown")} supports_merge_envs_by_key={supports_merge_kw}')

    if merge_envs_by_key and supports_merge_kw:
        d = build_merged_dataset(ds_list, trait, env_feat_method=env_feat_method, load_geno=run_baselines,
                                 merge_envs_by_key=True)
    else:
        d = build_merged_dataset(ds_list, trait, env_feat_method=env_feat_method, load_geno=run_baselines)
        if merge_envs_by_key:
            d = _merge_env_rows_by_key_post(d)

    E = int(d['n_envs'])
    N = int(d['n_samples'])
    y = d['pheno']
    env_feats = d['env_feats']
    env_keys = d['envs']

    fk = finetune_kwargs or {}
    n_epochs = int(fk.get('n_epochs', 20))
    bsz = int(fk.get('batch_size', 64))
    lr = float(fk.get('lr_other', 5e-4))
    wd = float(fk.get('weight_decay', 0.0))
    env_dropout = float(fk.get('env_dropout', 0.0) or 0.0)
    objective = str(fk.get('objective', 'additive') or 'additive')

    splits = []
    if env_group_by == 'env':
        groups = np.array([k.split(':', 1)[1] if ':' in str(k) else str(k) for k in env_keys], dtype=object)
    else:
        groups = np.array(env_keys, dtype=object)
    gkf = GroupKFold(n_splits=min(int(n_splits), int(E)))
    for fold, (tr_e, te_e) in enumerate(gkf.split(np.arange(E), groups=groups)):
        splits.append((fold, tr_e, te_e))

    n_samples_list = [int(x) for x in (d.get('n_samples_list') or [])]
    ds_list_for_ids = list(d.get('datasets') or ds_list)
    offsets = np.cumsum([0] + n_samples_list).astype(int)
    sample_ids = []
    sample_datasets = []
    sample_local_index = []
    for i, ds in enumerate(ds_list_for_ids):
        n = int(n_samples_list[i]) if i < len(n_samples_list) else 0
        ids = load_sample_ids(ds) or []
        if len(ids) != n:
            ids = [f'{ds}_{j+1}' for j in range(n)]
        sample_ids.extend(ids)
        sample_datasets.extend([ds] * n)
        sample_local_index.extend(list(range(1, n + 1)))

    rows = []
    pred_rows = []

    def _append_pred_rows(model_name: str, fold_idx: int, env_key: str, y_true_1d: np.ndarray, y_pred_1d: np.ndarray):
        yt = np.asarray(y_true_1d, dtype=np.float32).reshape(-1)
        yp = np.asarray(y_pred_1d, dtype=np.float32).reshape(-1)
        m = np.isfinite(yt) & np.isfinite(yp)
        idx = np.where(m)[0]
        for j in idx:
            pred_rows.append({
                'cv_mode': cv_mode,
                'fold': int(fold_idx),
                'model': model_name,
                'env': str(env_key),
                'trait': trait,
                'dataset': sample_datasets[int(j)],
                'sample_id': sample_ids[int(j)],
                'sample_local_index': int(sample_local_index[int(j)]),
                'sample_global_index': int(j + 1),
                'y_true': float(yt[int(j)]),
                'y_pred': float(yp[int(j)]),
            })

    X_dosage = None
    if run_baselines:
        print('  [GroupedCV] 构建 dosage 基因型矩阵（供 GBLUP/GxEBLUP 使用）')
        X_dosage = _geno_onehot_to_dosage(d['geno'])
        X_dosage = _impute_nan_with_col_mean(X_dosage)

    for fold, tr_e, te_e in splits:
        print(f'\n[Fold {fold+1}/{len(splits)}] mode={cv_mode}')
        y_tr = y[tr_e]
        y_te = y[te_e]
        ef_tr = env_feats[tr_e]
        ef_te = env_feats[te_e]
        env_tr_keys = [env_keys[i] for i in tr_e]
        env_te_keys = [env_keys[i] for i in te_e]
        ds_counts = {}
        for ek in env_te_keys:
            ds = str(ek).split(':', 1)[0] if ':' in str(ek) else 'merged'
            ds_counts[ds] = ds_counts.get(ds, 0) + 1
        print(f'  test envs: {len(env_te_keys)} | by_dataset={ds_counts} | env_group_by={env_group_by} merge_envs_by_key={merge_envs_by_key}')

        # -------- deep model --------
        mt = str(model_type).lower().strip()
        if bool(run_deep) and mt in ('gxetransnet', 'deepgxe', 'geformer'):
            scaler = DataScaler()
            env_tr_s = scaler.fit_transform_env(ef_tr)
            y_tr_s = scaler.fit_transform_pheno(y_tr)
            env_te_s = scaler.transform_env(ef_te)

            temp = build_model_for_finetune(trait, mt, device, chunk_size=chunk_size)[0]

            def _infer_expected_env_dim(m):
                enc = getattr(m, 'env_enc', None)
                if enc is None:
                    return int(env_tr_s.shape[1])
                bb = getattr(enc, 'backbone', None)
                if bb is not None and len(bb) > 0 and hasattr(bb[0], 'in_features'):
                    return int(bb[0].in_features)
                net = getattr(enc, 'net', None)
                if net is not None and len(net) > 0 and hasattr(net[0], 'in_features'):
                    return int(net[0].in_features)
                return int(env_tr_s.shape[1])

            expected_env_dim = int(_infer_expected_env_dim(temp))
            if env_tr_s.shape[1] != expected_env_dim:
                if env_tr_s.shape[1] < expected_env_dim:
                    env_tr_s = np.pad(env_tr_s, ((0, 0), (0, expected_env_dim - env_tr_s.shape[1])), 'constant')
                else:
                    env_tr_s = env_tr_s[:, :expected_env_dim]
            if env_te_s.shape[1] != expected_env_dim:
                if env_te_s.shape[1] < expected_env_dim:
                    env_te_s = np.pad(env_te_s, ((0, 0), (0, expected_env_dim - env_te_s.shape[1])), 'constant')
                else:
                    env_te_s = env_te_s[:, :expected_env_dim]

            trainer = StreamingTrainer(temp.to(device), device=device)
            trainer.train_on_chunks(
                d['dataset'],
                env_tr_s,
                y_tr_s,
                n_samples=N,
                chunk_size=chunk_size,
                n_epochs=n_epochs,
                lr=lr,
                weight_decay=wd,
                batch_size=bsz,
                use_memmap=bool(fk.get('use_memmap', True)),
                build_memmap_if_missing=bool(fk.get('build_memmap_if_missing', True)),
                objective=objective,
                env_dropout=env_dropout,
            )
            if bool(fk.get('run_shap', False)) and int(fold) == int(fk.get('shap_fold', 0)):
                try:
                    from shap_analysis import run_shap_analysis
                    run_shap_analysis(
                        trainer.model,
                        trait=trait,
                        dataset_name=d['dataset'],
                        scaler=scaler,
                        env_feat_method=env_feat_method,
                        n_background=int(fk.get('shap_n_background', 50)),
                        n_explain=int(fk.get('shap_n_explain', 100)),
                        top_k=int(fk.get('shap_top_k', 100)),
                        device=device,
                        seed=int(fk.get('seed', 42)),
                        chunk_size=int(chunk_size),
                        chunk_id=(fk.get('shap_chunk_id', 0)),
                        expected_env_dim=int(expected_env_dim),
                        scale_geno=bool(fk.get('shap_scale_geno', False)),
                        prefer_gradient=bool(fk.get('shap_prefer_gradient', True)),
                        nsamples=int(fk.get('shap_nsamples', 200)),
                    )
                except Exception as e:
                    print(f'  [警告] SHAP 分析失败（不影响评估输出）：{e}')
            preds_s = dl_predict_streaming(
                trainer.model,
                d['dataset'],
                env_te_s,
                n_samples=N,
                chunk_size=chunk_size,
                device=device,
                batch_size=256,
                use_memmap=bool(fk.get('use_memmap', True)),
                build_memmap_if_missing=bool(fk.get('build_memmap_if_missing', True)),
            )
            preds = scaler.inverse_pheno(preds_s)

            # metrics per env in test part
            for ei, ek in enumerate(env_te_keys):
                m = compute_metrics(y_te[ei], preds[ei])
                rows.append({'cv_mode': cv_mode, 'fold': fold, 'model': mt,
                             'env': ek, 'trait': trait, **m})
                print(f'  [{mt}] {ek}: PCC={m["PCC"]:.4f} yp_std={m["yp_std"]:.6g} n_valid={m["n_valid"]}')
                _append_pred_rows(mt, fold, ek, y_te[ei], preds[ei])

        # -------- baselines --------
        if run_baselines:
            # GBLUP (geno-only): 使用训练部分的“跨环境均值表型”作为每个样本的训练标签
            y_tr_sample = np.nanmean(y_tr, axis=0).astype(np.float32, copy=False)  # (N,)
            mask = np.isfinite(y_tr_sample)
            if int(mask.sum()) >= 10:
                mg = GBLUP(h2=0.5)
                mg.fit(X_dosage[mask], y_tr_sample[mask])
                gblup_p = mg.predict(X_dosage).astype(np.float32, copy=False)  # (N,)
            else:
                gblup_p = np.full((N,), float(np.nanmean(y_tr_sample)), dtype=np.float32)
            for ei, ek in enumerate(env_te_keys):
                m = compute_metrics(y_te[ei], gblup_p)
                rows.append({'cv_mode': cv_mode, 'fold': fold, 'model': 'GBLUP',
                             'env': ek, 'trait': trait, **m})
                print(f'  [GBLUP] {ek}: PCC={m["PCC"]:.4f} yp_std={m["yp_std"]:.6g} n_valid={m["n_valid"]}')
                _append_pred_rows('GBLUP', fold, ek, y_te[ei], gblup_p)

            # GxEBLUP
            gxe = GxEBLUP(h2_g=0.4)
            gxe.fit(X_dosage, y_tr, env_tr_keys)
            gxe_p = gxe.predict(X_dosage, env_te_keys)
            for ei, ek in enumerate(env_te_keys):
                m = compute_metrics(y_te[ei], gxe_p[ei])
                rows.append({'cv_mode': cv_mode, 'fold': fold, 'model': 'GxEBLUP',
                             'env': ek, 'trait': trait, **m})
                print(f'  [GxEBLUP] {ek}: PCC={m["PCC"]:.4f} yp_std={m["yp_std"]:.6g} n_valid={m["n_valid"]}')
                _append_pred_rows('GxEBLUP', fold, ek, y_te[ei], gxe_p[ei])

            # RandomForest
            rf = RandomForestGxE(n_estimators=200)
            scaler2 = DataScaler()
            Xg = scaler2.fit_transform_geno(d['geno'])
            Xe = scaler2.fit_transform_env(ef_tr)
            Ytr_s = scaler2.fit_transform_pheno(y_tr)
            rf.fit(Xg, Xe, Ytr_s)
            Xe_te = scaler2.transform_env(ef_te)
            rf_p = scaler2.inverse_pheno(rf.predict(Xg, Xe_te))
            for ei, ek in enumerate(env_te_keys):
                m = compute_metrics(y_te[ei], rf_p[ei])
                rows.append({'cv_mode': cv_mode, 'fold': fold, 'model': 'RandomForest',
                             'env': ek, 'trait': trait, **m})
                print(f'  [RF] {ek}: PCC={m["PCC"]:.4f} yp_std={m["yp_std"]:.6g} n_valid={m["n_valid"]}')
                _append_pred_rows('RandomForest', fold, ek, y_te[ei], rf_p[ei])

    df = pd.DataFrame(rows)
    out = RESULT_DIR / f'grouped_cv_{trait}_{cv_mode}.csv'
    df.to_csv(out, index=False)
    print(f'\n[GroupedCV] 保存: {out}')

    df_pred = pd.DataFrame(pred_rows)
    out_pred = RESULT_DIR / f'grouped_cv_{trait}_{cv_mode}_predictions.csv'
    df_pred.to_csv(out_pred, index=False)
    print(f'[GroupedCV] 保存: {out_pred}')
    return df


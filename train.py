"""
train.py - 训练流程（流式加载版本）
阶段一：1144 数据集预训练
阶段二：419 数据集微调（迁移学习）
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data_loader import load_genotype_streaming, get_genotype_info, DataScaler, SAMPLE_COUNTS
from models import build_dl_model, count_parameters

SAVE_DIR = Path('./checkpoints')
SAVE_DIR.mkdir(exist_ok=True, parents=True)


def _default_model_kw(
        model_type: str,
        n_snps: int,
        geno_latent: int = 256,
        env_latent: int = 64,
        n_groups: int = 128,
        hidden_dims: Optional[List[int]] = None,
        n_heads: int = 4,
        n_attn_layers: int = 2,
        dropout: float = 0.1,
) -> Dict:
    mt = model_type.lower()
    actual_n_features = n_snps * 3
    safe_n_groups = min(n_groups, n_snps // 64 + 1)
    if mt == 'gxetransnet':
        safe_n_heads = int(n_heads)
        safe_layers = int(n_attn_layers)
        if n_snps >= 30000:
            safe_n_groups = min(int(safe_n_groups), 32)
            safe_n_heads = min(int(safe_n_heads), 2)
            safe_layers = min(int(safe_layers), 1)
        elif n_snps >= 15000:
            safe_n_groups = min(int(safe_n_groups), 64)
            safe_layers = min(int(safe_layers), 2)
        return dict(
            n_groups=safe_n_groups,
            dropout=dropout,
            n_heads=safe_n_heads,
            n_sa_layers=safe_layers,
            n_ca_layers=safe_layers,
        )
    if mt == 'deepgxe':
        return dict(
            geno_latent=min(geno_latent, actual_n_features),
            env_latent=env_latent,
            n_groups=safe_n_groups,
            dropout=dropout,
            hidden_dims=hidden_dims or [256, 128, 64],
        )
    if mt == 'geformer':
        return dict(
            geno_latent=min(geno_latent, actual_n_features),
            n_groups=safe_n_groups,
            dropout=dropout,
            n_heads=n_heads,
            n_attn_layers=n_attn_layers,
            hidden_dims=hidden_dims or [128, 64],
        )
    raise ValueError(f'未知模型类型: {model_type}')


def _infer_model_kw_from_instance(model: nn.Module, model_type: str) -> Dict:
    mt = model_type.lower()
    if mt == 'gxetransnet':
        n_heads = None
        try:
            n_heads = int(model.geno_enc.transformer.layers[0].self_attn.num_heads)
        except Exception:
            n_heads = 4
        return dict(
            n_groups=int(getattr(model.geno_enc, 'n_groups', 128)),
            token_dim=int(getattr(model.geno_enc, 'token_dim', 64)),
            n_heads=n_heads,
            n_sa_layers=int(len(getattr(model.geno_enc.transformer, 'layers', [])) or 2),
            n_ca_layers=int(len(getattr(model.cross_attn, 'attns', [])) or 2),
            env_hidden=int(getattr(model.env_enc, 'out_dim', 128)),
            dropout=0.1,
        )
    if mt == 'deepgxe':
        return dict(dropout=0.3)
    if mt == 'geformer':
        return dict(dropout=0.3)
    return {}


def build_model_for_pretrain(
        trait: str,
        model_type: str,
        device: str = 'cpu',
        chunk_size: int = 5000,
        model_kw: Optional[Dict] = None,
) -> Tuple[nn.Module, DataScaler]:
    """
    为加载预训练权重构建模型
    与pretrain_on_1144函数中使用的模型结构一致
    """
    from data_loader import load_env_raw, get_available_envs
    n_snps = chunk_size
    
    # 加载环境特征以获取env_dim
    # 统一使用1144数据集的环境特征维度，确保预训练和微调阶段一致
    try:
        envs = get_available_envs('1144', trait)
        if envs:
            env_raw = load_env_raw('1144', trait, envs[0])
            # 使用与实际数据处理相同的方法提取环境特征
            from data_loader import extract_env_features
            env_feat = extract_env_features(env_raw, method='stats')
            env_dim = env_feat.shape[0]
        else:
            # 如果没有找到环境，使用默认值
            env_dim = 20
    except Exception as e:
        print(f'警告: 加载1144环境特征失败: {e}')
        # 如果环境数据加载失败，使用默认值
        env_dim = 20
    
    kw = model_kw if model_kw is not None else _default_model_kw(model_type, n_snps)
    model = build_dl_model(model_type, n_snps, env_dim, **kw)
    model = model.to(device)
    
    # 创建一个空的scaler
    scaler = DataScaler()
    
    return model, scaler


def build_model_for_finetune(
        trait: str,
        model_type: str,
        device: str = 'cpu',
        chunk_size: int = 5000,
        model_kw: Optional[Dict] = None,
) -> Tuple[nn.Module, DataScaler]:
    """
    为加载微调权重构建模型
    与finetune_on_419函数中使用的模型结构一致
    """
    from data_loader import load_env_raw, get_available_envs
    n_snps = chunk_size
    
    # 加载环境特征以获取env_dim
    # 统一使用1144数据集的环境特征维度，确保预训练和微调阶段一致
    try:
        envs = get_available_envs('1144', trait)
        if envs:
            env_raw = load_env_raw('1144', trait, envs[0])
            # 使用与实际数据处理相同的方法提取环境特征
            from data_loader import extract_env_features
            env_feat = extract_env_features(env_raw, method='stats')
            env_dim = env_feat.shape[0]
        else:
            # 如果没有找到环境，使用默认值
            env_dim = 20
    except Exception as e:
        print(f'警告: 加载1144环境特征失败: {e}')
        # 如果环境数据加载失败，使用默认值
        env_dim = 20
    
    kw = model_kw if model_kw is not None else _default_model_kw(model_type, n_snps)
    model = build_dl_model(model_type, n_snps, env_dim, **kw)
    model = model.to(device)
    
    # 创建一个空的scaler
    scaler = DataScaler()
    
    return model, scaler


def load_model_from_checkpoint(ckpt_path: Path, device: str = 'cpu') -> Tuple[nn.Module, Dict]:
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
        model_state = checkpoint['model_state']
        model_type = checkpoint.get('model_type')
        env_dim = int(checkpoint.get('env_dim'))
        chunk_size = int(checkpoint.get('chunk_size'))
        kw = checkpoint.get('kw')
        if kw is None and str(model_type).lower() == 'gxetransnet':
            try:
                token_dim = None
                if 'geno_enc.snp_embed.weight' in model_state:
                    token_dim = int(model_state['geno_enc.snp_embed.weight'].shape[0])
                elif 'geno_enc.cls_token' in model_state:
                    token_dim = int(model_state['geno_enc.cls_token'].shape[-1])
                else:
                    token_dim = 64

                n_groups = 128
                if 'geno_enc.group_queries' in model_state:
                    n_groups = int(model_state['geno_enc.group_queries'].shape[1])
                if 'env_enc.film_head.weight' in model_state:
                    out_dim = int(model_state['env_enc.film_head.weight'].shape[0])
                    denom = int(2 * token_dim)
                    if denom > 0 and out_dim % denom == 0:
                        n_groups = int(out_dim // denom)

                env_hidden = int(model_state.get('env_enc.backbone.0.weight').shape[0]) if 'env_enc.backbone.0.weight' in model_state else 128
                n_sa_layers = len({k.split('.')[3] for k in model_state.keys()
                                   if k.startswith('geno_enc.transformer.layers.') and k.split('.')[3].isdigit()})
                n_ca_layers = len({k.split('.')[2] for k in model_state.keys()
                                   if k.startswith('cross_attn.attns.') and k.split('.')[2].isdigit()})
                kw = dict(
                    n_groups=n_groups,
                    token_dim=token_dim,
                    n_heads=4,
                    n_sa_layers=max(1, n_sa_layers) if n_sa_layers else 2,
                    n_ca_layers=max(1, n_ca_layers) if n_ca_layers else 2,
                    env_hidden=env_hidden,
                    dropout=0.1,
                )
            except Exception:
                kw = None
        if kw is None:
            kw = _default_model_kw(model_type, chunk_size)
        trait = checkpoint.get('trait')
        model = build_dl_model(model_type, chunk_size, env_dim, **kw).to(device)
        missing, unexpected = model.load_state_dict(model_state, strict=False)
        if missing or unexpected:
            print(f'警告: checkpoint与当前模型结构不完全一致: {ckpt_path}')
            if missing:
                print(f'  Missing keys: {missing}')
            if unexpected:
                print(f'  Unexpected keys: {unexpected}')
        meta = dict(model_type=model_type, env_dim=env_dim, chunk_size=chunk_size, kw=kw, trait=trait)
        return model, meta
    raise ValueError(f'不支持的checkpoint格式: {ckpt_path}')


# ============================================================
# Dataset - 修改为支持流式加载
# ============================================================
class PhenoDataset(Dataset):
    """将 (环境E, 样本N) 展开为独立样本，每条记录: (geno_i, env_j, pheno_ij)"""
    def __init__(self, geno: np.ndarray, env_feats: np.ndarray, pheno: np.ndarray):
        super().__init__()
        rg, re, ry = [], [], []
        E, N = pheno.shape
        for e in range(E):
            for n in range(N):
                y = pheno[e, n]
                if np.isnan(y):
                    continue
                rg.append(geno[n])
                re.append(env_feats[e])
                ry.append(y)
        self.geno = torch.tensor(np.stack(rg), dtype=torch.float32)
        self.env  = torch.tensor(np.stack(re), dtype=torch.float32)
        self.y    = torch.tensor(ry,            dtype=torch.float32)

    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.geno[i], self.env[i], self.y[i]


class StreamingPhenoDataset(Dataset):
    """
    【新增】流式版本的数据集，不预先加载所有基因型数据
    每次按需从文件中读取指定SNP范围的数据
    """
    def __init__(self, dataset_name: str, env_feats: np.ndarray, pheno: np.ndarray,
                 snp_start: int, snp_end: int, n_samples: int):
        """
        Args:
            dataset_name: 数据集名称
            env_feats: 环境特征 (E, env_dim)
            pheno: 表型数据 (E, N)
            snp_start: SNP起始索引
            snp_end: SNP结束索引
            n_samples: 样本数
        """
        super().__init__()
        self.dataset_name = dataset_name
        self.env_feats = env_feats
        self.pheno = pheno
        self.snp_start = snp_start
        self.snp_end = snp_end
        self.n_samples = n_samples
        self.E, self.N = pheno.shape

        # 收集有效样本索引（非NaN）
        self.valid_indices = []
        for e in range(self.E):
            for n in range(self.N):
                if not np.isnan(pheno[e, n]):
                    self.valid_indices.append((e, n))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        e, n = self.valid_indices[idx]

        # 【关键】动态读取指定范围的SNP数据
        # 这里需要实现从文件中读取指定SNP范围的函数
        # 简化版本：假设基因型数据已经按块处理，这里只返回索引
        # 实际使用时需要在外部循环中处理

        return e, n, self.env_feats[e], self.pheno[e, n]


class ChunkedGenoLoader:
    """
    【新增】分块基因型加载器，用于训练时逐块处理SNP
    """
    def __init__(
            self,
            dataset_name: str,
            n_samples: int,
            chunk_size: int = 1000,
            use_memmap: bool = True,
            build_memmap_if_missing: bool = True,
    ):
        self.dataset_name = dataset_name
        self.n_samples = n_samples
        self.chunk_size = chunk_size
        self.use_memmap = use_memmap
        self._mm = None
        self._n_snps = None
        self.geno_stream = None

        if use_memmap:
            from data_loader import get_genotype_memmap_path, build_genotype_memmap_cache
            p = get_genotype_memmap_path(dataset_name)
            if (not p.exists()) and build_memmap_if_missing:
                try:
                    print(f'[基因型读取] {dataset_name}: 构建memmap缓存 -> {p}')
                    p = build_genotype_memmap_cache(dataset_name)
                except Exception as e:
                    print(f'[基因型读取] {dataset_name}: 构建memmap失败，回退到流式读取: {e}')
                    p = None
            if p is not None and getattr(p, 'exists', lambda: False)():
                try:
                    self._mm = np.load(p, mmap_mode='r')
                    self._n_snps = int(self._mm.shape[1] // 3)
                    print(f'[基因型读取] {dataset_name}: 使用memmap缓存 ({self._mm.shape[0]} 样本, {self._n_snps} SNPs)')
                    try:
                        from data_loader import DATA_ROOT, _count_nonempty_lines, _get_genotype_n_samples_fast
                        geno_file = DATA_ROOT / dataset_name / f'{dataset_name}_genotype_matrix.txt'
                        if geno_file.exists():
                            n_samples_txt = int(_get_genotype_n_samples_fast(dataset_name))
                            n_snps_txt = int(_count_nonempty_lines(geno_file))
                            ok = (int(self._mm.shape[0]) == n_samples_txt) and (int(self._mm.shape[1]) == int(n_snps_txt * 3))
                            if not ok:
                                msg = (f'[基因型读取] {dataset_name}: 检测到memmap缓存与当前txt不一致，'
                                       f'memmap=({int(self._mm.shape[0])}样本,{int(self._mm.shape[1]//3)}SNP) '
                                       f'txt=({n_samples_txt}样本,{n_snps_txt}SNP)')
                                if build_memmap_if_missing:
                                    print(msg + '，将强制重建memmap缓存')
                                    self._mm = None
                                    self._n_snps = None
                                    p = build_genotype_memmap_cache(dataset_name, force=True)
                                    self._mm = np.load(p, mmap_mode='r')
                                    self._n_snps = int(self._mm.shape[1] // 3)
                                    print(f'[基因型读取] {dataset_name}: 重建后使用memmap缓存 ({self._mm.shape[0]} 样本, {self._n_snps} SNPs)')
                                else:
                                    print(msg + '，将回退到流式读取(txt)')
                                    self._mm = None
                                    self._n_snps = None
                    except Exception as e:
                        print(f'[基因型读取] {dataset_name}: memmap一致性检查失败（将继续使用memmap或回退）: {e}')
                except Exception as e:
                    print(f'[基因型读取] {dataset_name}: memmap加载失败，回退到流式读取: {e}')
                    self._mm = None
                    self._n_snps = None

        if self._mm is None:
            print(f'[基因型读取] {dataset_name}: 使用流式读取(txt)')
            self.geno_stream = load_genotype_streaming(dataset_name)

    def get_chunk_generator(self):
        """返回生成器，每次yield一个SNP块 (n_samples, chunk_size * 3)"""
        if self._mm is not None:
            total_cols = int(self._mm.shape[1])
            chunk_cols = int(self.chunk_size * 3)
            for col0 in range(0, total_cols, chunk_cols):
                col1 = min(total_cols, col0 + chunk_cols)
                chunk = self._mm[:, col0:col1]
                if chunk.shape[1] < chunk_cols:
                    pad = np.zeros((chunk.shape[0], chunk_cols - chunk.shape[1]), dtype=np.float32)
                    chunk = np.concatenate([np.asarray(chunk, dtype=np.float32), pad], axis=1)
                yield chunk, col0 // 3, min(self._n_snps, (col0 // 3) + self.chunk_size)
            return

        chunk_buffer = []
        chunk_idx = 0

        for snp_data in self.geno_stream:
            # snp_data shape: (n_samples, 3)
            chunk_buffer.append(snp_data)

            if len(chunk_buffer) >= self.chunk_size:
                # 合并当前chunk
                chunk_array = np.concatenate(chunk_buffer, axis=1)  # (n_samples, chunk_size * 3)
                yield chunk_array, chunk_idx, chunk_idx + len(chunk_buffer)
                chunk_buffer = []
                chunk_idx += self.chunk_size

        # 处理最后剩余的SNP
        if chunk_buffer:
            # 填充到chunk_size
            while len(chunk_buffer) < self.chunk_size:
                # 填充零向量
                pad_snp = np.zeros_like(chunk_buffer[0])
                chunk_buffer.append(pad_snp)
            # 合并当前chunk
            chunk_array = np.concatenate(chunk_buffer, axis=1)  # (n_samples, chunk_size * 3)
            yield chunk_array, chunk_idx, chunk_idx + len(chunk_buffer)


class MultiDatasetChunkedGenoLoader:
    def __init__(
            self,
            dataset_names: List[str],
            n_samples_list: List[int],
            chunk_size: int = 1000,
            use_memmap: bool = True,
            build_memmap_if_missing: bool = True,
    ):
        if len(dataset_names) <= 0:
            raise ValueError('dataset_names 不能为空')
        if len(dataset_names) != len(n_samples_list):
            raise ValueError('dataset_names 与 n_samples_list 长度不一致')
        self.dataset_names = [str(x) for x in dataset_names]
        self.n_samples_list = [int(x) for x in n_samples_list]
        self.chunk_size = int(chunk_size)
        self.use_memmap = bool(use_memmap)
        self.build_memmap_if_missing = bool(build_memmap_if_missing)
        self.loaders = [
            ChunkedGenoLoader(
                dn, ns, chunk_size=self.chunk_size,
                use_memmap=self.use_memmap,
                build_memmap_if_missing=self.build_memmap_if_missing,
            )
            for dn, ns in zip(self.dataset_names, self.n_samples_list)
        ]
        if any(getattr(ld, '_mm', None) is None for ld in self.loaders):
            raise RuntimeError(f'多数据集拼接读取需要memmap缓存可用: {self.dataset_names}')

        self._mms = [ld._mm for ld in self.loaders]
        self._n_snps = int(min(int(mm.shape[1] // 3) for mm in self._mms))
        self.n_samples_total = int(sum(self.n_samples_list))

    def get_chunk_generator(self):
        total_cols = int(min(int(mm.shape[1]) for mm in self._mms))
        chunk_cols = int(self.chunk_size * 3)
        for col0 in range(0, total_cols, chunk_cols):
            col1 = min(total_cols, col0 + chunk_cols)
            chunks = []
            for mm in self._mms:
                c = mm[:, col0:col1]
                if c.shape[1] < chunk_cols:
                    pad = np.zeros((c.shape[0], chunk_cols - c.shape[1]), dtype=np.float32)
                    c = np.concatenate([np.asarray(c, dtype=np.float32), pad], axis=1)
                else:
                    c = np.asarray(c, dtype=np.float32)
                chunks.append(c)
            out = np.concatenate(chunks, axis=0)
            yield out, col0 // 3, min(self._n_snps, (col0 // 3) + self.chunk_size)


class StreamingTrainer:
    """
    【新增】流式训练器，支持逐块加载SNP进行训练
    """
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self._optimizer = None
        self._optimizer_cfg = None

    def train_on_chunks(
            self,
            dataset_name: str,
            env_feats: np.ndarray,
            pheno: np.ndarray,
            n_samples: int,
            chunk_size: int = 1000,
            n_epochs: int = 50,
            lr: float = 1e-3,
            weight_decay: float = 0.0,
            batch_size: int = 32,
            max_chunks: Optional[int] = None,
            geno_chunks: Optional[List[np.ndarray]] = None,
            use_memmap: bool = True,
            build_memmap_if_missing: bool = True,
            objective: str = 'additive',
            env_dropout: float = 0.0,
            loss_scale: float = 1.0,
            reuse_optimizer: bool = False,
    ):
        """
        逐块训练模型，每次只加载一部分SNP

        Args:
            dataset_name: 数据集名称
            env_feats: 环境特征 (E, env_dim)
            pheno: 表型数据 (E, N)
            n_samples: 样本数
            chunk_size: 每次处理的SNP数量
            n_epochs: 训练轮数
            lr: 学习率
            batch_size: 批次大小
        """
        loader = None
        if geno_chunks is None:
            ds = str(dataset_name)
            if '+' in ds:
                parts = [p.strip() for p in ds.split('+') if p.strip()]
                if len(parts) <= 1:
                    raise ValueError(f'无效 dataset_name: {dataset_name}')
                ns_list = []
                for p in parts:
                    if p not in SAMPLE_COUNTS:
                        raise ValueError(f'未知数据集样本数: {p}')
                    ns_list.append(int(SAMPLE_COUNTS[p]))
                if int(sum(ns_list)) != int(n_samples):
                    raise ValueError(f'n_samples 与拼接数据集样本数不一致: n_samples={n_samples} sum={sum(ns_list)}')
                loader = MultiDatasetChunkedGenoLoader(
                    parts, ns_list, chunk_size=chunk_size,
                    use_memmap=use_memmap,
                    build_memmap_if_missing=build_memmap_if_missing,
                )
            else:
                loader = ChunkedGenoLoader(
                    dataset_name, n_samples, chunk_size,
                    use_memmap=use_memmap,
                    build_memmap_if_missing=build_memmap_if_missing,
                )

        e_idx, n_idx = np.where(~np.isnan(pheno))
        if len(e_idx) == 0:
            raise ValueError('表型全为NaN，无法训练')
        y_np = pheno[e_idx, n_idx].astype(np.float32, copy=False)
        env_np = env_feats[e_idx].astype(np.float32, copy=False)

        loss_scale = float(loss_scale if loss_scale is not None else 1.0)
        if loss_scale <= 0.0:
            loss_scale = 1.0

        opt_cfg = (float(lr), float(weight_decay))
        if bool(reuse_optimizer) and (self._optimizer is not None) and (self._optimizer_cfg == opt_cfg):
            optimizer = self._optimizer
        else:
            optimizer = AdamW(self.model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
            if bool(reuse_optimizer):
                self._optimizer = optimizer
                self._optimizer_cfg = opt_cfg
        objective_norm = str(objective).lower().strip()
        if objective_norm == '':
            objective_norm = 'additive'
        if objective_norm == 'standard':
            objective_norm = 'mse'
        if objective_norm in ('pcc-batch', 'pcc_batch', 'pccglobal', 'pcc_global'):
            objective_norm = 'pcc_global'
        if objective_norm in ('pccenv', 'pcc_env', 'pcc-by-env', 'pcc_by_env'):
            objective_norm = 'pcc_env'
        if objective_norm == 'pcc':
            objective_norm = 'pcc_env'
        criterion = nn.MSELoss() if objective_norm in ('mse',) else None
        X_env = torch.from_numpy(env_np).to(self.device, non_blocking=True)
        y = torch.from_numpy(y_np).to(self.device, non_blocking=True)
        n_obs = int(y.shape[0])
        n_batches = max(1, (n_obs + batch_size - 1) // batch_size)
        amp_enabled = (str(self.device).startswith('cuda') and torch.cuda.is_available())
        env_dropout = float(env_dropout or 0.0)
        if env_dropout < 0.0:
            env_dropout = 0.0
        if env_dropout > 1.0:
            env_dropout = 1.0

        def _maybe_drop_env(batch_e: torch.Tensor) -> torch.Tensor:
            if env_dropout <= 0.0:
                return batch_e
            if not torch.is_grad_enabled():
                return batch_e
            keep = (torch.rand((batch_e.shape[0], 1), device=batch_e.device) >= env_dropout).to(batch_e.dtype)
            return batch_e * keep

        def _model_forward(batch_g: torch.Tensor, batch_e: torch.Tensor, chunk_id: int) -> torch.Tensor:
            batch_e = _maybe_drop_env(batch_e)
            if amp_enabled:
                from torch.cuda.amp import autocast
                with autocast():
                    try:
                        out = self.model(batch_g, batch_e, chunk_id=chunk_id)
                    except TypeError as e:
                        msg = str(e)
                        if 'chunk_id' in msg and 'unexpected keyword argument' in msg:
                            out = self.model(batch_g, batch_e)
                        else:
                            raise
            else:
                try:
                    out = self.model(batch_g, batch_e, chunk_id=chunk_id)
                except TypeError as e:
                    msg = str(e)
                    if 'chunk_id' in msg and 'unexpected keyword argument' in msg:
                        out = self.model(batch_g, batch_e)
                    else:
                        raise
            return out

        def _train_one_chunk(geno_chunk: np.ndarray, chunk_id: int) -> float:
            X_geno_np = geno_chunk[n_idx].astype(np.float32, copy=False)
            loss_sum = 0.0
            if objective_norm == 'pcc_env':
                env_ids_np = e_idx.astype(np.int64, copy=False)
                env_unique = np.unique(env_ids_np)
                env_obs = {int(ei): np.flatnonzero(env_ids_np == int(ei)) for ei in env_unique.tolist()}
                for _ in range(n_batches):
                    ei = int(np.random.choice(env_unique))
                    pool = env_obs[ei]
                    if pool.size >= batch_size:
                        idx_np = np.random.choice(pool, size=batch_size, replace=False)
                    else:
                        idx_np = np.random.choice(pool, size=batch_size, replace=True)
                    idx = torch.as_tensor(idx_np, device=self.device, dtype=torch.long)
                    batch_g = torch.from_numpy(X_geno_np[idx_np]).to(self.device, non_blocking=True)
                    batch_e = X_env.index_select(0, idx)
                    batch_y = y.index_select(0, idx)

                    optimizer.zero_grad()
                    pred = _model_forward(batch_g, batch_e, chunk_id=chunk_id).float()
                    yp = pred - torch.mean(pred)
                    yt = batch_y - torch.mean(batch_y)
                    cov = torch.mean(yp * yt)
                    stdp = torch.sqrt(torch.mean(yp * yp) + 1e-8)
                    stdt = torch.sqrt(torch.mean(yt * yt) + 1e-8)
                    corr = cov / (stdp * stdt + 1e-8)
                    loss = (1.0 - corr) * loss_scale
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.item())
                    del batch_g
            else:
                perm = np.random.permutation(n_obs)
                for bi in range(n_batches):
                    idx_np = perm[bi * batch_size:(bi + 1) * batch_size]
                    idx = torch.as_tensor(idx_np, device=self.device, dtype=torch.long)
                    batch_g = torch.from_numpy(X_geno_np[idx_np]).to(self.device, non_blocking=True)
                    batch_e = X_env.index_select(0, idx)
                    batch_y = y.index_select(0, idx)

                    optimizer.zero_grad()
                    pred = _model_forward(batch_g, batch_e, chunk_id=chunk_id).float()
                    if objective_norm == 'pcc_global':
                        yp = pred - torch.mean(pred)
                        yt = batch_y - torch.mean(batch_y)
                        cov = torch.mean(yp * yt)
                        stdp = torch.sqrt(torch.mean(yp * yp) + 1e-8)
                        stdt = torch.sqrt(torch.mean(yt * yt) + 1e-8)
                        corr = cov / (stdp * stdt + 1e-8)
                        loss = (1.0 - corr) * loss_scale
                    else:
                        loss = criterion(pred, batch_y) * loss_scale
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.item())
                    del batch_g
            del X_geno_np
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return loss_sum / n_batches

        def _accumulate_pred_sum(
                pred_sum: torch.Tensor,
                X_geno_np_all: np.ndarray,
                chunk_id: int,
        ) -> None:
            for s in range(0, n_obs, batch_size):
                bg = torch.from_numpy(X_geno_np_all[s:s + batch_size]).to(self.device, non_blocking=True)
                be = X_env[s:s + batch_size]
                pred_sum[s:s + bg.shape[0]] += _model_forward(bg, be, chunk_id=chunk_id).float()
                del bg
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if geno_chunks is not None:
            chunks = geno_chunks
            if len(chunks) == 0:
                raise ValueError('geno_chunks 为空，无法训练')
            n_total = len(chunks)
            for epoch in range(n_epochs):
                if max_chunks is not None:
                    order = np.arange(min(int(max_chunks), n_total))
                else:
                    order = np.random.permutation(n_total)
                used = int(len(order))
                if used <= 0:
                    raise ValueError('没有生成任何基因型chunk，无法训练')
                if objective_norm == 'additive':
                    self.model.eval()
                    with torch.no_grad():
                        pred_sum = torch.zeros((n_obs,), device=self.device, dtype=torch.float32)
                        for ci in order:
                            geno_chunk = chunks[int(ci)]
                            X_geno_np = geno_chunk[n_idx].astype(np.float32, copy=False)
                            _accumulate_pred_sum(pred_sum, X_geno_np, chunk_id=int(ci))
                        pred_mean = pred_sum / float(used)
                        residual = (pred_mean - y).detach()
                        mse = float(torch.mean(residual ** 2).item())
                    self.model.eval()
                    optimizer.zero_grad()
                    for ci in order:
                        geno_chunk = chunks[int(ci)]
                        X_geno_np = geno_chunk[n_idx].astype(np.float32, copy=False)
                        for s in range(0, n_obs, batch_size):
                            bg = torch.from_numpy(X_geno_np[s:s + batch_size]).to(self.device, non_blocking=True)
                            be = X_env[s:s + batch_size]
                            br = residual[s:s + batch_size]
                            p = _model_forward(bg, be, chunk_id=int(ci)).float()
                            loss = (2.0 / float(used)) * torch.mean(br * p) * loss_scale
                            loss.backward()
                            del bg, p
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                    optimizer.step()
                    with torch.no_grad():
                        pred_std = float(torch.std(pred_mean).item())
                    print(f'Epoch {epoch + 1}/{n_epochs}, MSE: {mse:.4f} pred_std: {pred_std:.6g}')
                else:
                    loss_epoch = 0.0
                    for ci in order:
                        loss_epoch += _train_one_chunk(chunks[int(ci)], chunk_id=int(ci))
                    print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {loss_epoch / max(1, len(order)):.4f}')
            return self.model

        if loader is None:
            raise ValueError('内部错误: loader为空')

        if isinstance(loader, MultiDatasetChunkedGenoLoader):
            mm = None
            total_cols = int(min(int(m.shape[1]) for m in loader._mms))
            chunk_cols = int(chunk_size * 3)
            n_chunks = int((total_cols + chunk_cols - 1) // chunk_cols)
            for epoch in range(n_epochs):
                if max_chunks is not None:
                    order = np.arange(min(int(max_chunks), n_chunks))
                else:
                    order = np.random.permutation(n_chunks)
                used = int(len(order))
                if used <= 0:
                    raise ValueError('没有生成任何基因型chunk，无法训练')
                if objective_norm == 'additive':
                    self.model.eval()
                    with torch.no_grad():
                        pred_sum = torch.zeros((n_obs,), device=self.device, dtype=torch.float32)
                        for ci in order:
                            col0 = int(ci) * chunk_cols
                            col1 = min(total_cols, col0 + chunk_cols)
                            chunks = []
                            for m in loader._mms:
                                c = m[:, col0:col1]
                                if c.shape[1] < chunk_cols:
                                    pad = np.zeros((c.shape[0], chunk_cols - c.shape[1]), dtype=np.float32)
                                    c = np.concatenate([np.asarray(c, dtype=np.float32), pad], axis=1)
                                else:
                                    c = np.asarray(c, dtype=np.float32)
                                chunks.append(c)
                            geno_chunk = np.concatenate(chunks, axis=0)
                            X_geno_np = np.asarray(geno_chunk, dtype=np.float32)[n_idx]
                            _accumulate_pred_sum(pred_sum, X_geno_np, chunk_id=int(ci))
                        pred_mean = pred_sum / float(used)
                        residual = (pred_mean - y).detach()
                        mse = float(torch.mean(residual ** 2).item())
                    self.model.eval()
                    optimizer.zero_grad()
                    for ci in order:
                        col0 = int(ci) * chunk_cols
                        col1 = min(total_cols, col0 + chunk_cols)
                        chunks = []
                        for m in loader._mms:
                            c = m[:, col0:col1]
                            if c.shape[1] < chunk_cols:
                                pad = np.zeros((c.shape[0], chunk_cols - c.shape[1]), dtype=np.float32)
                                c = np.concatenate([np.asarray(c, dtype=np.float32), pad], axis=1)
                            else:
                                c = np.asarray(c, dtype=np.float32)
                            chunks.append(c)
                        geno_chunk = np.concatenate(chunks, axis=0)
                        X_geno_np = np.asarray(geno_chunk, dtype=np.float32)[n_idx]
                        for s in range(0, n_obs, batch_size):
                            bg = torch.from_numpy(X_geno_np[s:s + batch_size]).to(self.device, non_blocking=True)
                            be = X_env[s:s + batch_size]
                            br = residual[s:s + batch_size]
                            p = _model_forward(bg, be, chunk_id=int(ci)).float()
                            loss = (2.0 / float(used)) * torch.mean(br * p)
                            loss.backward()
                            del bg, p
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                    optimizer.step()
                    with torch.no_grad():
                        pred_std = float(torch.std(pred_mean).item())
                    print(f'Epoch {epoch + 1}/{n_epochs}, MSE: {mse:.4f} pred_std: {pred_std:.6g}')
                else:
                    loss_epoch = 0.0
                    used2 = 0
                    for ci in order:
                        col0 = int(ci) * chunk_cols
                        col1 = min(total_cols, col0 + chunk_cols)
                        chunks = []
                        for m in loader._mms:
                            c = m[:, col0:col1]
                            if c.shape[1] < chunk_cols:
                                pad = np.zeros((c.shape[0], chunk_cols - c.shape[1]), dtype=np.float32)
                                c = np.concatenate([np.asarray(c, dtype=np.float32), pad], axis=1)
                            else:
                                c = np.asarray(c, dtype=np.float32)
                            chunks.append(c)
                        geno_chunk = np.concatenate(chunks, axis=0)
                        loss_epoch += _train_one_chunk(geno_chunk, chunk_id=int(ci))
                        used2 += 1
                    if used2 <= 0:
                        raise ValueError('没有生成任何基因型chunk，无法训练')
                    print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {loss_epoch / used2:.4f}')
            return self.model

        if getattr(loader, '_mm', None) is None:
            if n_epochs > 1:
                print('警告: 当前为txt流式读取，无法对同一份基因型数据重复多轮epoch，将自动使用 n_epochs=1')
            loss_epoch = 0.0
            chunk_count = 0
            for geno_chunk, start, _ in loader.get_chunk_generator():
                cid = int((start or 0) // chunk_size)
                loss_epoch += _train_one_chunk(geno_chunk, chunk_id=cid)
                chunk_count += 1
                if max_chunks is not None and chunk_count >= max_chunks:
                    break
            if chunk_count <= 0:
                raise ValueError('没有生成任何基因型chunk，无法训练')
            print(f'Epoch 1/1, Loss: {loss_epoch / chunk_count:.4f}')
            return self.model

        mm = loader._mm
        total_cols = int(mm.shape[1])
        chunk_cols = int(chunk_size * 3)
        n_chunks = int((total_cols + chunk_cols - 1) // chunk_cols)

        for epoch in range(n_epochs):
            if max_chunks is not None:
                order = np.arange(min(int(max_chunks), n_chunks))
            else:
                order = np.random.permutation(n_chunks)
            used = int(len(order))
            if used <= 0:
                raise ValueError('没有生成任何基因型chunk，无法训练')
            if objective_norm == 'additive':
                self.model.eval()
                with torch.no_grad():
                    pred_sum = torch.zeros((n_obs,), device=self.device, dtype=torch.float32)
                    for ci in order:
                        col0 = int(ci) * chunk_cols
                        col1 = min(total_cols, col0 + chunk_cols)
                        geno_chunk = mm[:, col0:col1]
                        if geno_chunk.shape[1] < chunk_cols:
                            pad = np.zeros((geno_chunk.shape[0], chunk_cols - geno_chunk.shape[1]), dtype=np.float32)
                            geno_chunk = np.concatenate([np.asarray(geno_chunk, dtype=np.float32), pad], axis=1)
                        X_geno_np = np.asarray(geno_chunk, dtype=np.float32)[n_idx]
                        _accumulate_pred_sum(pred_sum, X_geno_np, chunk_id=int(ci))
                    pred_mean = pred_sum / float(used)
                    residual = (pred_mean - y).detach()
                    mse = float(torch.mean(residual ** 2).item())
                self.model.eval()
                optimizer.zero_grad()
                for ci in order:
                    col0 = int(ci) * chunk_cols
                    col1 = min(total_cols, col0 + chunk_cols)
                    geno_chunk = mm[:, col0:col1]
                    if geno_chunk.shape[1] < chunk_cols:
                        pad = np.zeros((geno_chunk.shape[0], chunk_cols - geno_chunk.shape[1]), dtype=np.float32)
                        geno_chunk = np.concatenate([np.asarray(geno_chunk, dtype=np.float32), pad], axis=1)
                    X_geno_np = np.asarray(geno_chunk, dtype=np.float32)[n_idx]
                    for s in range(0, n_obs, batch_size):
                        bg = torch.from_numpy(X_geno_np[s:s + batch_size]).to(self.device, non_blocking=True)
                        be = X_env[s:s + batch_size]
                        br = residual[s:s + batch_size]
                        p = _model_forward(bg, be, chunk_id=int(ci)).float()
                        loss = (2.0 / float(used)) * torch.mean(br * p) * loss_scale
                        loss.backward()
                        del bg, p
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                with torch.no_grad():
                    pred_std = float(torch.std(pred_mean).item())
                print(f'Epoch {epoch + 1}/{n_epochs}, MSE: {mse:.4f} pred_std: {pred_std:.6g}')
            else:
                loss_epoch = 0.0
                used2 = 0
                for ci in order:
                    col0 = int(ci) * chunk_cols
                    col1 = min(total_cols, col0 + chunk_cols)
                    geno_chunk = mm[:, col0:col1]
                    if geno_chunk.shape[1] < chunk_cols:
                        pad = np.zeros((geno_chunk.shape[0], chunk_cols - geno_chunk.shape[1]), dtype=np.float32)
                        geno_chunk = np.concatenate([np.asarray(geno_chunk, dtype=np.float32), pad], axis=1)
                    loss_epoch += _train_one_chunk(geno_chunk, chunk_id=int(ci))
                    used2 += 1
                if used2 <= 0:
                    raise ValueError('没有生成任何基因型chunk，无法训练')
                print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {loss_epoch / used2:.4f}')

        return self.model


# ============================================================
# 训练/验证循环 - 保持不变
# ============================================================
def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    
    # 使用混合精度训练
    from torch.cuda.amp import autocast, GradScaler
    scaler = GradScaler(enabled=device == 'cuda')
    
    for g, e, y in loader:
        g, e, y = g.to(device), e.to(device), y.to(device)
        optimizer.zero_grad()
        
        with autocast(enabled=device == 'cuda'):
            loss = criterion(model(g, e), y)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def _eval_epoch(model, loader, criterion, device):
    model.eval()
    total = 0.0
    for g, e, y in loader:
        g, e, y = g.to(device), e.to(device), y.to(device)
        total += criterion(model(g, e), y).item() * len(y)
    return total / len(loader.dataset)


# ============================================================
# 阶段一：1144 预训练 - 【修改】使用流式加载
# ============================================================
def pretrain_on_1144(
        trait: str,
        model_type: str = 'gxetransnet',
        max_snps: Optional[int] = None,  # 保持None，加载所有SNP
        geno_latent: int = 256,
        env_latent: int = 64,
        n_groups: int = 128,
        hidden_dims: Optional[List[int]] = None,
        n_heads: int = 4,
        n_attn_layers: int = 2,
        dropout: float = 0.1,
        batch_size: int = 32,  # 减小batch_size
        n_epochs: int = 100,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        val_ratio: float = 0.1,
        patience: int = 15,
        device: str = 'cpu',
        env_feat_method: str = 'stats',
        seed: int = 42,
        chunk_size: int = 5000,  # 增大chunk_size，充分利用服务器的984GiB内存
) -> Tuple[nn.Module, DataScaler, Dict]:
    """
    1144预训练 - 使用所有SNP，流式处理
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f'\n[阶段一] 1144预训练(所有SNP) | trait={trait} | model={model_type}')

    from data_loader import get_available_envs, load_phenotype, load_env_raw, extract_env_features, get_genotype_info, \
        load_genotype_streaming

    n_samples = SAMPLE_COUNTS['1144']

    # 获取基因型信息（所有SNP）
    n_samples_geno, total_snps = get_genotype_info('1144')
    print(f'  总SNP数: {total_snps}')
    print(f'  总特征数: {total_snps * 3}')

    # 获取环境特征和表型
    envs = get_available_envs('1144', trait)

    if not envs:
        raise ValueError(f'[1144/{trait}] 没有找到环境文件')

    # 加载环境特征和表型
    env_feat = None
    pheno = None
    for env_key in envs:
        pheno_tmp = load_phenotype('1144', trait, env_key)
        env_raw = load_env_raw('1144', trait, env_key)
        if pheno_tmp is not None and env_raw is not None:
            pheno = pheno_tmp
            env_feat = extract_env_features(env_raw, method='stats')  # 统一使用stats方法
            print(f'  使用环境: {env_key}')
            print(f'  环境特征维度: {env_feat.shape[0]}')
            break

    if pheno is None or env_feat is None:
        raise ValueError(f'[1144/{trait}] 无法加载环境或表型数据')

    # 标准化
    scaler = DataScaler()
    env_s = scaler.fit_transform_env(env_feat.reshape(1, -1))
    pheno_s = scaler.fit_transform_pheno(pheno.reshape(1, -1)).flatten()

    # 检查有效样本
    valid_mask = ~np.isnan(pheno_s)
    if not valid_mask.any():
        raise ValueError(f'[1144/{trait}] 没有有效表型数据')

    pheno_s = pheno_s[valid_mask]
    n_valid_samples = len(pheno_s)
    print(f'  有效样本数: {n_valid_samples}/{len(pheno)}')

    # 构建模型 - 使用实际SNP数量
    # 由于使用流式训练，每次只处理部分SNP，所以使用chunk_size作为模型的SNP数
    # 这样可以确保模型输入维度与实际输入匹配
    n_snps = chunk_size
    actual_n_features = n_snps * 3  # 每个SNP有3个特征
    env_dim = env_s.shape[1]

    print(f'  模型输入: n_snps={n_snps}, n_features={actual_n_features}, env_dim={env_dim}')
    kw = _default_model_kw(
        model_type,
        n_snps,
        geno_latent=geno_latent,
        env_latent=env_latent,
        n_groups=n_groups,
        hidden_dims=hidden_dims,
        n_heads=n_heads,
        n_attn_layers=n_attn_layers,
        dropout=dropout,
    )

    print(f'  模型参数: {kw}')

    # 构建模型
    model = build_dl_model(model_type, n_snps, env_dim, **kw).to(device)
    print(f'  参数量: {count_parameters(model):,}')

    # 使用流式训练处理所有SNP
    from data_loader import load_genotype_streaming

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    # 流式训练：逐SNP块训练
    snp_buffer = []
    buffer_size = chunk_size  # 每批处理的SNP数量

    print(f'\n开始流式训练 (每次处理 {buffer_size} 个SNP)...')

    for snp_idx, snp_data in enumerate(load_genotype_streaming('1144')):
        # snp_data shape: (n_samples, 3)
        snp_buffer.append(snp_data)

        # 当buffer满了时，进行训练
        if len(snp_buffer) >= buffer_size:
            # 合并当前buffer中的SNP
            chunk_geno = np.concatenate(snp_buffer, axis=1)  # (n_samples, buffer_size * 3)

            # 只取有效样本
            chunk_geno = chunk_geno[valid_mask]

            # 准备环境特征
            env_repeated = np.repeat(env_s, n_valid_samples, axis=0)

            # 训练
            model.train()
            total_loss = 0

            # 分批训练
            for i in range(0, n_valid_samples, batch_size):
                batch_g = torch.tensor(chunk_geno[i:i + batch_size], dtype=torch.float32).to(device)
                batch_e = torch.tensor(env_repeated[i:i + batch_size], dtype=torch.float32).to(device)
                batch_y = torch.tensor(pheno_s[i:i + batch_size], dtype=torch.float32).to(device)

                optimizer.zero_grad()
                pred = model(batch_g, batch_e)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # 清空buffer
            snp_buffer = []

            if (snp_idx + 1) % (buffer_size * 10) == 0:
                print(
                    f'  已处理 {snp_idx + 1}/{total_snps} SNPs, Loss: {total_loss / (n_valid_samples // batch_size + 1):.4f}')

    # 处理最后剩余的SNP（如果有）
    if snp_buffer:
        # 填充到buffer_size
        while len(snp_buffer) < buffer_size:
            # 填充零向量
            pad_snp = np.zeros_like(snp_buffer[0])
            snp_buffer.append(pad_snp)
        # 合并当前buffer中的SNP
        chunk_geno = np.concatenate(snp_buffer, axis=1)  # (n_samples, buffer_size * 3)

        # 只取有效样本
        chunk_geno = chunk_geno[valid_mask]

        # 准备环境特征
        env_repeated = np.repeat(env_s, n_valid_samples, axis=0)

        # 训练
        model.train()
        total_loss = 0

        # 分批训练
        for i in range(0, n_valid_samples, batch_size):
            batch_g = torch.tensor(chunk_geno[i:i + batch_size], dtype=torch.float32).to(device)
            batch_e = torch.tensor(env_repeated[i:i + batch_size], dtype=torch.float32).to(device)
            batch_y = torch.tensor(pheno_s[i:i + batch_size], dtype=torch.float32).to(device)

            optimizer.zero_grad()
            pred = model(batch_g, batch_e)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f'  已处理剩余 {len(snp_buffer)} 个SNP, Loss: {total_loss / (n_valid_samples // batch_size + 1):.4f}')

    print(f'  流式训练完成')

    # 保存模型
    ckpt = SAVE_DIR / f'pretrain_1144_{model_type}_{trait}_chunk{chunk_size}_env{env_dim}.pt'
    torch.save({
        'model_state': model.state_dict(),
        'model_type': model_type,
        'n_features': actual_n_features,
        'env_dim': env_dim,
        'chunk_size': chunk_size,
        'kw': kw,
        'trait': trait,
    }, ckpt)
    print(f'  预训练权重保存: {ckpt}')

    return model.cpu(), scaler, {}


# ============================================================
# 阶段二：419 微调 - 【修改】使用流式加载
# ============================================================
def finetune_on_419(
        pretrained_model: nn.Module,
        pretrain_scaler: DataScaler,
        trait: str,
        model_type: str = 'gxetransnet',
        max_snps: Optional[int] = None,
        batch_size: int = 128,
        n_epochs: int = 30,
        lr_geno: float = 1e-5,  # 减小学习率，避免过快收敛
        lr_other: float = 1e-4,  # 减小学习率，避免过快收敛
        weight_decay: float = 1e-3,  # 增加正则化，避免过拟合
        val_ratio: float = 0.15,
        patience: int = 15,
        freeze_epochs: int = 5,  # 减少冻结 epoch 数
        device: str = 'cpu',
        env_feat_method: str = 'stats',
        seed: int = 42,
        chunk_size: int = 5000,  # 使用与预训练阶段相同的chunk_size
        use_memmap: bool = True,
        build_memmap_if_missing: bool = True,
        env_dropout: float = 0.0,
        aux_1144_weight: float = 0.0,
        aux_1144_max_chunks: int = 1,
        include_locs: Optional[List[str]] = None,
        objective: str = 'additive',
) -> Tuple[nn.Module, DataScaler, Dict]:
    """
    【修改】419微调 - 流式加载版本
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f'\n[阶段二] 419微调(流式) | trait={trait} | model={model_type}')

    from data_loader import get_available_envs, load_phenotype, load_env_raw, extract_env_features

    n_samples = 419  # 419数据集固定样本数
    envs = get_available_envs('419', trait)
    if include_locs is not None:
        inc = {str(x).upper() for x in include_locs if str(x).strip()}
        if inc:
            envs = [e for e in envs if str(e).split('_')[0].upper() in inc]

    if not envs:
        raise ValueError(f'[419/{trait}] 没有找到环境文件')

    # 加载所有环境的环境特征和表型
    env_feats = []
    phenos = []
    valid_envs = []

    for env_key in envs:
        pheno = load_phenotype('419', trait, env_key)
        env_raw = load_env_raw('419', trait, env_key)
        if pheno is not None and env_raw is not None and len(pheno) == n_samples:
            env_feat = extract_env_features(env_raw, env_feat_method)
            env_feats.append(env_feat)
            phenos.append(pheno)
            valid_envs.append(env_key)

    if not env_feats:
        raise ValueError(f'[419/{trait}] 无有效环境数据')

    env_feats = np.stack(env_feats)
    phenos = np.stack(phenos)

    # 标准化
    scaler = DataScaler()
    scaler.geno_scaler = pretrain_scaler.geno_scaler
    env_s = scaler.fit_transform_env(env_feats)
    pheno_s = scaler.fit_transform_pheno(phenos)

    # 划分训练/验证环境
    E = len(valid_envs)
    eidx = np.random.RandomState(seed).permutation(E)
    nve = max(1, int(E * val_ratio))
    ve, te = eidx[:nve], eidx[nve:]

    env_train = env_s[te]
    env_val = env_s[ve]
    pheno_train = pheno_s[te]
    pheno_val = pheno_s[ve]

    print(f'  环境数={E} | 训练环境={len(te)} 验证环境={len(ve)}')

    total_snps = int(max_snps) if max_snps is not None else None

    model = pretrained_model.to(device)

    # 【关键】使用流式训练器进行微调
    trainer = StreamingTrainer(model, device)

    aux_1144_weight = float(aux_1144_weight or 0.0)
    aux_1144_max_chunks = int(aux_1144_max_chunks or 0)
    if aux_1144_weight > 0.0 and aux_1144_max_chunks < 1:
        aux_1144_max_chunks = 1

    if aux_1144_weight <= 0.0:
        model = trainer.train_on_chunks(
            '419', env_train, pheno_train, n_samples,
            chunk_size=chunk_size, n_epochs=n_epochs,
            lr=lr_other, batch_size=batch_size,
            weight_decay=weight_decay,
            max_chunks=None if max_snps is None else int(np.ceil(max_snps / chunk_size)),
            use_memmap=use_memmap,
            build_memmap_if_missing=build_memmap_if_missing,
            objective=objective,
            env_dropout=float(env_dropout or 0.0),
        )
    else:
        env_aux = np.zeros((1, int(env_train.shape[1])), dtype=np.float32)
        from data_loader import get_available_envs, load_phenotype
        envs_1144 = get_available_envs('1144', trait)
        if not envs_1144:
            raise ValueError(f'[1144/{trait}] 没有找到环境文件，无法进行辅助监督')
        y1144 = load_phenotype('1144', trait, envs_1144[0])
        if y1144 is None or int(len(y1144)) != int(SAMPLE_COUNTS['1144']):
            raise ValueError(f'[1144/{trait}] 表型加载失败或样本数不一致')
        y1144 = y1144.astype(np.float32, copy=False)
        mask = ~np.isnan(y1144)
        if int(mask.sum()) < 10:
            raise ValueError(f'[1144/{trait}] 有效表型太少，无法进行辅助监督')
        mu = float(np.nanmean(y1144))
        sd = float(np.nanstd(y1144))
        if sd <= 0.0:
            sd = 1.0
        y1144_s = ((y1144 - mu) / sd).reshape(1, -1).astype(np.float32, copy=False)

        for ep in range(int(n_epochs)):
            trainer.train_on_chunks(
                '419',
                env_train,
                pheno_train,
                n_samples=n_samples,
                chunk_size=chunk_size,
                n_epochs=1,
                lr=lr_other,
                weight_decay=weight_decay,
                batch_size=batch_size,
                max_chunks=None if max_snps is None else int(np.ceil(max_snps / chunk_size)),
                use_memmap=use_memmap,
                build_memmap_if_missing=build_memmap_if_missing,
                objective=objective,
                env_dropout=float(env_dropout or 0.0),
                reuse_optimizer=True,
            )
            trainer.train_on_chunks(
                '1144',
                env_aux,
                y1144_s,
                n_samples=int(SAMPLE_COUNTS['1144']),
                chunk_size=chunk_size,
                n_epochs=1,
                lr=lr_other,
                weight_decay=weight_decay,
                batch_size=min(int(batch_size), 64),
                max_chunks=int(aux_1144_max_chunks),
                use_memmap=use_memmap,
                build_memmap_if_missing=build_memmap_if_missing,
                objective='standard',
                env_dropout=1.0,
                loss_scale=float(aux_1144_weight),
                reuse_optimizer=True,
            )
        model = trainer.model

    # 保存模型
    env_dim = env_s.shape[1]
    loc_tag = None
    if include_locs is not None:
        inc = [str(x).upper() for x in include_locs if str(x).strip()]
        if inc:
            loc_tag = '_'.join(sorted(set(inc)))
    suffix = f'_locs{loc_tag}' if loc_tag else ''
    ckpt = SAVE_DIR / f'finetune_419_{model_type}_{trait}_chunk{chunk_size}_env{env_dim}{suffix}.pt'
    torch.save({
        'model_state': model.state_dict(),
        'model_type': model_type,
        'n_snps': total_snps,
        'env_dim': env_dim,
        'chunk_size': chunk_size,
        'kw': _infer_model_kw_from_instance(model, model_type),
        'trait': trait,
        'include_locs': include_locs,
    }, ckpt)
    print(f'  微调权重保存: {ckpt}')

    return model.cpu(), scaler, {}


# ============================================================
# 便捷入口 - 【修改】添加流式参数
# ============================================================
def train_full_pipeline(
        trait: str,
        model_type: str = 'gxetransnet',
        device: str = 'cpu',
        pretrain_kwargs: Optional[Dict] = None,
        finetune_kwargs: Optional[Dict] = None,
        chunk_size: int = 500,  # 【新增】流式加载块大小
) -> Tuple[nn.Module, DataScaler]:
    pk = pretrain_kwargs or {}
    fk = finetune_kwargs or {}

    # 【修改】传入chunk_size参数
    pk['chunk_size'] = chunk_size
    fk['chunk_size'] = chunk_size

    fk_train = dict(fk)
    fk_train.pop('residual_gxeblup', None)
    fk_train.pop('debug_max_chunks', None)
    fk_train.pop('debug_max_chunks_predict', None)

    temp_model, _ = build_model_for_pretrain(trait, model_type, device, chunk_size=chunk_size)
    env_dim = temp_model.env_enc.backbone[0].in_features
    pretrain_path = SAVE_DIR / f'pretrain_1144_{model_type}_{trait}_chunk{chunk_size}_env{env_dim}.pt'
    legacy_pretrain_path = SAVE_DIR / f'pretrain_1201_{model_type}_{trait}_chunk{chunk_size}_env{env_dim}.pt'
    if (not pretrain_path.exists()) and legacy_pretrain_path.exists():
        pretrain_path = legacy_pretrain_path
    loc_tag = None
    if fk_train.get('include_locs') is not None:
        inc = [str(x).upper() for x in (fk_train.get('include_locs') or []) if str(x).strip()]
        if inc:
            loc_tag = '_'.join(sorted(set(inc)))
    suffix = f'_locs{loc_tag}' if loc_tag else ''
    finetune_path = SAVE_DIR / f'finetune_419_{model_type}_{trait}_chunk{chunk_size}_env{env_dim}{suffix}.pt'

    if pretrain_path.exists():
        try:
            m_pt, _ = load_model_from_checkpoint(pretrain_path, device=device)
            s_pt = DataScaler()
        except Exception as e:
            print(f'警告: 预训练权重加载失败，将重新预训练: {pretrain_path} | {e}')
            m_pt, s_pt, _ = pretrain_on_1144(trait, model_type=model_type, device=device, **pk)
    else:
        m_pt, s_pt, _ = pretrain_on_1144(trait, model_type=model_type, device=device, **pk)

    if finetune_path.exists():
        try:
            m_ft, _ = load_model_from_checkpoint(finetune_path, device=device)
            from data_loader import build_trait_dataset
            d419 = build_trait_dataset('419', trait, env_feat_method=fk.get('env_feat_method', 'stats'), load_geno=False)
            s_ft = DataScaler()
            s_ft.fit_transform_env(d419['env_feats'])
            s_ft.fit_transform_pheno(d419['pheno'])
        except Exception as e:
            print(f'警告: 微调权重加载失败，将重新微调: {finetune_path} | {e}')
            m_ft, s_ft, _ = finetune_on_419(
                m_pt, s_pt, trait, model_type=model_type, device=device, **fk_train
            )
    else:
        m_ft, s_ft, _ = finetune_on_419(
            m_pt, s_pt, trait, model_type=model_type, device=device, **fk_train
        )

    return m_ft.cpu(), s_ft

if __name__ == '__main__':
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'设备: {DEVICE}')

    # 【修改】使用较小的chunk_size防止内存爆炸
    model, scaler = train_full_pipeline(
        'SI', model_type='gxetransnet', device=DEVICE,
        pretrain_kwargs=dict(n_epochs=50, chunk_size=300),
        finetune_kwargs=dict(n_epochs=50, chunk_size=300),
        chunk_size=300  # 每次处理300个SNP
    )
    print('训练完成！')

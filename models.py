"""
models.py
主模型: GxETransNet  对比模型: DeepGXE, GEFormer, GBLUP, GxEBLUP, RandomForestGxE
"""
import numpy as np
from typing import List, Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin


def _mlp_head(in_dim: int, hidden_dims: List[int], dropout: float = 0.1) -> nn.Sequential:
    layers, prev = [], in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===========================================================
# 主模型组件
# ===========================================================

class SNPGroupAttention(nn.Module):
    """SNP分组线性映射 + 多头自注意力 + CLS token"""
    def __init__(self, n_snps, n_groups=128, token_dim=64, n_heads=4, n_sa_layers=2, dropout=0.1, max_chunk_ids: int = 4096):
        super().__init__()
        n_groups = min(n_groups, n_snps)
        self.n_groups, self.token_dim = n_groups, token_dim
        self.n_snps = int(n_snps)
        self.snp_embed = nn.Linear(3, token_dim)
        self.pos_embed = nn.Embedding(self.n_snps, token_dim)
        self.chunk_embed = nn.Embedding(int(max_chunk_ids), token_dim)
        self.group_queries = nn.Parameter(torch.randn(1, n_groups, token_dim) * 0.02)
        self.group_attn = nn.MultiheadAttention(token_dim, n_heads, dropout=dropout, batch_first=True)
        self.token_norm = nn.LayerNorm(token_dim)
        enc = nn.TransformerEncoderLayer(token_dim, n_heads, token_dim*2, dropout, 'gelu',
                                         batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc, n_sa_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.out_dim = token_dim

    def forward(self, x, chunk_id: Optional[torch.Tensor] = None):
        B = x.shape[0]
        x = x.view(B, self.n_snps, 3)
        snp_tokens = self.snp_embed(x)
        pos = torch.arange(self.n_snps, device=x.device)
        snp_tokens = snp_tokens + self.pos_embed(pos).unsqueeze(0)
        if chunk_id is None:
            cid = torch.zeros((B,), device=x.device, dtype=torch.long)
        else:
            if not torch.is_tensor(chunk_id):
                cid = torch.full((B,), int(chunk_id), device=x.device, dtype=torch.long)
            else:
                cid = chunk_id.to(device=x.device, dtype=torch.long)
                if cid.ndim == 0:
                    cid = cid.expand(B)
                elif cid.ndim == 1 and cid.shape[0] != B:
                    cid = cid.expand(B)
        snp_tokens = snp_tokens + self.chunk_embed(cid % self.chunk_embed.num_embeddings).unsqueeze(1)
        q = self.group_queries.expand(B, -1, -1)
        t, _ = self.group_attn(q, snp_tokens, snp_tokens)
        t = self.token_norm(t)
        t = torch.cat([self.cls_token.expand(B, -1, -1), t], 1)
        t = self.transformer(t)
        return t[:, 0], t[:, 1:]


class EnvFiLMEncoder(nn.Module):
    """环境MLP -> FiLM参数(gamma,beta) + 跨模态query向量"""
    def __init__(self, env_dim, token_dim, n_groups, hidden=128, dropout=0.1):
        super().__init__()
        self.token_dim, self.n_groups = token_dim, n_groups
        self.backbone = nn.Sequential(
            nn.Linear(env_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.film_head   = nn.Linear(hidden, 2 * n_groups * token_dim)
        self.global_head = nn.Linear(hidden, token_dim)
        self.out_dim = hidden

    def forward(self, env):
        h    = self.backbone(env)
        film = self.film_head(h).view(env.shape[0], self.n_groups, 2 * self.token_dim)
        gamma = film[..., :self.token_dim] + 1.0
        beta  = film[..., self.token_dim:]
        return gamma, beta, self.global_head(h), h


class GxECrossAttention(nn.Module):
    """多层跨模态注意力: env_query x geno_tokens"""
    def __init__(self, token_dim, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        mk = lambda: nn.MultiheadAttention(token_dim, n_heads, dropout=dropout, batch_first=True)
        ml = lambda: nn.LayerNorm(token_dim)
        mf = lambda: nn.Sequential(nn.Linear(token_dim, token_dim*2), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(token_dim*2, token_dim))
        self.attns    = nn.ModuleList([mk() for _ in range(n_layers)])
        self.norms_q  = nn.ModuleList([ml() for _ in range(n_layers)])
        self.norms_kv = nn.ModuleList([ml() for _ in range(n_layers)])
        self.ffs      = nn.ModuleList([mf() for _ in range(n_layers)])
        self.ff_norms = nn.ModuleList([ml() for _ in range(n_layers)])

    def forward(self, q, kv):
        q = q.unsqueeze(1)
        for attn, nq, nkv, ff, nff in zip(self.attns, self.norms_q, self.norms_kv, self.ffs, self.ff_norms):
            a, _ = attn(nq(q), nkv(kv), nkv(kv))
            q = q + a
            q = q + ff(nff(q))
        return q.squeeze(1)


class GxETransNet(nn.Module):
    """
    主模型 GxETransNet
    ----------------------------------------------------------
    geno -> SNPGroupAttention -> (cls_g, group_tokens)
    env  -> EnvFiLMEncoder   -> gamma, beta, env_q, env_h
    FiLM: modulated = gamma * group_tokens + beta  (显式 GxE)
    cross_out = GxECrossAttention(env_q, modulated)
    fused = gate([cls_g | cross_out | env_h]) * [cls_g | cross_out | env_h]
    y = pred_head(fused)
    ----------------------------------------------------------
    优势:
      SNP分组自注意力  > 纯MLP压缩(DeepGXE)
      FiLM乘性GxE调制 > 简单concat(DeepGXE)
      跨模态注意力     > 单次cross-attn(GEFormer)
      门控残差融合头   > 普通MLP头
    """
    def __init__(self, n_snps, env_dim, n_groups=128, token_dim=64, n_heads=4,
                 n_sa_layers=2, n_ca_layers=2, env_hidden=128, dropout=0.1):
        super().__init__()
        self.geno_enc   = SNPGroupAttention(n_snps, n_groups, token_dim, n_heads, n_sa_layers, dropout)
        ag              = self.geno_enc.n_groups
        self.env_enc    = EnvFiLMEncoder(env_dim, token_dim, ag, env_hidden, dropout)
        self.cross_attn = GxECrossAttention(token_dim, n_heads, n_ca_layers, dropout)
        fd = token_dim + token_dim + env_hidden
        self.gate      = nn.Sequential(nn.Linear(fd, fd), nn.Sigmoid())
        self.pred_head = nn.Sequential(
            nn.Linear(fd, fd//2), nn.LayerNorm(fd//2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(fd//2, fd//4), nn.LayerNorm(fd//4), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(fd//4, 1))

    def forward(self, geno, env, chunk_id: Optional[torch.Tensor] = None):
        cls_g, gtok        = self.geno_enc(geno, chunk_id=chunk_id)
        gamma, beta, eq, eh = self.env_enc(env)
        mod       = gamma * gtok + beta
        cross_out = self.cross_attn(eq, mod)
        fused     = torch.cat([cls_g, cross_out, eh], -1)
        fused     = self.gate(fused) * fused
        return self.pred_head(fused).squeeze(-1)

    def get_geno_embedding(self, geno, chunk_id: Optional[torch.Tensor] = None):
        cls_g, _ = self.geno_enc(geno, chunk_id=chunk_id)
        return cls_g


# ===========================================================
# 对比模型
# ===========================================================

class GenotypeEncoder(nn.Module):
    def __init__(self, n_snps, latent_dim=256, n_groups=512, dropout=0.3):
        super().__init__()
        n_groups = min(n_groups, n_snps)
        # 每个SNP有3个特征，所以输入维度是n_snps * 3
        input_dim = n_snps * 3
        self.stage1 = nn.Sequential(
            nn.Linear(input_dim, n_groups), nn.BatchNorm1d(n_groups), nn.GELU(), nn.Dropout(dropout))
        self.stage2 = nn.Sequential(
            nn.Linear(n_groups, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(), nn.Dropout(dropout*0.5))
        self.out_dim = latent_dim
    def forward(self, x): return self.stage2(self.stage1(x))


class EnvironmentEncoder(nn.Module):
    def __init__(self, env_dim, latent_dim=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(env_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.out_dim = latent_dim
    def forward(self, x): return self.net(x)


class DeepGXE(nn.Module):
    """对比模型: 两塔concat+MLP"""
    def __init__(self, n_snps, env_dim, geno_latent=256, env_latent=64,
                 n_groups=512, hidden_dims=None, dropout=0.3):
        super().__init__()
        hidden_dims = hidden_dims or [256, 128, 64]
        self.geno_enc = GenotypeEncoder(n_snps, geno_latent, n_groups, dropout)
        self.env_enc  = EnvironmentEncoder(env_dim, env_latent, dropout*0.4)
        self.pred     = _mlp_head(geno_latent+env_latent, hidden_dims, dropout*0.4)
    def forward(self, geno, env):
        return self.pred(torch.cat([self.geno_enc(geno), self.env_enc(env)], -1)).squeeze(-1)
    def get_geno_embedding(self, geno): return self.geno_enc(geno)


class GEFormer(nn.Module):
    """对比模型: env-query cross-attention"""
    def __init__(self, n_snps, env_dim, geno_latent=256, n_groups=512,
                 n_heads=4, n_attn_layers=2, hidden_dims=None, dropout=0.3):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        assert geno_latent % n_heads == 0
        self.geno_enc    = GenotypeEncoder(n_snps, geno_latent, n_groups, dropout)
        self.env_enc     = EnvironmentEncoder(env_dim, geno_latent, dropout*0.4)
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(geno_latent, n_heads, dropout=dropout*0.4, batch_first=True)
            for _ in range(n_attn_layers)])
        self.attn_norms  = nn.ModuleList([nn.LayerNorm(geno_latent) for _ in range(n_attn_layers)])
        self.pred        = _mlp_head(geno_latent*2, hidden_dims, dropout*0.4)
    def forward(self, geno, env):
        g = self.geno_enc(geno)
        q = self.env_enc(env).unsqueeze(1)
        k = v = g.unsqueeze(1)
        out = q
        for attn, norm in zip(self.attn_layers, self.attn_norms):
            a, _ = attn(out, k, v)
            out  = norm(a + out)
        return self.pred(torch.cat([g, out.squeeze(1)], -1)).squeeze(-1)


class GBLUP(BaseEstimator, RegressorMixin):
    """对比模型: 基因组BLUP"""
    def __init__(self, h2=0.5):
        self.h2 = h2
        self.mu_ = self.alpha_ = self.X_train_ = None
    def _grm(self, X):
        p = X.mean(0)/2; Z = X-2*p; d = 2*np.sum(p*(1-p)) or 1.0
        return Z@Z.T/d
    def _grm_cross(self, Xte, Xtr):
        p = Xtr.mean(0)/2; d = 2*np.sum(p*(1-p)) or 1.0
        return (Xte-2*p)@(Xtr-2*p).T/d
    def fit(self, X, y):
        self.mu_ = float(np.nanmean(y))
        K = self._grm(X); lam = (1-self.h2)/max(self.h2, 1e-6)
        A = K + lam*np.eye(len(y))
        try: Ainv = np.linalg.inv(A)
        except: Ainv = np.linalg.pinv(A)
        self.alpha_ = Ainv@(y-self.mu_); self.X_train_ = X.copy()
        return self
    def predict(self, X_test):
        return self.mu_ + self._grm_cross(X_test, self.X_train_)@self.alpha_


class GxEBLUP(BaseEstimator, RegressorMixin):
    """对比模型: 分环境GBLUP"""
    def __init__(self, h2_g=0.4):
        self.h2_g = h2_g
        self.models_: Dict[str, GBLUP] = {}
        self.global_mean_ = 0.0
    def fit(self, X, Y, env_keys):
        self.global_mean_ = float(np.nanmean(Y))
        self.models_ = {}
        for i, ek in enumerate(env_keys):
            mask = ~np.isnan(Y[i])
            if mask.sum() < 10: continue
            m = GBLUP(h2=self.h2_g); m.fit(X[mask], Y[i][mask])
            self.models_[ek] = m
        return self
    def predict(self, X_test, env_keys_test):
        preds = []
        for ek in env_keys_test:
            if ek in self.models_:
                p = self.models_[ek].predict(X_test)
            else:
                ps = [m.predict(X_test) for m in self.models_.values()]
                p  = np.mean(ps, 0) if ps else np.full(len(X_test), self.global_mean_)
            preds.append(p)
        return np.stack(preds, 0)


class RandomForestGxE(BaseEstimator, RegressorMixin):
    """对比模型: 随机森林 [geno;env] 拼接"""
    def __init__(self, n_estimators=200, max_features='sqrt',
                 min_samples_leaf=3, n_jobs=-1, random_state=42):
        self.n_estimators = n_estimators; self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf; self.n_jobs = n_jobs
        self.random_state = random_state
        self.model_ = None
    def fit(self, X_geno, env_feats, pheno):
        recs, labs = [], []
        for e in range(pheno.shape[0]):
            for n in range(pheno.shape[1]):
                y = pheno[e, n]
                if np.isnan(y): continue
                recs.append(np.concatenate([X_geno[n], env_feats[e]]))
                labs.append(y)
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators, max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf, n_jobs=self.n_jobs,
            random_state=self.random_state)
        self.model_.fit(np.stack(recs), np.array(labs, np.float32))
        return self
    def predict(self, X_geno_test, env_feats_test):
        M = len(X_geno_test)
        return np.stack([
            self.model_.predict(
                np.concatenate([X_geno_test, np.tile(env_feats_test[e], (M, 1))], 1))
            for e in range(len(env_feats_test))], 0)
    @property
    def feature_importances_(self):
        if self.model_ is None: raise RuntimeError('模型尚未训练')
        return self.model_.feature_importances_


# ===========================================================
# 工厂函数
# ===========================================================
def build_dl_model(model_type: str, n_snps: int, env_dim: int, **kw) -> nn.Module:
    """
    构建深度学习模型。
    model_type: 'gxetransnet'(主模型) | 'deepgxe' | 'geformer'
    """
    mt = model_type.lower()
    if mt == 'gxetransnet':
        return GxETransNet(
            n_snps=n_snps, env_dim=env_dim,
            n_groups=kw.get('n_groups', 128),
            token_dim=kw.get('token_dim', 64),
            n_heads=kw.get('n_heads', 4),
            n_sa_layers=kw.get('n_sa_layers', 2),
            n_ca_layers=kw.get('n_ca_layers', 2),
            env_hidden=kw.get('env_hidden', 128),
            dropout=kw.get('dropout', 0.1),
        )
    elif mt == 'deepgxe':
        return DeepGXE(
            n_snps=n_snps, env_dim=env_dim,
            geno_latent=kw.get('geno_latent', 256),
            env_latent=kw.get('env_latent', 64),
            n_groups=kw.get('n_groups', 512),
            hidden_dims=kw.get('hidden_dims', [256, 128, 64]),
            dropout=kw.get('dropout', 0.3),
        )
    elif mt == 'geformer':
        return GEFormer(
            n_snps=n_snps, env_dim=env_dim,
            geno_latent=kw.get('geno_latent', 256),
            n_groups=kw.get('n_groups', 512),
            n_heads=kw.get('n_heads', 4),
            n_attn_layers=kw.get('n_attn_layers', 2),
            hidden_dims=kw.get('hidden_dims', [128, 64]),
            dropout=kw.get('dropout', 0.3),
        )
    else:
        raise ValueError(f'未知模型类型: {model_type}，可选: gxetransnet / deepgxe / geformer')

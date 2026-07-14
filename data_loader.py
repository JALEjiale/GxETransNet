"""
data_loader.py - 数据加载模块（修复版）
数据集说明：
- 1144数据集：2018年河南安阳(AY)，1144个基因型，单环境
- 419数据集：2014/2015年6个地点(AY/DH/JZ/CZ/YC/XJ)，419个基因型，多环境
- 100数据集：2018/2019年3个地点(AY/XJ/KT)，100个基因型，多环境

基因型格式：每行是一个样本，每列是一个SNP的独热编码（3个值）
例如：1.0,0.0,0.0 表示 AA
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler
import os

# 数据根目录配置
# 请根据实际环境修改此路径
DATA_ROOT = Path(os.environ.get('GXE_DATA_ROOT', r'/home/lijiale/data'))

# 测试模式：当数据不存在时生成随机数据
TEST_MODE = os.environ.get('GXE_TEST_MODE', '0').strip().lower() in ('1', 'true', 'yes')

# 基因型数据缓存
_genotype_cache = {}
_genotype_n_samples_cache = {}


def _count_nonempty_lines(path: Path) -> int:
    n = 0
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def get_genotype_memmap_path(dataset_name: str) -> Path:
    cache_dir = DATA_ROOT / dataset_name / 'cache'
    cache_dir.mkdir(exist_ok=True, parents=True)
    return cache_dir / f'{dataset_name}_genotype.float32.npy'


def build_genotype_memmap_cache(
        dataset_name: str,
        force: bool = False,
        chunk_size_snps: int = 2000,
) -> Path:
    """
    将 {dataset}_genotype_matrix.txt 转换为二进制 numpy memmap 文件，显著加速后续训练/预测读取。

    输出文件:
      DATA_ROOT/{dataset}/cache/{dataset}_genotype.float32.npy

    形状:
      (n_samples, n_snps * 3)
    """
    geno_file = DATA_ROOT / dataset_name / f'{dataset_name}_genotype_matrix.txt'
    if not geno_file.exists():
        raise FileNotFoundError(f'基因型文件不存在: {geno_file}')

    out = get_genotype_memmap_path(dataset_name)
    if out.exists() and not force:
        return out

    n_samples = _get_genotype_n_samples_fast(dataset_name)
    n_snps = _count_nonempty_lines(geno_file)
    if n_snps <= 0:
        raise ValueError(f'基因型文件无有效SNP行: {geno_file}')

    from numpy.lib.format import open_memmap

    mm = open_memmap(out, mode='w+', dtype=np.float32, shape=(n_samples, n_snps * 3))

    col = 0
    buf = []
    for snp in load_genotype_streaming(dataset_name):
        buf.append(snp)
        if len(buf) >= chunk_size_snps:
            chunk = np.concatenate(buf, axis=1)
            mm[:, col:col + chunk.shape[1]] = chunk
            col += int(chunk.shape[1])
            buf = []

    if buf:
        chunk = np.concatenate(buf, axis=1)
        mm[:, col:col + chunk.shape[1]] = chunk
        col += int(chunk.shape[1])

    if col != n_snps * 3:
        raise ValueError(f'写入列数不一致: 写入={col}, 期望={n_snps * 3}')

    mm.flush()
    return out


def get_cached_genotype(dataset_name):
    """获取缓存的基因型数据，如果不存在则加载并缓存"""
    if dataset_name not in _genotype_cache:
        print(f'[缓存] 加载 {dataset_name} 基因型数据')
        geno = load_genotype(dataset_name)
        _genotype_cache[dataset_name] = geno
    else:
        print(f'[缓存] 使用 {dataset_name} 缓存的基因型数据')
    return _genotype_cache[dataset_name]


def _get_genotype_n_samples_fast(dataset_name: str) -> int:
    if dataset_name in _genotype_n_samples_cache:
        return _genotype_n_samples_cache[dataset_name]
    geno_file = DATA_ROOT / dataset_name / f'{dataset_name}_genotype_matrix.txt'
    if not geno_file.exists():
        if TEST_MODE:
            n = SAMPLE_COUNTS.get(dataset_name, 100)
            _genotype_n_samples_cache[dataset_name] = n
            return n
        raise FileNotFoundError(f'未找到基因型文件: {geno_file}')
    with open(geno_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ',' in line:
                arr = np.fromstring(line.replace(',', ' '), sep=' ', dtype=np.float32)
                n = int(arr.size // 3) if arr.size >= 3 else 0
            else:
                n = len(line.split())
            if n <= 0:
                break
            _genotype_n_samples_cache[dataset_name] = n
            return n
    raise ValueError(f'无法从基因型文件推断样本数: {geno_file}')


def load_sample_ids(dataset_name: str) -> Optional[List[str]]:
    possible = [
        DATA_ROOT / dataset_name / 'sample_ids.txt',
        DATA_ROOT / dataset_name / 'samples.txt',
        DATA_ROOT / dataset_name / 'ids.txt',
    ]
    for p in possible:
        if p.exists():
            with open(p, 'r') as f:
                ids = [line.strip() for line in f if line.strip()]
            if ids:
                return ids
    return None

# 各数据集的性状列表
TRAITS = {
    '100':  ['BPP', 'BW', 'FD', 'FL', 'FS', 'FWPB', 'GP', 'LP', 'LU', 'M', 'SBno', 'SBnode', 'SI'],
    '419':  ['BPP', 'BW', 'FD', 'FL', 'FS', 'FWPB', 'GP', 'LP', 'LU', 'M', 'SBno', 'SBnode', 'SI'],
    '1144': ['BPP', 'BW', 'FL', 'FS', 'GP', 'LP', 'LU', 'M', 'SBno', 'SI'],
}

# 数据集样本数映射
SAMPLE_COUNTS = {
    '100': 100,
    '419': 419,
    '1144': 1144
}

# 419数据集地点列表
LOCS_419 = ['AY', 'DH', 'JZ', 'CZ', 'YC', 'XJ']
YEARS_419 = ['14', '15']

# 100数据集地点和年份
LOCS_100 = ['AY', 'XJ', 'KT']
YEARS_100 = ['18', '19']


# ============================================================
# 1. 基因型加载（修正版 - 处理 SNP行 × 样本列 格式）
# ============================================================
def get_genotype_info(dataset_name: str) -> Tuple[int, int]:
    """
    获取基因型文件的基本信息（不加载数据）

    Args:
        dataset_name: '100' | '419' | '1144'

    Returns:
        (n_samples, n_snps): 样本数和SNP数
    """
    geno_file = DATA_ROOT / dataset_name / f'{dataset_name}_genotype_matrix.txt'

    if not geno_file.exists():
        if TEST_MODE:
            # 测试模式：返回模拟数据的维度
            n_samples = SAMPLE_COUNTS.get(dataset_name, 100)
            # 模拟SNP数
            if dataset_name == '1144':
                n_snps = 1000  # 模拟1000个SNP
            elif dataset_name == '419':
                n_snps = 800   # 模拟800个SNP
            else:
                n_snps = 500   # 模拟500个SNP
            print(f'[测试模式] {dataset_name}: {n_samples} 样本, {n_snps} SNPs')
            return n_samples, n_snps
        raise FileNotFoundError(
            f'未找到基因型文件: {geno_file}\n'
            f'请设置环境变量 GXE_DATA_ROOT 指向数据根目录，或设置 GXE_TEST_MODE=1 进入测试模式。'
        )

    # 读取第一行确定样本数（列数）
    with open(geno_file, 'r') as f:
        first_line = f.readline().strip()
        n_samples = len(first_line.split())

    # 计算总SNP数（行数）
    with open(geno_file, 'r') as f:
        n_snps = sum(1 for line in f if line.strip())

    print(f'[基因型信息] {dataset_name}: {n_samples} 样本, {n_snps} SNPs')

    return n_samples, n_snps


def load_genotype_streaming(dataset_name: str, max_snps: Optional[int] = None):
    """
    流式加载基因型矩阵，生成器版本，每次返回一个SNP的完整数据。

    数据格式：每行是一个SNP，每列是一个样本
    每个单元格：'1.0,0.0,0.0' (独热编码)

    输出格式：生成器每次yield一个 (n_samples, 3) 的数组，表示一个SNP在所有样本上的3个特征值

    Args:
        dataset_name: '100' | '419' | '1144'
        max_snps: 截取前 N 个 SNP（None=全部）

    Yields:
        ndarray shape (n_samples, 3), dtype float32
    """
    geno_file = DATA_ROOT / dataset_name / f'{dataset_name}_genotype_matrix.txt'

    if not geno_file.exists():
        if TEST_MODE:
            # 测试模式：生成随机SNP数据
            n_samples, total_snps = get_genotype_info(dataset_name)
            if max_snps is not None:
                total_snps = min(total_snps, max_snps)
            
            print(f'[测试模式] 生成 {total_snps} 个SNP的随机数据')
            
            for snp_idx in range(total_snps):
                # 生成随机独热编码
                snp_array = np.zeros((n_samples, 3), dtype=np.float32)
                for i in range(n_samples):
                    # 随机选择AA、Aa、aa或NaN
                    rand = np.random.rand()
                    if rand < 0.33:
                        snp_array[i] = [1.0, 0.0, 0.0]  # AA
                    elif rand < 0.66:
                        snp_array[i] = [0.0, 1.0, 0.0]  # Aa
                    elif rand < 0.99:
                        snp_array[i] = [0.0, 0.0, 1.0]  # aa
                    else:
                        snp_array[i] = [0.0, 0.0, 0.0]  # NaN
                
                if (snp_idx + 1) % 100 == 0:
                    print(f'  已生成 {snp_idx + 1}/{total_snps} 个SNP...')
                
                yield snp_array
            
            print(f'  测试数据生成完成，共 {total_snps} 个SNP')
            return
        raise FileNotFoundError(
            f'基因型文件不存在: {geno_file}\n'
            f'请设置 GXE_DATA_ROOT 指向数据根目录，或设置 GXE_TEST_MODE=1 进入测试模式。'
        )

    print(f'[流式加载基因型] {dataset_name}: {geno_file}')
    print(f'  数据格式: 每行是一个SNP，每列是一个样本')

    snp_count = 0

    with open(geno_file, 'r') as f:
        expected_n_samples = None
        for line in f:
            line = line.strip()
            if not line:
                continue

            if max_snps is not None and snp_count >= max_snps:
                break

            if ',' in line:
                arr = np.fromstring(line.replace(',', ' '), sep=' ', dtype=np.float32)
                if arr.size % 3 != 0:
                    sample_encodings = line.split()
                    snp_features = []
                    for encoding in sample_encodings:
                        try:
                            onehot = [float(x) for x in encoding.split(',')] if ',' in encoding else [0.0, 0.0, 0.0]
                        except Exception:
                            onehot = [0.0, 0.0, 0.0]
                        snp_features.append(onehot)
                    snp_array = np.array(snp_features, dtype=np.float32)
                else:
                    snp_array = arr.reshape((-1, 3))
            else:
                vals = np.fromstring(line, sep=' ', dtype=np.float32)
                snp_array = np.zeros((vals.size, 3), dtype=np.float32)
                snp_array[vals == 0, 0] = 1.0
                snp_array[vals == 1, 1] = 1.0
                snp_array[vals == 2, 2] = 1.0

            if expected_n_samples is None:
                expected_n_samples = int(snp_array.shape[0])
            elif int(snp_array.shape[0]) != int(expected_n_samples):
                raise ValueError(f'{dataset_name} 基因型样本数不一致: 期望={expected_n_samples}, 当前={snp_array.shape[0]}')

            snp_count += 1

            if snp_count % 10000 == 0:
                print(f'  已流式加载 {snp_count} 个SNP...')

            yield snp_array

    print(f'  流式加载完成，共加载 {snp_count} 个SNP')


def load_genotype(dataset_name: str, max_snps: Optional[int] = None) -> np.ndarray:
    """
    加载基因型矩阵（非流式版本，用于需要完整矩阵的小数据集场景）。

    数据格式：每行是一个SNP，每列是一个样本
    每个单元格：'1.0,0.0,0.0' (独热编码)

    输出格式：(n_samples, n_snps * 3) - 转置后每个样本一行，每个SNP展开为3个特征

    Args:
        dataset_name: '100' | '419' | '1144'
        max_snps: 截取前 N 个 SNP（None=全部）

    Returns:
        ndarray shape (n_samples, n_snps * 3), dtype float32
    """
    # 使用流式加载并收集所有结果
    snp_list = []
    n_samples = 0

    for snp_data in load_genotype_streaming(dataset_name, max_snps):
        if n_samples == 0:
            n_samples = snp_data.shape[0]
        snp_list.append(snp_data)

    # snp_list中每个元素是 (n_samples, 3)，需要合并为 (n_samples, n_snps * 3)
    n_snps = len(snp_list)

    result = np.zeros((n_samples, n_snps * 3), dtype=np.float32)

    for snp_idx, snp_data in enumerate(snp_list):
        start_col = snp_idx * 3
        result[:, start_col:start_col + 3] = snp_data

    print(f'  [load_genotype] 最终形状: {result.shape} (样本数={n_samples}, 特征数={n_snps}×3)')
    print(f'  SNP数: {n_snps}')

    expected_samples = SAMPLE_COUNTS.get(dataset_name, 0)
    if expected_samples > 0 and n_samples != expected_samples:
        print(f'  ⚠️ 警告: 样本数({n_samples}) != 预期({expected_samples})')

    return result

# ============================================================
# 2. 表型加载（增强调试信息）
# ============================================================
def load_phenotype(dataset_name: str, trait: str, env_key: str) -> Optional[np.ndarray]:
    """加载单个环境下的表型数据"""
    txt = DATA_ROOT / dataset_name / trait / 'characteristic' / f'{env_key}.txt'

    if not txt.exists():
        if TEST_MODE:
            # 测试模式：生成随机表型数据
            n_samples = SAMPLE_COUNTS.get(dataset_name, 100)
            # 生成随机表型，包含一些NaN值
            result = np.random.randn(n_samples).astype(np.float32)
            # 随机设置10%的NaN值
            nan_mask = np.random.rand(n_samples) < 0.1
            result[nan_mask] = np.nan
            print(f'  [测试模式] 生成随机表型数据: {n_samples} 样本, 有效={np.sum(~np.isnan(result))}')
            return result
        raise FileNotFoundError(
            f'表型文件不存在: {txt}\n'
            f'请检查 GXE_DATA_ROOT 是否正确，或设置 GXE_TEST_MODE=1 进入测试模式。'
        )

    try:
        with open(txt, 'r') as f:
            vals = []
            for line in f:
                s = line.strip()
                if s:
                    try:
                        vals.append(float(s))
                    except ValueError:
                        vals.append(np.nan)

        result = np.array(vals, dtype=np.float32)
        expected_samples = SAMPLE_COUNTS.get(dataset_name, 0)

        print(f'  [调试] 表型文件: {txt.name}, 样本数={len(result)}, 有效={np.sum(~np.isnan(result))}')

        if expected_samples > 0 and len(result) != expected_samples:
            print(f'  ⚠️ 警告: 表型样本数({len(result)}) != 预期({expected_samples})，将自动对齐')
            if len(result) > expected_samples:
                result = result[:expected_samples]
            else:
                pad = np.full((expected_samples - len(result),), np.nan, dtype=np.float32)
                result = np.concatenate([result, pad], axis=0)

        return result
    except Exception as e:
        print(f'  [错误] 读取表型文件失败 {txt}: {e}')
        return None


def get_available_envs(dataset_name: str, trait: str) -> List[str]:
    """返回某数据集某性状下所有可用的环境键"""
    char_dir = DATA_ROOT / dataset_name / trait / 'characteristic'
    if not char_dir.exists():
        if TEST_MODE:
            # 测试模式：返回模拟的环境列表
            if dataset_name == '1144':
                envs = ['AY_18']  # 1144数据集只有一个环境
            elif dataset_name == '419':
                envs = ['AY_14', 'AY_15', 'DH_14', 'DH_15', 'JZ_14', 'JZ_15']  # 419数据集的环境
            else:
                envs = ['AY_18', 'AY_19', 'XJ_18', 'XJ_19']  # 100数据集的环境
            print(f'[测试模式] 生成模拟环境: {envs}')
            return envs
        raise FileNotFoundError(
            f'表型目录不存在: {char_dir}\n'
            f'请检查 GXE_DATA_ROOT 是否正确，或设置 GXE_TEST_MODE=1 进入测试模式。'
        )

    envs = sorted([f.stem for f in char_dir.glob('*.txt')])
    print(f'[调试] {dataset_name}/{trait} 可用环境: {envs}')
    return envs


# ============================================================
# 3. 环境数据加载（增强调试信息）
# ============================================================
def load_env_raw(dataset_name: str, trait: str, env_key: str) -> Optional[pd.DataFrame]:
    """加载环境 Excel 文件"""
    # 尝试多种可能的路径
    possible_paths = [
        DATA_ROOT / dataset_name / trait / 'environment' / f'{env_key}.xlsx',
        DATA_ROOT / dataset_name / trait / 'environment' / f'{env_key}.xls',
        DATA_ROOT / dataset_name / trait / f'{env_key}.xlsx',
        DATA_ROOT / dataset_name / f'{trait}_{env_key}.xlsx',
    ]

    xlsx = None
    for path in possible_paths:
        if path.exists():
            xlsx = path
            break

    if xlsx is None:
        if TEST_MODE:
            # 测试模式：生成随机环境数据
            # 模拟环境数据，包含温度、湿度、光照等因素
            n_days = 30  # 模拟30天的数据
            n_features = 5  # 5个环境因素
            data = np.random.randn(n_days, n_features).astype(np.float32)
            # 创建列名
            columns = ['temperature', 'humidity', 'light', 'rainfall', 'soil_ph']
            df = pd.DataFrame(data, columns=columns)
            print(f'  [测试模式] 生成随机环境数据: 形状={df.shape}')
            return df
        else:
            print(f'  [调试] 环境文件不存在: 尝试了 {len(possible_paths)} 个路径')
            return None

    try:
        df = pd.read_excel(xlsx, index_col=0)
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(df.mean())
        print(f'  [调试] 环境文件: {xlsx.name}, 形状={df.shape}')
        return df.astype(np.float32)
    except Exception as e:
        print(f'  [警告] 读取环境数据失败 {xlsx}: {e}')
        return None


def extract_env_features(df: pd.DataFrame, method: str = 'stats') -> np.ndarray:
    """
    将环境时序 DataFrame 聚合为固定长度特征向量
    只使用七个气象指标：PRE_Time_2020、RHU_Avg、SSH、RAD、TEM_Avg、TEM_Max、TEM_Min
    """
    # 选择需要的七个气象指标列
    required_columns = ['PRE_Time_2020', 'RHU_Avg', 'SSH', 'RAD', 'TEM_Avg', 'TEM_Max', 'TEM_Min']
    
    # 检查 DataFrame 中是否包含这些列
    available_columns = [col for col in required_columns if col in df.columns]
    
    if not available_columns:
        # 如果没有找到指定的列，使用所有列
        print(f'  警告：未找到指定的气象指标列，使用所有列：{df.columns.tolist()}')
        vals = df.values
    else:
        # 只使用指定的气象指标列
        if len(available_columns) < len(required_columns):
            print(f'  警告：只找到 {len(available_columns)}/{len(required_columns)} 个气象指标列：{available_columns}')
        vals = df[available_columns].values
    
    if method == 'mean':
        return vals.mean(axis=0).astype(np.float32)
    elif method == 'stats':
        # 返回 4 个统计量（均值、标准差、最大值、最小值）× 7 个气象指标 = 28 维特征
        return np.concatenate([
            vals.mean(axis=0),
            vals.std(axis=0),
            vals.max(axis=0),
            vals.min(axis=0),
        ]).astype(np.float32)
    elif method == 'flatten':
        return vals.flatten().astype(np.float32)
    else:
        raise ValueError(f'未知环境特征提取方式：{method}')


def get_env_feature(dataset_name: str, trait: str, env_key: str,
                    method: str = 'stats') -> Optional[np.ndarray]:
    """加载并提取单个环境的特征向量"""
    df = load_env_raw(dataset_name, trait, env_key)
    if df is None:
        return None
    return extract_env_features(df, method)


# ============================================================
# 4. 构建单性状完整数据集（返回原始数据，不标准化）
# ============================================================
def build_trait_dataset(
        dataset_name: str,
        trait: str,
        env_feat_method: str = 'stats',
        geno_array: Optional[np.ndarray] = None,
        max_snps: Optional[int] = None,
        load_geno: bool = True,
        include_locs: Optional[List[str]] = None,
        exclude_locs: Optional[List[str]] = None,
) -> Dict:
    """
    为单个性状构建完整数据集（返回原始数据，不进行标准化）
    """
    print(f'\n{"="*50}')
    print(f'[构建数据集] {dataset_name}/{trait}')
    print(f'{"="*50}')

    if load_geno:
        if geno_array is None:
            geno_array = get_cached_genotype(dataset_name)
            if max_snps is not None:
                geno_array = geno_array[:, :max_snps * 3]
        n_samples, n_features = geno_array.shape
        n_snps = n_features // 3
        print(f'  基因型: {n_samples} 样本, {n_snps} SNPs, {n_features} 特征')
    else:
        n_samples = SAMPLE_COUNTS.get(dataset_name, 0)
        if n_samples <= 0:
            raise ValueError(f'未知数据集样本数: {dataset_name}')
        n_snps = max_snps if max_snps is not None else None
        n_features = (n_snps * 3) if n_snps is not None else None
        geno_array = None
        fast_n = _get_genotype_n_samples_fast(dataset_name)
        if fast_n != n_samples:
            print(f'  ⚠️ 基因型文件推断样本数({fast_n}) != 预期样本数({n_samples})，以后者为准')
        n_snps_str = str(n_snps) if n_snps is not None else '?'
        n_feat_str = str(n_features) if n_features is not None else '?'
        print(f'  基因型: 跳过加载(流式) | {n_samples} 样本, {n_snps_str} SNPs, {n_feat_str} 特征')

    # 获取可用环境
    envs = get_available_envs(dataset_name, trait)

    if not envs:
        raise ValueError(f'[{dataset_name}/{trait}] 没有找到表型文件')

    if include_locs is not None:
        inc = {str(x).upper() for x in include_locs if str(x).strip()}
        if inc:
            envs = [e for e in envs if str(e).split('_')[0].upper() in inc]
    if exclude_locs is not None:
        exc = {str(x).upper() for x in exclude_locs if str(x).strip()}
        if exc:
            envs = [e for e in envs if str(e).split('_')[0].upper() not in exc]

    print(f'  找到 {len(envs)} 个环境: {envs}')

    valid_envs, pheno_list, env_feat_list = [], [], []

    for env_key in envs:
        print(f'\n  处理环境: {env_key}')

        # 加载表型
        pheno = load_phenotype(dataset_name, trait, env_key)
        if pheno is None:
            print(f'    ✗ 表型加载失败')
            continue

        # 加载环境
        ef = get_env_feature(dataset_name, trait, env_key, method=env_feat_method)
        if ef is None:
            print(f'    ✗ 环境加载失败')
            continue

        # 检查样本数匹配
        if len(pheno) != n_samples:
            print(f'    ✗ 样本数不匹配: 表型={len(pheno)} vs 基因型={n_samples}')
            continue

        # 检查有效数据
        valid_count = np.sum(~np.isnan(pheno))
        if valid_count == 0:
            print(f'    ✗ 表型全为NaN')
            continue

        print(f'    成功: 有效样本={valid_count}/{len(pheno)}, 环境特征维度={ef.shape[0]}')

        valid_envs.append(env_key)
        pheno_list.append(pheno)
        env_feat_list.append(ef)

    if not valid_envs:
        raise ValueError(
            f'[{dataset_name}/{trait}] 无有效环境数据\n'
            f'  可用环境: {envs}\n'
            f'  基因型样本数: {n_samples}\n'
            f'  请检查:\n'
            f'    1. 环境文件是否存在于 {DATA_ROOT}/{dataset_name}/{trait}/environment/\n'
            f'    2. 环境文件格式是否为 .xlsx 或 .xls\n'
            f'    3. 表型文件中的样本数是否等于基因型样本数'
        )

    print(f'\n  成功加载 {len(valid_envs)}/{len(envs)} 个环境')

    return {
        'dataset': dataset_name,
        'trait': trait,
        'envs': valid_envs,
        'geno': geno_array,  # 原始基因型
        'env_feats': np.stack(env_feat_list, axis=0),  # 原始环境特征
        'pheno': np.stack(pheno_list, axis=0),  # 原始表型
        'n_envs': len(valid_envs),
        'n_samples': n_samples,
        'n_snps': n_snps,
        'env_dim': env_feat_list[0].shape[0],
    }


def build_merged_dataset(
        datasets: List[str],
        trait: str,
        env_feat_method: str = 'stats',
        max_snps: Optional[int] = None,
        load_geno: bool = True,
        merge_envs_by_key: bool = False,
) -> Dict:
    datasets = [str(x) for x in (datasets or [])]
    if not datasets:
        raise ValueError('datasets 不能为空')

    parts = []
    for ds in datasets:
        d = build_trait_dataset(ds, trait, env_feat_method, max_snps=max_snps, load_geno=load_geno)
        parts.append(d)

    if load_geno:
        f = None
        for d in parts:
            if d.get('geno') is None:
                continue
            f = int(d['geno'].shape[1]) if f is None else min(int(f), int(d['geno'].shape[1]))
        if f is not None:
            f = (f // 3) * 3
            for d in parts:
                if d.get('geno') is None:
                    continue
                if int(d['geno'].shape[1]) != int(f):
                    d['geno'] = d['geno'][:, :f]
                    d['n_snps'] = int(f // 3)

    n_samples_list = [int(d['n_samples']) for d in parts]
    n_total = int(sum(n_samples_list))
    e_list = [int(d['n_envs']) for d in parts]
    e_total = int(sum(e_list))

    env_dim = int(max(int(d['env_feats'].shape[1]) for d in parts))

    envs = []
    env_feats = None
    pheno = None

    geno = None
    n_snps = None
    if load_geno and all(d.get('geno') is not None for d in parts):
        geno = np.concatenate([d['geno'] for d in parts], axis=0).astype(np.float32, copy=False)
        n_snps = int(geno.shape[1] // 3)
    else:
        try:
            snps = []
            for ds in datasets:
                _, s = get_genotype_info(ds)
                snps.append(int(s))
            n_snps = int(min(snps)) if snps else None
        except Exception:
            n_snps = None

    if not merge_envs_by_key:
        env_feats = np.zeros((e_total, env_dim), dtype=np.float32)
        pheno = np.full((e_total, n_total), np.nan, dtype=np.float32)
        e_off = 0
        n_off = 0
        for ds, d in zip(datasets, parts):
            e = int(d['n_envs'])
            n = int(d['n_samples'])
            env_feats[e_off:e_off + e, :int(d['env_feats'].shape[1])] = d['env_feats'].astype(np.float32, copy=False)
            pheno[e_off:e_off + e, n_off:n_off + n] = d['pheno'].astype(np.float32, copy=False)
            envs.extend([f'{ds}:{ek}' for ek in d['envs']])
            e_off += e
            n_off += n
    else:
        all_env_keys = []
        for d in parts:
            all_env_keys.extend([str(x) for x in d['envs']])
        uniq_env_keys = list(dict.fromkeys(all_env_keys))
        envs = uniq_env_keys
        env_feats = np.zeros((len(envs), env_dim), dtype=np.float32)
        pheno = np.full((len(envs), n_total), np.nan, dtype=np.float32)

        env_index = {k: i for i, k in enumerate(envs)}

        n_off = 0
        for ds, d in zip(datasets, parts):
            n = int(d['n_samples'])
            for ei, ek in enumerate(d['envs']):
                rk = env_index[str(ek)]
                ef = d['env_feats'][ei].astype(np.float32, copy=False)
                cur = env_feats[rk]
                if not np.any(cur):
                    env_feats[rk, :ef.shape[0]] = ef
                else:
                    a = cur[:ef.shape[0]]
                    if np.max(np.abs(a - ef)) > 1e-3:
                        env_feats[rk, :ef.shape[0]] = (a + ef) / 2.0
                pheno[rk, n_off:n_off + n] = d['pheno'][ei].astype(np.float32, copy=False)
            n_off += n

    return {
        'dataset': '+'.join(datasets),
        'trait': trait,
        'envs': envs,
        'geno': geno,
        'env_feats': env_feats,
        'pheno': pheno,
        'n_envs': int(len(envs)),
        'n_samples': n_total,
        'n_snps': n_snps,
        'env_dim': env_dim,
        'datasets': datasets,
        'n_samples_list': n_samples_list,
        'n_envs_list': e_list,
        'merge_envs_by_key': bool(merge_envs_by_key),
    }


# ============================================================
# 7. 标准化工具
# ============================================================
class DataScaler:
    """对基因型、环境特征、表型分别做 z-score 标准化"""
    def __init__(self):
        self.geno_scaler = StandardScaler()
        self.env_scaler = StandardScaler()
        self.pheno_mean = None
        self.pheno_std = None

    def fit_transform_geno(self, geno: np.ndarray) -> np.ndarray:
        return self.geno_scaler.fit_transform(geno).astype(np.float32)

    def transform_geno(self, geno: np.ndarray) -> np.ndarray:
        return self.geno_scaler.transform(geno).astype(np.float32)

    def fit_transform_env(self, env_feats: np.ndarray) -> np.ndarray:
        if len(env_feats.shape) == 1:
            env_feats = env_feats.reshape(1, -1)
        return self.env_scaler.fit_transform(env_feats).astype(np.float32)

    def transform_env(self, env_feats: np.ndarray) -> np.ndarray:
        if len(env_feats.shape) == 1:
            env_feats = env_feats.reshape(1, -1)
        return self.env_scaler.transform(env_feats).astype(np.float32)

    def fit_transform_pheno(self, pheno: np.ndarray) -> np.ndarray:
        flat = pheno[~np.isnan(pheno)]
        self.pheno_mean = float(flat.mean())
        self.pheno_std = float(flat.std())
        if self.pheno_std == 0:
            self.pheno_std = 1.0
        return ((pheno - self.pheno_mean) / self.pheno_std).astype(np.float32)

    def transform_pheno(self, pheno: np.ndarray) -> np.ndarray:
        return ((pheno - self.pheno_mean) / self.pheno_std).astype(np.float32)

    def inverse_pheno(self, pheno_scaled: np.ndarray) -> np.ndarray:
        return (pheno_scaled * self.pheno_std + self.pheno_mean).astype(np.float32)


# ============================================================
# 8. 调试工具
# ============================================================
def debug_1144_data(trait: str = 'SI'):
    """调试1144数据集"""
    print(f'\n[调试1144数据集]')

    # 检查样本数
    n_samples = SAMPLE_COUNTS['1144']
    print(f'预期样本数: {n_samples}')

    # 检查基因型信息
    n_samples_geno, n_snps = get_genotype_info('1144')
    print(f'基因型: {n_samples_geno} 样本, {n_snps} SNPs')
    print(f'特征数: {n_snps * 3}')

    # 检查环境
    envs = get_available_envs('1144', trait)
    print(f'可用环境: {envs}')

    # 检查表型
    for env in envs:
        pheno = load_phenotype('1144', trait, env)
        if pheno is not None:
            print(f'表型 {env}: {len(pheno)} 样本, 有效={np.sum(~np.isnan(pheno))}')

def diagnose_environment_files(dataset_name: str, trait: str):
    """诊断环境文件是否存在"""
    print(f'\n{"="*60}')
    print(f'诊断环境文件: {dataset_name}/{trait}')
    print(f'{"="*60}')

    env_dir = DATA_ROOT / dataset_name / trait / 'environment'

    if not env_dir.exists():
        print(f'✗ 环境目录不存在: {env_dir}')
        return

    print(f'环境目录: {env_dir}')
    print(f'文件列表:')

    for f in env_dir.iterdir():
        if f.suffix in ['.xlsx', '.xls']:
            print(f'  {f.name}')

    # 检查表型文件对应的环境文件
    char_dir = DATA_ROOT / dataset_name / trait / 'characteristic'
    if char_dir.exists():
        print(f'\n表型文件对应的环境文件检查:')
        for pheno_file in char_dir.glob('*.txt'):
            env_key = pheno_file.stem
            expected_env = env_dir / f'{env_key}.xlsx'
            if expected_env.exists():
                print(f'  {env_key}: 环境文件存在')
            else:
                print(f'  ✗ {env_key}: 环境文件不存在 ({expected_env})')


if __name__ == '__main__':
    # 保留：环境文件与表型文件的匹配诊断（与实验方案无关）
    for trait in ['BW', 'SI', 'BPP']:
        diagnose_environment_files('419', trait)
        diagnose_environment_files('100', trait)

import os, glob, json
from typing import List, Dict, Optional, Literal, Tuple
from ..core.log import debug, is_debug

UtilKey = Literal['mac_util', 'pe_util']


def _read_summary(ir_dir: str) -> Optional[List[Dict]]:
    sp = os.path.join(ir_dir, 'summary.json')
    if os.path.exists(sp):
        with open(sp, 'r') as f:
            try:
                return json.load(f)
            except Exception:
                return None
    return None


def _load_ir(path: str) -> Optional[Dict]:
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception:
        return None


def _collect_from_ir(ir_dir: str) -> List[Tuple[str, float, float, float]]:
    data: List[Tuple[str, float, float, float]] = []
    for fp in glob.glob(os.path.join(ir_dir, '*.json')):
        if fp.endswith('summary.json'):
            continue
        ir = _load_ir(fp)
        if not ir:
            continue
        mapping_id = ir.get('mapping_id') or os.path.splitext(os.path.basename(fp))[0]
        perf = ir.get('performance', {})
        thr = float(perf.get('throughput_ops_per_cycle', 0.0))
        lat = float(perf.get('latency_cycles', 0.0))
        util = float(perf.get('mac_util', ir.get('spatial', {}).get('pe_utilization', 0.0)))
        data.append((mapping_id, thr, lat, util))
    return data


def _collect_from_summary(ir_dir: str, prefer_ir_util: bool = True) -> List[Tuple[str, float, float, float]]:
    summary = _read_summary(ir_dir)
    if not summary:
        return _collect_from_ir(ir_dir)
    data: List[Tuple[str, float, float, float]] = []
    for rec in summary:
        mid = rec.get('mapping_id')
        thr = float(rec.get('throughput', 0.0))
        lat = float(rec.get('latency', 0.0))
        util: float = 0.0
        if prefer_ir_util and mid:
            ir_path = os.path.join(ir_dir, f"{mid}.json")
            ir = _load_ir(ir_path)
            if ir:
                util = float(ir.get('performance', {}).get('mac_util', ir.get('spatial', {}).get('pe_utilization', 0.0)))
        data.append((mid or 'unknown', thr, lat, util))
    return data


def _select_best(records: List[Tuple[str, float, float, float]], objective: str) -> Tuple[str, float, float, float]:
    if not records:
        raise ValueError('No records to select from')
    if objective == 'throughput':
        return max(records, key=lambda r: r[1])
    elif objective == 'latency':
        return min(records, key=lambda r: r[2])
    else:
        # energy 需回到 IR 掃描，這裡回退用 latency 最小作為近似
        return min(records, key=lambda r: r[2])


def find_best_in_dir(ir_dir: str, objective: str = 'latency') -> Optional[Dict]:
    """
    從指定資料夾中找出最佳 mapping。
    先嘗試使用聚合檔 (agg_summary.json) 的 per_workload_best；
    若無，則遞迴掃描子資料夾中的 IR 檔。
    回傳: { 'mapping_id','throughput','latency','util','energy','ir_path','hw_label','total_pes' }
    """
    # 1) 優先從聚合摘要選擇最佳（每個 workload 已挑過最佳 mapping）
    agg = _read_agg(ir_dir)
    if agg:
        per = agg.get('per_workload_best') or []
        if per:
            def _key(rec: Dict):
                if objective == 'throughput':
                    return float(rec.get('throughput', 0.0))
                elif objective == 'energy':
                    # 若缺 energy，退回 latency 最小
                    return -float(rec.get('energy_pJ', float('inf'))) if rec.get('energy_pJ') is not None else -1e30
                else:
                    # latency 越小越好，這裡回傳負值用 max 選最小
                    return -float(rec.get('latency', float('inf')))
            # 用 max 配合 key 定義（latency 用負號轉換）
            best_rec = max(per, key=_key)
            hw = agg.get('hardware') or {}
            rows = hw.get('rows'); cols = hw.get('cols'); arrays = hw.get('arrays')
            total_pes = (rows or 0) * (cols or 0) * (arrays or 0)
            return {
                'mapping_id': best_rec.get('mapping_id') or f"{best_rec.get('workload_id','agg')}_best",
                'throughput': float(best_rec.get('throughput', 0.0)),
                'latency': float(best_rec.get('latency', 0.0)),
                'util': float(best_rec.get('util', 0.0)),
                'energy': float(best_rec.get('energy_pJ', 0.0)) if best_rec.get('energy_pJ') is not None else None,
                'ir_path': None,
                'hw_label': f"r{rows}c{cols}a{arrays}" if (rows and cols and arrays) else os.path.basename(ir_dir),
                'total_pes': total_pes,
            }

    # 2) 後備：遞迴掃描 IR 檔
    best: Optional[Dict] = None
    for root, _, files in os.walk(ir_dir):
        for fn in files:
            if not fn.endswith('.json') or fn == 'summary.json' or fn == 'agg_summary.json':
                continue
            fp = os.path.join(root, fn)
            ir = _load_ir(fp)
            if not ir:
                continue
            perf = ir.get('performance', {})
            thr = float(perf.get('throughput_ops_per_cycle', 0.0))
            lat = float(perf.get('latency_cycles', 0.0))
            eng = float(perf.get('energy_pJ', 0.0))
            util = float(perf.get('mac_util', ir.get('spatial', {}).get('pe_utilization', 0.0)))
            pa = (((ir.get('hardware') or {}).get('pe_array')) or {})
            rows = pa.get('rows'); cols = pa.get('cols'); arrays = pa.get('arrays')
            total_pes = pa.get('total_pes') or ((rows or 0) * (cols or 0) * (arrays or 0))
            hw_label = f"r{rows}c{cols}a{arrays}" if (rows and cols and arrays) else os.path.basename(ir_dir)
            item = {
                'mapping_id': ir.get('mapping_id') or os.path.splitext(os.path.basename(fp))[0],
                'throughput': thr,
                'latency': lat,
                'util': util,
                'energy': eng,
                'ir_path': fp,
                'hw_label': hw_label,
                'total_pes': total_pes,
            }
            if best is None:
                best = item
                continue
            better = False
            if objective == 'throughput':
                better = item['throughput'] > best['throughput']
            elif objective == 'energy':
                better = (best.get('energy', float('inf')) is None) or (item['energy'] < best['energy'])
            else:  # latency
                better = item['latency'] < best['latency']
            if better:
                best = item
    return best


def _compute_dx(xs: List[float], frac: float = 0.06) -> float:
    x_min, x_max = min(xs), max(xs)
    span = (x_max - x_min)
    return span * frac if span > 0 else (abs(xs[0]) * frac + 0.1)


# 依 utilization 縮放點大小，數值越大圓越大，避免重疊遮擋
# 回傳對應 scatter 的 s 參數（點面積）
def _util_to_sizes(utils: List[float], min_size: float = 30.0, max_size: float = 220.0) -> List[float]:
    if not utils:
        return []
    umin, umax = min(utils), max(utils)
    if not (umax > umin):
        mid = 0.5 * (min_size + max_size)
        return [mid] * len(utils)
    scale = max_size - min_size
    return [min_size + ((u - umin) / (umax - umin)) * scale for u in utils]


def _annotate_with_leaders(
    ax,
    xs: List[float],
    ys: List[float],
    labels: List[str],
    dx: Optional[float] = None,
    dx_frac: float = 0.06,
    dy_frac: float = 0.035,
    fontsize: int = 8,
):
    """
    以導線方式標示點的標籤，採用 y 向最小間距的貪婪排版，降低重疊。
    - dx: 標籤相對點的 x 位移（資料座標單位）。若為 None，依據 x 範圍與 dx_frac 估計。
    - dx_frac: 以 x 範圍的比例估計水平位移。
    - dy_frac: 與 y 範圍的比例，用於標籤之間的最小 y 間距。
    """
    if not xs or not ys:
        return
    if dx is None:
        dx = _compute_dx(xs, frac=dx_frac)
    y_min, y_max = min(ys), max(ys)
    span = y_max - y_min
    min_dy = span * dy_frac if span > 0 else 0.1

    # 依 y 排序，逐一放置，確保與上一個標籤相距至少 min_dy
    idxs = list(range(len(xs)))
    idxs.sort(key=lambda i: ys[i])
    y_text = [0.0] * len(xs)
    last_y = -float('inf')
    for i in idxs:
        y0 = ys[i]
        yt = y0 if y0 > last_y + min_dy else (last_y + min_dy)
        y_text[i] = yt
        last_y = yt

    # 若最上方超出 y_max，整體下移避免超界
    overflow = (y_text[idxs[-1]] - y_max)
    if overflow > 0:
        for i in range(len(y_text)):
            y_text[i] -= overflow

    for i, label in enumerate(labels):
        x = xs[i]; y = ys[i]
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(x + dx, y_text[i]),
            textcoords='data',
            arrowprops=dict(arrowstyle='-', color='0.35', lw=0.9, shrinkA=0, shrinkB=0),
            fontsize=fontsize, ha='left', va='center',
            annotation_clip=False,
        )


def scatter_mappings(
    ir_dir: str,
    out: Optional[str] = None,
    title: Optional[str] = None,
    cmap: str = 'viridis',
    annotate: bool = False,
    use_summary: bool = True,
    show: bool = False,
    pickbest: bool = False,
    objective: str = 'latency',
    annotate_leader: bool = False,
    label_dx_frac: float = 0.06,
    label_dy_frac: float = 0.035,
    label_fontsize: int = 8,
):
    """
    產生 mapping 結果的散佈圖：x=throughput (ops/cycle), y=latency (cycles), 顏色=utilization。

    - ir_dir: 放置 IR 與 summary.json 的資料夾。
    - out: 輸出影像路徑（png/svg 等）。若未提供且 show=True，則只顯示不存檔。
    - title: 圖表標題。
    - cmap: 顏色表。
    - annotate: 是否在點旁邊標示 mapping_id。
    - use_summary: 優先使用 summary.json 讀取 x/y；若不存在則回退到掃描 IR。
    - show: 是否呼叫 plt.show() 顯示圖像。
    - pickbest: 若為 True，僅繪製一個最佳 mapping（依 objective）。
    - objective: 'latency' | 'throughput' | 'energy'（只在 pickbest 時會掃描 energy）。
    - annotate_leader: 若為 True，標籤以導線連接並放在右側，降低重疊機率。
    - label_dx_frac: 水平位移比例，用於調整標籤位置。
    - label_dy_frac: 垂直最小間距比例，用於調整標籤位置。
    - label_fontsize: 標籤字體大小。
    """
    # 根據是否顯示/存檔，決定 backend 再載入 pyplot
    try:
        import matplotlib  # type: ignore
        if not show:
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib 載入失敗，請先安裝 matplotlib") from e

    if pickbest:
        best = find_best_in_dir(ir_dir, objective=objective)
        if not best:
            raise FileNotFoundError(f"No IR files found under {ir_dir}")
        records = [(best['mapping_id'], best['throughput'], best['latency'], best['util'])]
        subtitle = f" [best by {objective}]"
    else:
        if use_summary:
            records = _collect_from_summary(ir_dir)
        else:
            records = _collect_from_ir(ir_dir)
        subtitle = ''

    if not records:
        raise FileNotFoundError(f"No IR/summary found under {ir_dir}")

    mapping_ids = [r[0] for r in records]
    xs = [r[1] for r in records]
    ys = [r[2] for r in records]
    cs = [r[3] for r in records]
    sizes = _util_to_sizes(cs)

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(xs, ys, s=sizes, c=cs, cmap=cmap, edgecolors='black', linewidths=0.4, alpha=0.55)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('utilization')

    ax.set_xlabel('throughput (ops/cycle)')
    ax.set_ylabel('latency (cycles)')
    ax.grid(True, linestyle='--', alpha=0.3)
    if title:
        ax.set_title(title + subtitle)

    # 若啟用導線標籤，先擴張座標範圍避免裁切
    if annotate and annotate_leader:
        dx_local = _compute_dx(xs, frac=label_dx_frac)
        ax.set_xlim(min(xs), max(xs) + dx_local * 1.6)
        ax.margins(y=max(0.05, label_dy_frac * 1.2))
        _annotate_with_leaders(ax, xs, ys, mapping_ids, dx=dx_local, dx_frac=label_dx_frac, dy_frac=label_dy_frac, fontsize=label_fontsize)
    elif annotate:
        for mid, x, y in records:
            ax.annotate(mid, (x, y), textcoords='offset points', xytext=(5, 3), fontsize=7, alpha=0.8)

    fig.tight_layout()

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches='tight', pad_inches=0.08)
    if show and not out:
        plt.show()
    plt.close(fig)

    return {'count': len(records), 'saved': bool(out), 'path': out or ''}


def scatter_best_across_dirs(
    ir_dirs: List[str],
    labels: Optional[List[str]] = None,
    out: Optional[str] = None,
    title: Optional[str] = None,
    cmap: str = 'viridis',
    objective: str = 'latency',
    annotate: bool = True,
    show: bool = False,
    annotate_leader: bool = False,
    label_dx_frac: float = 0.06,
    label_dy_frac: float = 0.035,
    label_fontsize: int = 8,
):
    """
    整合多個資料夾，各自選擇最佳 mapping 後，繪於同一張圖。
    x=throughput, y=latency, 色彩=util（或作為一般色標）。
    labels 若未提供，預設採用各資料夾的 r{rows}c{cols}a{arrays} 標籤（若可取得）。
    """
    try:
        import matplotlib  # type: ignore
        if not show:
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib 載入失敗，請先安裝 matplotlib") from e

    bests: List[Dict] = []
    for d in ir_dirs:
        b = find_best_in_dir(d, objective=objective)
        if b:
            bests.append(b)
    if not bests:
        raise FileNotFoundError(f"No IR files found in any of: {ir_dirs}")

    xs = [b['throughput'] for b in bests]
    ys = [b['latency'] for b in bests]
    cs = [b['util'] for b in bests]
    labs = labels if labels else [b['hw_label'] for b in bests]
    sizes = _util_to_sizes(cs)

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(xs, ys, s=sizes, c=cs, cmap=cmap, edgecolors='black', linewidths=0.6, alpha=0.6)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('utilization')

    ax.set_xlabel('throughput (ops/cycle)')
    ax.set_ylabel('latency (cycles)')
    ax.grid(True, linestyle='--', alpha=0.3)
    if title:
        ax.set_title(title + f" [best by {objective}]")

    if annotate and annotate_leader:
        dx_local = _compute_dx(xs, frac=label_dx_frac)
        ax.set_xlim(min(xs), max(xs) + dx_local * 1.6)
        ax.margins(y=max(0.05, label_dy_frac * 1.2))
        _annotate_with_leaders(ax, xs, ys, labs, dx=dx_local, dx_frac=label_dx_frac, dy_frac=label_dy_frac, fontsize=label_fontsize)
    elif annotate:
        for label, x, y in zip(labs, xs, ys):
            ax.annotate(label, (x, y), textcoords='offset points', xytext=(6, 4), fontsize=8, alpha=0.9)

    fig.tight_layout()

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches='tight', pad_inches=0.08)
    if show and not out:
        plt.show()
    plt.close(fig)

    return {'count': len(bests), 'saved': bool(out), 'path': out or ''}


def _read_agg(ir_dir: str) -> Optional[Dict]:
    p = os.path.join(ir_dir, 'agg_summary.json')
    if not os.path.exists(p):
        return None
    try:
        with open(p, 'r') as f:
            return json.load(f)
    except Exception:
        return None


def scatter_util_latency_across_dirs(
    ir_dirs: List[str],
    labels: Optional[List[str]] = None,
    out: Optional[str] = None,
    title: Optional[str] = None,
    cmap: str = 'viridis',
    annotate: bool = True,
    show: bool = False,
    annotate_leader: bool = False,
    label_dx_frac: float = 0.06,
    label_dy_frac: float = 0.035,
    label_fontsize: int = 8,
):
    """
    依多個硬體資料夾（每個含 agg_summary.json）繪製聚合散佈圖：
    - x = util_mean
    - y = latency_mean
    - color = util_mean
    - size = latency_var（正規化後的點面積）
    """
    try:
        import matplotlib  # type: ignore
        if not show:
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib 載入失敗，請先安裝 matplotlib") from e

    xs: List[float] = []
    ys: List[float] = []
    cs: List[float] = []
    vs: List[float] = []
    labs: List[str] = []
    for i, d in enumerate(ir_dirs):
        agg = _read_agg(d)
        if not agg:
            # 後備：若沒有 agg，就取最佳 mapping 當作單一點
            b = find_best_in_dir(d, objective='latency')
            if b:
                xs.append(b['util']); ys.append(b['latency']); cs.append(b['util']); vs.append(0.0)
                labs.append((labels[i] if labels and i < len(labels) else os.path.basename(d)))
            continue
        st = (agg.get('stats') or {})
        u_mean = float(st.get('util_mean', 0.0))
        l_mean = float(st.get('latency_mean', 0.0))
        l_var = float(st.get('latency_var', 0.0))
        xs.append(u_mean); ys.append(l_mean); cs.append(u_mean); vs.append(max(0.0, l_var))
        labs.append((labels[i] if labels and i < len(labels) else os.path.basename(d)))

    if not xs:
        raise FileNotFoundError(f"No agg/best data found in: {ir_dirs}")

    # 依 variance 縮放點大小
    def _var_to_sizes(values: List[float], min_size: float = 30.0, max_size: float = 220.0) -> List[float]:
        if not values:
            return []
        vmin, vmax = min(values), max(values)
        if not (vmax > vmin):
            mid = 0.5 * (min_size + max_size)
            return [mid] * len(values)
        scale = max_size - min_size
        return [min_size + ((v - vmin) / (vmax - vmin)) * scale for v in values]

    sizes = _var_to_sizes(vs)

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(xs, ys, s=sizes, c=cs, cmap=cmap, edgecolors='black', linewidths=0.6, alpha=0.6)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('utilization (mean)')

    ax.set_xlabel('utilization (mean)')
    ax.set_ylabel('latency (mean cycles)')
    ax.grid(True, linestyle='--', alpha=0.3)
    if title:
        ax.set_title(title)

    if annotate and annotate_leader:
        dx_local = _compute_dx(xs, frac=label_dx_frac)
        ax.set_xlim(min(xs), max(xs) + dx_local * 1.6)
        ax.margins(y=max(0.05, label_dy_frac * 1.2))
        _annotate_with_leaders(ax, xs, ys, labs, dx=dx_local, dx_frac=label_dx_frac, dy_frac=label_dy_frac, fontsize=label_fontsize)
    elif annotate:
        for label, x, y in zip(labs, xs, ys):
            ax.annotate(label, (x, y), textcoords='offset points', xytext=(6, 4), fontsize=8, alpha=0.9)

    fig.tight_layout()

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches='tight', pad_inches=0.08)
    if show and not out:
        plt.show()
    plt.close(fig)

    return {'count': len(xs), 'saved': bool(out), 'path': out or ''}


def boxplot_latency_across_dirs(
    ir_dirs: List[str],
    labels: Optional[List[str]] = None,
    out: Optional[str] = None,
    title: Optional[str] = None,
    cmap: str = 'viridis',
    show: bool = False,
):
    """
    繪製各硬體（x 軸）在 workload set 下的 latency 分佈 box plot：
    - y = latency（每個 workload 的最佳 mapping latency）
    - box = 分佈（含中位數、IQR 等）
    - 以彩色散點標出各硬體的平均 utilization（顏色），點位置在 box 的平均 latency 上。
    """
    try:
        import matplotlib  # type: ignore
        if not show:
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib/numpy 載入失敗，請先安裝 matplotlib numpy") from e

    data_lat: List[List[float]] = []
    means_util: List[float] = []
    means_lat: List[float] = []
    labs: List[str] = []
    for i, d in enumerate(ir_dirs):
        agg = _read_agg(d)
        if not agg:
            # 沒有 agg 時跳過
            continue
        per_best = agg.get('per_workload_best') or []
        lats = [float(x.get('latency', 0.0)) for x in per_best]
        if not lats:
            continue
        st = agg.get('stats') or {}
        data_lat.append(lats)
        means_lat.append(float(st.get('latency_mean', float(np.mean(lats)))))
        means_util.append(float(st.get('util_mean', 0.0)))
        labs.append((labels[i] if labels and i < len(labels) else os.path.basename(d)))

    if not data_lat:
        raise FileNotFoundError(f"No agg_summary.json with per_workload_best found in: {ir_dirs}")

    x_pos = np.arange(1, len(data_lat) + 1)

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib 載入失敗") from e

    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(data_lat)), 5))
    bp = ax.boxplot(data_lat, positions=x_pos, patch_artist=True, showfliers=False)

    # 以 colormap 將平均 util 轉為顏色
    import matplotlib.cm as cm  # type: ignore
    import matplotlib.colors as mcolors  # type: ignore
    norm = mcolors.Normalize(vmin=min(means_util), vmax=max(means_util))
    cmap_obj = cm.get_cmap(cmap)

    # 著色 box face
    for j, box in enumerate(bp['boxes']):
        box.set_facecolor(cmap_obj(norm(means_util[j])))
        box.set_alpha(0.35)
        box.set_edgecolor('black')
        box.set_linewidth(0.7)
    for whisk in bp['whiskers']:
        whisk.set_color('black'); whisk.set_linewidth(0.7)
    for cap in bp['caps']:
        cap.set_color('black'); cap.set_linewidth(0.7)
    for med in bp['medians']:
        med.set_color('black'); med.set_linewidth(0.9)

    # 在平均 latency 處加上彩色點（顏色=平均 util）
    sc = ax.scatter(x_pos, means_lat, c=means_util, cmap=cmap, edgecolors='black', linewidths=0.6, zorder=3)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('utilization (mean)')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labs, rotation=25, ha='right')
    ax.set_xlabel('DSE cases')
    ax.set_ylabel('latency (cycles)')
    ax.grid(True, axis='y', linestyle='--', alpha=0.3)
    if title:
        ax.set_title(title)

    fig.tight_layout()

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches='tight', pad_inches=0.08)
    if show and not out:
        plt.show()
    plt.close(fig)

    return {'count': len(data_lat), 'saved': bool(out), 'path': out or ''}


# -------------- Roofline (OI vs Performance) --------------

def roofline_across_dirs(
    ir_dirs: List[str],
    labels: Optional[List[str]] = None,
    out: Optional[str] = None,
    title: Optional[str] = None,
    show: bool = False,
    annotate: bool = True,
    freq_hz: Optional[float] = None,  # 保留參數以相容，但本圖改為每 cycle，不使用頻率
    clamp_points: bool = False,       # 新增：是否將點夾在 roofline 上（舊行為）
    mark_exceed: bool = True,         # 新增：若不夾值，是否特別標示超出 roofline 的點
):
    """
    Roofline：ops/cycle v.s. ops/Byte
    - 每組硬體參數（每個資料夾）畫一條 roofline（y = min(P_peak, BW * OI)）。
    - 該資料夾下的每個 workload 子資料夾各取最佳 mapping 畫一個點（顏色以硬體組區分）。

    備註：
    - P_peak 取自硬體 PE 數（total_pes），視為 1 PE = 1 ops/cycle（如需 1 MAC = 2 FLOPs，請於 IR 產生時調整 ops）。
    - BW 使用 memory.bandwidth_bytes_per_cycle，單位 Byte/cycle。
    - clamp_points=True 時維持舊行為（點不會高於 roofline）。
    - clamp_points=False 時顯示實際 throughput（可能高於目前推估 roofline，提示 P/BW 模型或單位需校正）。
    - mark_exceed=True 且未 clamp 時，超出點使用三角形 '^' 與紅色邊框標示。
    """
    try:
        import matplotlib  # type: ignore
        if not show:
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib/numpy 載入失敗，請先安裝 matplotlib 與 numpy") from e

    def _best_ir_in_dir(d: str) -> Optional[Dict]:
        best_ir: Optional[Dict] = None
        best_lat: Optional[float] = None
        for root, _, files in os.walk(d):
            for fn in files:
                if not fn.endswith('.json') or fn in ('summary.json', 'agg_summary.json'):
                    continue
                p = os.path.join(root, fn)
                ir = _load_ir(p)
                if not ir:
                    continue
                perf = (ir.get('performance') or {})
                lat = float(perf.get('latency_cycles', float('inf')))
                if (best_lat is None) or (lat < best_lat):
                    ir['__path__'] = p
                    best_ir = ir; best_lat = lat
        return best_ir

    def _list_workload_dirs(root_dir: str) -> List[str]:
        subs: List[str] = []
        try:
            for name in sorted(os.listdir(root_dir)):
                p = os.path.join(root_dir, name)
                if os.path.isdir(p):
                    try:
                        if any(fn.endswith('.json') for fn in os.listdir(p)):
                            subs.append(p)
                    except Exception:
                        pass
        except Exception:
            pass
        return subs if subs else [root_dir]

    def _extract_hw_caps(ir: Dict) -> Tuple[float, float, str]:
        hw = (ir.get('hardware') or {})
        pa = (hw.get('pe_array') or {})
        rows = pa.get('rows') or 0
        cols = pa.get('cols') or 0
        arrays = pa.get('arrays') or 0
        total_pes = pa.get('total_pes') or (rows * cols * arrays)
        comp_peak_ops_per_cyc = float(total_pes or 0)
        mem = (hw.get('memory') or {})
        bw_bytes_per_cyc = float(mem.get('bandwidth_bytes_per_cycle') or 0.0)
        label = f"r{rows}c{cols}a{arrays}" if (rows and cols and arrays) else ''
        return comp_peak_ops_per_cyc, bw_bytes_per_cyc, label

    def _extract_oi_thr(ir: Dict) -> Tuple[float, float]:
        wl = (ir.get('workload') or {})
        ops = float(wl.get('ops') or 0.0)
        traf = (ir.get('traffic') or {})
        total_dram = float(traf.get('total_DRAM_bytes') or 0.0)
        oi = (ops / total_dram) if total_dram > 0 else 0.0  # ops/Byte (以 DRAM bytes 為主)
        thr_ops_per_cyc = float(((ir.get('performance') or {}).get('throughput_ops_per_cycle') or 0.0))
        return oi, thr_ops_per_cyc

    # 以「硬體組」分群，收集各自的 roofline 能力與其 workloads 點
    groups = []  # [{ 'label': str, 'p': float, 'bw': float, 'points': [(oi, thr, wl_label), ...] }]
    from tqdm import tqdm  # type: ignore
    for i, d in tqdm(enumerate(ir_dirs), desc="Processing directories", total=len(ir_dirs)):
        wl_dirs = _list_workload_dirs(d)
        first_ir: Optional[Dict] = None
        points: List[Tuple[float, float, str]] = []
        for wdir in wl_dirs:
            ir = _best_ir_in_dir(wdir)
            if not ir:
                continue
            if first_ir is None:
                first_ir = ir
            oi, thr = _extract_oi_thr(ir)
            wl_label = os.path.basename(wdir)
            points.append((oi, thr, wl_label))
        if first_ir and points:
            p_peak, bw, auto_lab = _extract_hw_caps(first_ir)
            lab = (labels[i] if labels and i < len(labels) and labels[i] else (auto_lab or os.path.basename(d)))
            groups.append({'label': lab, 'p': p_peak, 'bw': bw, 'points': points})

    if not groups:
        raise FileNotFoundError(f"No IR files found in any of: {ir_dirs}")

    # x 範圍：涵蓋所有點與各硬體 knee（P/BW）
    xs_all = [x for g in groups for (x, _, _) in g['points']]
    valid_x = [x for x in xs_all if x > 0]
    x_min = min(valid_x) if valid_x else 1e-3
    x_max = max(valid_x) if valid_x else 1e+3
    for g in groups:
        p, bw = g['p'], g['bw']
        if p > 0 and bw > 0:
            knee = p / bw
            x_min = min(x_min, knee)
            x_max = max(x_max, knee)
    x_min = max(x_min * 0.5, 1e-6)
    x_max = max(x_max * 2.0, x_min * 10)

    try:
        palette = plt.get_cmap('tab10')
    except Exception:
        palette = None

    # 建立上下兩區的畫布：上半 2D、下半 3D
    import matplotlib.gridspec as gridspec  # type: ignore
    fig = plt.figure(figsize=(8.6, 15.6))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2, 2], hspace=0.5)

    # -------- 上半：2D roofline + scatter --------
    ax = fig.add_subplot(gs[0, 0])

    eps = 1e-12
    for i, g in enumerate(groups):
        color = (palette(i % 10) if palette else None)
        lab = g['label']; p = g['p']; bw = g['bw']
        # 畫 roofline 線段：支援只有 compute 或只有 memory 的情況
        if p > 0 and bw > 0:
            knee = p / (bw + eps)
            xs1 = np.logspace(np.log10(x_min), np.log10(min(knee, x_max)), num=160)
            ys1 = bw * xs1
            ax.plot(xs1, ys1, linestyle='--', color=color, linewidth=1.2, alpha=0.9)
            xs2 = np.logspace(np.log10(max(knee, x_min)), np.log10(x_max), num=160)
            ys2 = np.full_like(xs2, p)
            ax.plot(xs2, ys2, linestyle='-', color=color, linewidth=1.2, alpha=0.9,
                    label=f"{lab}: P={p:.0f} ops/cycle, BW={bw:.1f} B/cycle")
        elif p > 0 and (bw <= 0):
            xs_h = np.logspace(np.log10(x_min), np.log10(x_max), num=160)
            ys_h = np.full_like(xs_h, p)
            ax.plot(xs_h, ys_h, linestyle='-', color=color, linewidth=1.2, alpha=0.9,
                    label=f"{lab}: P={p:.0f} ops/cycle")
        elif (p <= 0) and bw > 0:
            xs_d = np.logspace(np.log10(x_min), np.log10(x_max), num=160)
            ys_d = bw * xs_d
            ax.plot(xs_d, ys_d, linestyle='--', color=color, linewidth=1.2, alpha=0.9,
                    label=f"{lab}: BW={bw:.1f} B/cycle")

        # 點使用實際 throughput，並以候選上限（compute/memory）最小值判斷超標/夾值
        for (x, y_val, _wl_lab) in g['points']:
            candidates = []
            if p > 0:
                candidates.append(p)
            if bw > 0 and x > 0:
                candidates.append(bw * x)
            roof_y = min(candidates) if candidates else float('inf')
            exceed = (y_val > roof_y * 1.0000001) if (roof_y != float('inf')) else False
            y_plot = min(y_val, roof_y) if (clamp_points and roof_y != float('inf')) else y_val
            if exceed and (not clamp_points) and mark_exceed:
                ax.scatter([x], [y_plot], color=color, s=i*2+36, alpha=0.72, linewidths=0.9,
                           edgecolors='red', marker='^', zorder=6)
            else:
                ax.scatter([x], [y_plot], color=color, s=i*2+26, alpha=0.45, linewidths=0.6,
                           edgecolors='black', marker='o', zorder=5)

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Operational Intensity (ops/Byte)')
    ax.set_ylabel('Performance (ops/cycle)')
    ax.grid(True, which='both', linestyle='--', alpha=0.35)
    if title:
        ax.set_title(title + ' [roofline]')

    # 圖例放在圖表之外（右側）
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, framealpha=0.85, borderaxespad=0.0)

    # -------- 下半：3D roofline（分層為不同硬體），workloads 用 scatter --------
    ax3d = fig.add_subplot(gs[1, 0], projection='3d', box_aspect=(1.5, 1, 1))
    ax3d.view_init(elev=10, azim=-120)

    # 計算 z 軸上限：考慮實際 throughput（若未 clamp）與 roofline 上限
    z_max = 0.0
    for g in groups:
        p = g['p']; bw = g['bw']
        if p > 0:
            z_max = max(z_max, float(p))
        for (x, y_val, _wl) in g['points']:
            candidates = []
            if p > 0:
                candidates.append(p)
            if bw > 0 and x > 0:
                candidates.append(bw * x)
            roof_val = min(candidates) if candidates else y_val
            if clamp_points:
                z_max = max(z_max, float(roof_val))
            else:
                z_max = max(z_max, float(y_val), float(roof_val))
    z_max = z_max * 1.1 if z_max > 0 else 1.0

    for i, g in enumerate(groups):
        color = (palette(i % 10) if palette else None)
        lab = g['label']; p = g['p']; bw = g['bw']
        layer_y = float(i)
        # 畫 3D roofline 線段：支援單一上限
        if p > 0 and bw > 0:
            knee = p / (bw + eps)
            xs1 = np.log10(np.logspace(np.log10(x_min), np.log10(min(knee, x_max)), num=140))
            ys1 = np.log10(bw * np.power(10, xs1))
            ax3d.plot(xs1, np.full_like(xs1, layer_y), ys1, linestyle='--', color=color, linewidth=1.1, alpha=0.9)
            xs2 = np.log10(np.logspace(np.log10(max(knee, x_min)), np.log10(x_max), num=140))
            ys2 = np.full_like(xs2, np.log10(p) if p > 0 else 0.0)
            ax3d.plot(xs2, np.full_like(xs2, layer_y), ys2, linestyle='-', color=color, linewidth=1.1, alpha=0.9)
        elif p > 0 and (bw <= 0):
            xs_h = np.log10(np.logspace(np.log10(x_min), np.log10(x_max), num=140))
            ys_h = np.full_like(xs_h, np.log10(p))
            ax3d.plot(xs_h, np.full_like(xs_h, layer_y), ys_h, linestyle='-', color=color, linewidth=1.1, alpha=0.9)
        elif (p <= 0) and bw > 0:
            xs_d = np.log10(np.logspace(np.log10(x_min), np.log10(x_max), num=140))
            ys_d = np.log10(bw * np.power(10, xs_d))
            ax3d.plot(xs_d, np.full_like(xs_d, layer_y), ys_d, linestyle='--', color=color, linewidth=1.1, alpha=0.9)

        # scatter points
        for (x, y_val, _wl_lab) in g['points']:
            if x <= 0 or y_val <= 0:
                continue
            candidates = []
            if p > 0:
                candidates.append(p)
            if bw > 0 and x > 0:
                candidates.append(bw * x)
            has_roof = len(candidates) > 0
            roof_val = min(candidates) if has_roof else y_val
            exceed = (y_val > roof_val * 1.0000001) if has_roof else False
            z_actual = np.log10(y_val)
            z_roof = np.log10(roof_val) if roof_val > 0 else z_actual
            z_plot = (min(z_actual, z_roof) if clamp_points else z_actual)
            ec = 'red' if (exceed and not clamp_points and mark_exceed) else 'black'
            mk = '^' if (exceed and not clamp_points and mark_exceed) else 'o'
            ax3d.scatter(np.log10(x), layer_y, z_plot, color=color, alpha=0.55, edgecolors=ec,
                         s=18 if mk == 'o' else 30, depthshade=True, linewidths=0.45, marker=mk)

    ax3d.set_xlabel('OI (ops/Byte)', fontsize=12, labelpad=10)
    ax3d.set_ylabel('Hardware cases', fontsize=12, labelpad=10)
    ax3d.set_zlabel('ops/cycle', fontsize=12, labelpad=10)
    ax3d.set_yticks(list(range(len(groups))))
    ax3d.set_yticklabels([str(i) for i in range(len(groups))], fontsize=10)
    ax3d.set_zlim(np.log10(max(1e-12, min(1.0, z_max*1e-3))), np.log10(z_max))
    ax3d.set_xticks(np.log10([10**i for i in range(int(np.log10(x_min)), int(np.log10(x_max)) + 1)]))
    ax3d.set_xticklabels([f"$10^{{{i}}}$" for i in range(int(np.log10(x_min)), int(np.log10(x_max)) + 1)], fontsize=10)
    ax3d.set_zticks(np.log10([10**i for i in range(int(np.log10(1)), int(np.log10(z_max)) + 1)]))
    ax3d.set_zticklabels([f"$10^{{{i}}}$" for i in range(int(np.log10(1)), int(np.log10(z_max)) + 1)], fontsize=10)

    legend_elements = [
        plt.Line2D([0], [0], color=(palette(i % 10) if palette else None), lw=1.5, label=f"{i}: {g['label']}")
        for i, g in enumerate(groups)
    ]
    if (not clamp_points) and mark_exceed:
        legend_elements.append(plt.Line2D([0], [0], marker='^', color='w', label='exceed roof',
                                          markerfacecolor='gray', markeredgecolor='red', markersize=8, lw=0.0))
    ax3d.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1.0), fontsize=10, framealpha=0.85)

    fig.tight_layout()

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out, dpi=170, bbox_inches='tight', pad_inches=0.08)
    if show and not out:
        plt.show()
    plt.close(fig)

    return {'count': sum(len(g['points']) for g in groups), 'saved': bool(out), 'path': out or ''}


def roofline_multilevel_across_dirs(
    ir_dirs: List[str],
    labels: Optional[List[str]] = None,
    out: Optional[str] = None,
    title: Optional[str] = None,
    show: bool = False,
    annotate: bool = False,
    clamp_points: bool = False,
    mark_exceed: bool = True,
    x_oi_source: Literal['dram','noc','sram','auto'] = 'dram',
    ncols: int = 3,
    use_effective_bw: bool = True,
):
    """
    多層 Roofline（每硬體一個子圖）：同一子圖畫四條上限線
    - Compute roof: y = P_peak
    - DRAM roof:   y = BW_dram * OI_dram
    - NoC roof:    y = BW_noc  * OI_x  （預設仍以 OI_dram 當 x；可改 x_oi_source='noc'）
    - SRAM roof:   y = BW_sram * OI_x  （預設仍以 OI_dram 當 x；可改 x_oi_source='sram'）

    x 軸 OI 來源可選：'dram' | 'noc' | 'sram' | 'auto'（auto 目前等同 dram）。
    點不再強制壓到 roofline；若 clamp_points=True 才會夾值；超出者可紅框三角標示。
    """
    try:
        import matplotlib  # type: ignore
        if not show:
            matplotlib.use('Agg', force=True)
        import matplotlib.pyplot as plt  # type: ignore
        import numpy as np  # type: ignore
        import math  # type: ignore
    except Exception as e:
        raise RuntimeError("matplotlib/numpy 載入失敗，請先安裝 matplotlib 與 numpy") from e

    # 掃描每個 workload 子資料夾中 latency 最小的 IR 當代表點
    def _best_ir_in_dir(d: str) -> Optional[Dict]:
        best_ir: Optional[Dict] = None
        best_lat: Optional[float] = None
        for root, _, files in os.walk(d):
            for fn in files:
                if not fn.endswith('.json') or fn in ('summary.json', 'agg_summary.json'):
                    continue
                p = os.path.join(root, fn)
                ir = _load_ir(p)
                if not ir:
                    continue
                perf = (ir.get('performance') or {})
                lat = float(perf.get('latency_cycles', float('inf')))
                if (best_lat is None) or (lat < best_lat):
                    ir['__path__'] = p
                    best_ir = ir; best_lat = lat
        return best_ir

    def _list_workload_dirs(root_dir: str) -> List[str]:
        subs: List[str] = []
        try:
            for name in sorted(os.listdir(root_dir)):
                p = os.path.join(root_dir, name)
                if os.path.isdir(p):
                    try:
                        if any(fn.endswith('.json') for fn in os.listdir(p)):
                            subs.append(p)
                    except Exception:
                        pass
        except Exception:
            pass
        return subs if subs else [root_dir]

    def _extract_caps_and_bws(ir: Dict) -> Tuple[float, float, float, float, str]:
        hw = (ir.get('hardware') or {})
        pa = (hw.get('pe_array') or {})
        rows = pa.get('rows') or 0; cols = pa.get('cols') or 0; arrays = pa.get('arrays') or 0
        total_pes = pa.get('total_pes') or (rows * cols * arrays)
        p_peak = float(total_pes or 0)
        mem = (hw.get('memory') or {})
        dram_bw = float(mem.get('bandwidth_bytes_per_cycle') or mem.get('dram_bandwidth_bytes_per_cycle') or 0.0)
        # 嘗試抓 SRAM 峰值
        sram_bw = float(mem.get('sram_bandwidth_bytes_per_cycle') or mem.get('sram_bytes_per_cycle') or 0.0)
        # 嘗試抓 NoC 峰值
        noc_obj = (hw.get('noc') or {})
        noc_bw = float(noc_obj.get('bandwidth_bytes_per_cycle') or noc_obj.get('bytes_per_cycle') or 0.0)
        label = f"r{rows}c{cols}a{arrays}" if (rows and cols and arrays) else ''

        # 若要求可用有效頻寬做回退
        if use_effective_bw:
            perf = (ir.get('performance') or {})
            eff = (perf.get('effective_bandwidth') or {})
            noc_eff = float(eff.get('noc_effective_bytes_per_cycle') or eff.get('noc_per_array_bytes_per_cycle') or 0.0)
            sram_eff = float(eff.get('sram_effective_bytes_per_cycle') or eff.get('sram_per_array_bytes_per_cycle') or 0.0)
            noc_bw = noc_bw or noc_eff
            sram_bw = sram_bw or sram_eff
            # 最後手段：traffic / cycles 估計
            traf = (ir.get('traffic') or {})
            if (not noc_bw) and perf.get('noc_cycles'):
                noc_cycles = float(perf.get('noc_cycles') or 0.0)
                total_noc = float(traf.get('total_NoC_bytes') or 0.0)
                if noc_cycles > 0:
                    noc_bw = total_noc / noc_cycles
            if (not sram_bw) and perf.get('sram_cycles'):
                sram_cycles = float(perf.get('sram_cycles') or 0.0)
                total_sram = float(traf.get('total_SRAM_read_bytes') or 0.0) + float(traf.get('total_SRAM_write_bytes') or 0.0)
                if sram_cycles > 0:
                    sram_bw = total_sram / sram_cycles
        return p_peak, float(dram_bw), float(noc_bw), float(sram_bw), label

    def _extract_ois_and_thr(ir: Dict) -> Tuple[float, float, float, float, str]:
        wl = (ir.get('workload') or {})
        ops = float(wl.get('ops') or 0.0)
        traf = (ir.get('traffic') or {})
        dram_b = float(traf.get('total_DRAM_bytes') or 0.0)
        noc_b = float(traf.get('total_NoC_bytes') or 0.0)
        sram_b = float(traf.get('total_SRAM_read_bytes') or 0.0) + float(traf.get('total_SRAM_write_bytes') or 0.0)
        oi_dram = (ops / dram_b) if dram_b > 0 else 0.0
        oi_noc = (ops / noc_b) if noc_b > 0 else 0.0
        oi_sram = (ops / sram_b) if sram_b > 0 else 0.0
        thr = float(((ir.get('performance') or {}).get('throughput_ops_per_cycle') or 0.0))
        wl_label = os.path.basename(os.path.dirname(ir.get('__path__', ''))) or (ir.get('mapping_id') or 'workload')
        return oi_dram, oi_noc, oi_sram, thr, wl_label

    # 收集每個硬體群的上限與點
    groups = []  # [{'label', 'p', 'bw_dram','bw_noc','bw_sram','points':[(oi_d,oi_n,oi_s,thr,wl,wl_type), ...]}]
    from tqdm import tqdm  # type: ignore
    for i, d in tqdm(enumerate(ir_dirs), desc="Processing directories", total=len(ir_dirs)):
        wl_dirs = _list_workload_dirs(d)
        first_ir: Optional[Dict] = None
        pts: List[Tuple[float,float,float,float,str,str]] = []
        for wdir in wl_dirs:
            ir = _best_ir_in_dir(wdir)
            if not ir:
                continue
            if first_ir is None:
                first_ir = ir
            oi_d, oi_n, oi_s, thr, wl_lab = _extract_ois_and_thr(ir)
            wl_type = str(((ir.get('workload') or {}).get('type') or 'unknown'))
            pts.append((oi_d, oi_n, oi_s, thr, wl_lab, wl_type))
        if first_ir and pts:
            p, bw_d, bw_n, bw_s, auto_lab = _extract_caps_and_bws(first_ir)
            lab = (labels[i] if labels and i < len(labels) and labels[i] else (auto_lab or os.path.basename(d)))
            groups.append({'label': lab, 'p': p, 'bw_dram': bw_d, 'bw_noc': bw_n, 'bw_sram': bw_s, 'points': pts})

    if not groups:
        raise FileNotFoundError(f"No IR files found in any of: {ir_dirs}")

    # 準備 workload type -> color（跨子圖一致）
    try:
        type_cmap = plt.get_cmap('tab10')
    except Exception:
        type_cmap = None
    default_cycle = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    all_types: List[str] = []
    for g in groups:
        for pt in g['points']:
            if len(pt) >= 6:
                all_types.append(str(pt[5]))
    unique_types = sorted(set(all_types)) if all_types else ['unknown']
    type_to_color: Dict[str, any] = {}
    for idx, t in enumerate(unique_types):
        type_to_color[t] = (type_cmap(idx % 10) if type_cmap else default_cycle[idx % len(default_cycle)])

    # 排版：每個硬體一個子圖
    n = len(groups)
    ncols = max(1, int(ncols))
    nrows = (n + ncols - 1) // ncols

    try:
        cmap = plt.get_cmap('tab10')
    except Exception:
        cmap = None

    colors = {
        'compute': '#7f7f7f',
        'dram': '#1f77b4',
        'noc': '#ff7f0e',
        'sram': '#2ca02c',
    }

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(max(12, 6*ncols), max(4.8*nrows, 4.0)), squeeze=False)

    # 依參數選擇 x 軸 OI 來源
    def _pick_x(oi_d, oi_n, oi_s):
        src = x_oi_source
        if src == 'auto':
            src = 'dram'
        return oi_d if src=='dram' else (oi_n if src=='noc' else oi_s)

    # 繪製每個子圖
    for idx, g in enumerate(groups):
        r = idx // ncols; c = idx % ncols
        ax = axes[r][c]
        p = g['p']; bw_d = g['bw_dram']; bw_n = g['bw_noc']; bw_s = g['bw_sram']

        # 收集 x 範圍
        xs = []
        for pt in g['points']:
            oi_d, oi_n, oi_s, thr, wl, wl_type = pt
            x = _pick_x(oi_d, oi_n, oi_s)
            if x > 0:
                xs.append(x)
        # knee 值也納入 x 範圍（避免線段被截斷）
        knees = []
        for bw in [bw_d, bw_n, bw_s]:
            if (bw or 0.0) > 0 and p > 0:
                knees.append(p / bw)
        xs_all = xs + knees
        if not xs_all:
            xs_all = [1e-3, 1e3]
        x_min = max(min(xs_all) * 0.5, 1e-6)
        x_max = max(max(xs_all) * 2.0, x_min * 10)

        # 畫 rooflines
        ax.set_xscale('log'); ax.set_yscale('log')
        # compute roof
        ax.plot([x_min, x_max], [p, p], color=colors['compute'], linestyle='-', linewidth=1.2, alpha=0.9, label='Compute peak')
        # memory roofs
        def _plot_mem_roof(bw: float, color: str, name: str):
            if (bw or 0.0) <= 0:
                return
            xs1 = np.logspace(np.log10(x_min), np.log10(x_max), num=160)
            ys1 = bw * xs1
            ax.plot(xs1, ys1, color=color, linestyle='--', linewidth=1.2, alpha=0.9, label=f"{name} BW")
        _plot_mem_roof(bw_d, colors['dram'], 'DRAM')
        _plot_mem_roof(bw_n, colors['noc'], 'NoC')
        _plot_mem_roof(bw_s, colors['sram'], 'SRAM')

        # 畫散點（依 workload type 著色）
        for pt in g['points']:
            oi_d, oi_n, oi_s, thr, wl, wl_type = pt
            x = _pick_x(oi_d, oi_n, oi_s)
            if x <= 0 or thr <= 0:
                continue
            candidates = []
            candidates.append(p if p > 0 else float('inf'))
            if (bw_d or 0.0) > 0:
                candidates.append(bw_d * x)
            if (bw_n or 0.0) > 0:
                candidates.append(bw_n * x)
            if (bw_s or 0.0) > 0:
                candidates.append(bw_s * x)
            roof_min = min(candidates) if candidates else float('inf')
            exceed = (thr > roof_min * 1.0000001) if math.isfinite(roof_min) else False
            y_plot = (min(thr, roof_min) if (clamp_points and math.isfinite(roof_min)) else thr)
            col = type_to_color.get(wl_type, '#444444')
            if exceed and (not clamp_points) and mark_exceed:
                ax.scatter([x], [y_plot], color=col, s=34, alpha=0.85, linewidths=0.9,
                           edgecolors='red', marker='^', zorder=6)
            else:
                ax.scatter([x], [y_plot], color=col, s=28, alpha=0.7, linewidths=0.6,
                           edgecolors='black', marker='o', zorder=5)
            if annotate:
                ax.annotate(wl, (x, y_plot), textcoords='offset points', xytext=(5, 3), fontsize=7, alpha=0.9)

        ax.set_title(f"{g['label']}")
        ax.set_xlabel(f"OI ({x_oi_source.upper() if x_oi_source!='auto' else 'DRAM'}) [ops/Byte]")
        ax.set_ylabel("Performance (ops/cycle)")
        ax.grid(True, which='both', linestyle='--', alpha=0.35)
        # 只畫一次圖例，放在每行最後一個子圖右側
        # 移除子圖各自的 legend，改為全域唯一 legend
        # if (c == ncols - 1) or (idx == n - 1):
        #     ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.02), fontsize=8, framealpha=0.85)

    # 在圖右側加入 workload type 的圖例（全域一致）
    import matplotlib.lines as mlines  # type: ignore
    type_handles = [
        mlines.Line2D([0], [0], marker='o', color='w', label=t,
                      markerfacecolor=type_to_color[t], markeredgecolor='black', markersize=7, lw=0.0)
        for t in unique_types
    ]

    # 建立全域唯一 legend（Rooflines + Workload types）
    roof_handles = [
        mlines.Line2D([0], [0], color=colors['compute'], linestyle='-', label='Compute peak'),
        mlines.Line2D([0], [0], color=colors['dram'], linestyle='--', label='DRAM BW'),
        mlines.Line2D([0], [0], color=colors['noc'], linestyle='--', label='NoC BW'),
        mlines.Line2D([0], [0], color=colors['sram'], linestyle='--', label='SRAM BW'),
    ]
    legend_handles = roof_handles + type_handles

    if title:
        fig.suptitle(title, y=0.995)
    # 為右側圖例預留空間
    fig.tight_layout(rect=[0, 0, 0.86, 0.98])
    fig.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(0.985, 0.5), fontsize=9, framealpha=0.85, title='Legend')

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out, dpi=170, bbox_inches='tight', pad_inches=0.08)
    if show and not out:
        plt.show()
    plt.close(fig)

    total_points = sum(len(g['points']) for g in groups)
    return {'count': total_points, 'saved': bool(out), 'path': out or ''}

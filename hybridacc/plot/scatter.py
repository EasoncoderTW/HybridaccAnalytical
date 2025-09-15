import os, glob, json
from typing import List, Dict, Optional, Literal, Tuple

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

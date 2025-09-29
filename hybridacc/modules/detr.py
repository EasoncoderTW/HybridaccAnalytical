from typing import Dict, List, Any, Tuple
import math

# Public API
def expand_detr_module(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    將高階 DETR 模組設定展開成 workload set JSON 結構：
    {
      "name": "detr",
      "input_image": {...},
      "workloads": [ {id, type, ...}, ... ]
    }

    依據 examples/spec/detr_spec.json 的結構：
    - backbone: { variant: 'resnet50', include_conv1: bool, include_maxpool: bool }
    - transformer: {
        encoder: { layers, ffn_dim, attn_dim, num_heads },
        decoder: { layers, tokens, ffn_dim, attn_dim, num_heads }
      }
    - include_proj: bool  // 是否在注意力中包含 Q/K/V 及輸出投影成本

    相容舊版（已存在工作區的）格式：
    - transformer: { add_encoder, add_decoder, B, H, S, D, include_proj }
    """
    name = spec.get('name') or 'detr'
    img = spec.get('input_image') or {}
    dtype_bytes = int(img.get('dtype_bytes', 2))
    N, C, H, W = int(img.get('N', 1)), int(img.get('C', 3)), int(img.get('H', 800)), int(img.get('W', 800))

    bb = spec.get('backbone') or {'variant': 'resnet50'}
    variant = (bb.get('variant') or 'resnet50').lower()
    include_conv1 = bb.get('include_conv1', True)
    include_maxpool = bb.get('include_maxpool', True)

    workloads: List[Dict[str, Any]] = []

    # Conv1
    cur_H, cur_W = H, W
    cur_C = C
    if include_conv1:
        # conv1: 7x7 s2, p3, 64 out
        workloads.append(_conv2d_wl(f"conv1_7x7_s2_64", N, cur_C, cur_H, cur_W, 64, 7, 7, 2, 3, dtype_bytes))
        cur_H, cur_W = _conv_out_hw(cur_H, cur_W, 7, 7, 2, 3)
        cur_C = 64
    # maxpool 3x3 s2 p1 -> 1/2 尺寸（不加入 workloads，只更新尺寸）
    if include_maxpool:
        cur_H, cur_W = _conv_out_hw(cur_H, cur_W, 3, 3, 2, 1)

    if variant == 'resnet50':
        stage_wls, endC, endH, endW = _gen_resnet50_stages_with_out(N, cur_C, cur_H, cur_W, dtype_bytes)
        workloads.extend(stage_wls)
        cur_C, cur_H, cur_W = endC, endH, endW
    else:
        raise ValueError(f"Unsupported backbone variant: {variant}")

    # 以 backbone 最終特徵圖推導 encoder 的序列長度 S_enc
    S_enc = int(cur_H * cur_W)

    # Transformer（新版結構）
    tr = spec.get('transformer') or {}
    include_proj_top = bool(spec.get('include_proj', True))

    if 'encoder' in tr or 'decoder' in tr:
        enc = tr.get('encoder') or {}
        dec = tr.get('decoder') or {}
        # 共同欄位（若 decoder 未指定，沿用 encoder 設定）
        enc_layers = int(enc.get('layers', 0))
        enc_ffn_dim = int(enc.get('ffn_dim', 2048))
        enc_attn_dim = int(enc.get('attn_dim', 256))
        enc_heads = int(enc.get('num_heads', 8))
        enc_head_dim = max(1, enc_attn_dim // max(1, enc_heads))

        dec_layers = int(dec.get('layers', 0))
        dec_tokens = int(dec.get('tokens', 100))
        dec_ffn_dim = int(dec.get('ffn_dim', enc_ffn_dim))
        dec_attn_dim = int(dec.get('attn_dim', enc_attn_dim))
        dec_heads = int(dec.get('num_heads', enc_heads))
        dec_head_dim = max(1, dec_attn_dim // max(1, dec_heads))

        # Encoder: 每層 Self-Attn (MHA) + FFN 兩個 GEMM
        for i in range(1, enc_layers + 1):
            workloads.append({
                'id': f'enc{i}_self_attn', 'type': 'MHA',
                'B': N, 'H': enc_heads, 'S': S_enc, 'D': enc_head_dim,
                'include_proj': include_proj_top, 'dtype_bytes': dtype_bytes
            })
            # FFN 1: (B*S_enc, attn_dim) x (attn_dim, ffn_dim)
            workloads.append({
                'id': f'enc{i}_ffn1', 'type': 'GEMM',
                'M': N * S_enc, 'K': enc_attn_dim, 'N': enc_ffn_dim, 'dtype_bytes': dtype_bytes
            })
            # FFN 2: (B*S_enc, ffn_dim) x (ffn_dim, attn_dim)
            workloads.append({
                'id': f'enc{i}_ffn2', 'type': 'GEMM',
                'M': N * S_enc, 'K': enc_ffn_dim, 'N': enc_attn_dim, 'dtype_bytes': dtype_bytes
            })

        # Decoder: 每層 Self-Attn (MHA) + Cross-Attn(以兩個 GEMM 近似) + FFN 兩個 GEMM
        for i in range(1, dec_layers + 1):
            # Self-Attn（物件查詢 tokens）
            workloads.append({
                'id': f'dec{i}_self_attn', 'type': 'MHA',
                'B': N, 'H': dec_heads, 'S': dec_tokens, 'D': dec_head_dim,
                'include_proj': include_proj_top, 'dtype_bytes': dtype_bytes
            })
            # Cross-Attn 近似：QK^T 與 Attn*V 以 GEMM 表示
            # QK^T: (B*H*tokens, S_enc) 內積 K=D_head
            workloads.append({
                'id': f'dec{i}_cross_qk', 'type': 'GEMM',
                'M': N * dec_heads * dec_tokens, 'N': S_enc, 'K': dec_head_dim, 'dtype_bytes': dtype_bytes
            })
            # Attn*V: (B*H*tokens, D_head) = (B*H*tokens, S_enc) x (S_enc, D_head)
            workloads.append({
                'id': f'dec{i}_cross_av', 'type': 'GEMM',
                'M': N * dec_heads * dec_tokens, 'N': dec_head_dim, 'K': S_enc, 'dtype_bytes': dtype_bytes
            })
            # 若計入投影：為 cross-attn 補 Q/K/V/Out 投影 GEMM
            if include_proj_top:
                # Q: (B*tokens, attn_dim) x (attn_dim, attn_dim)
                workloads.append({
                    'id': f'dec{i}_cross_q_proj', 'type': 'GEMM',
                    'M': N * dec_tokens, 'K': dec_attn_dim, 'N': dec_attn_dim, 'dtype_bytes': dtype_bytes
                })
                # K/V: 對 encoder 記憶 (B*S_enc, attn_dim)
                workloads.append({
                    'id': f'dec{i}_cross_k_proj', 'type': 'GEMM',
                    'M': N * S_enc, 'K': enc_attn_dim, 'N': dec_attn_dim, 'dtype_bytes': dtype_bytes
                })
                workloads.append({
                    'id': f'dec{i}_cross_v_proj', 'type': 'GEMM',
                    'M': N * S_enc, 'K': enc_attn_dim, 'N': dec_attn_dim, 'dtype_bytes': dtype_bytes
                })
                # Out: (B*tokens, attn_dim) x (attn_dim, attn_dim)
                workloads.append({
                    'id': f'dec{i}_cross_out_proj', 'type': 'GEMM',
                    'M': N * dec_tokens, 'K': dec_attn_dim, 'N': dec_attn_dim, 'dtype_bytes': dtype_bytes
                })
            # Decoder FFN
            workloads.append({
                'id': f'dec{i}_ffn1', 'type': 'GEMM',
                'M': N * dec_tokens, 'K': dec_attn_dim, 'N': dec_ffn_dim, 'dtype_bytes': dtype_bytes
            })
            workloads.append({
                'id': f'dec{i}_ffn2', 'type': 'GEMM',
                'M': N * dec_tokens, 'K': dec_ffn_dim, 'N': dec_attn_dim, 'dtype_bytes': dtype_bytes
            })
    else:
        # 舊版相容：簡單附加 MHA（encoder/decoder）
        tr_old = tr
        if tr_old:
            add_enc = tr_old.get('add_encoder', False)
            add_dec = tr_old.get('add_decoder', False)
            B_old = int(tr_old.get('B', N)); Hh = int(tr_old.get('H', 8)); S_old = int(tr_old.get('S', S_enc)); D_old = int(tr_old.get('D', 256))
            include_proj = bool(tr_old.get('include_proj', include_proj_top))
            if add_enc:
                workloads.append({
                    'id': 'encoder_mha', 'type': 'MHA',
                    'B': B_old, 'H': Hh, 'S': S_old, 'D': D_old, 'include_proj': include_proj, 'dtype_bytes': dtype_bytes
                })
            if add_dec:
                workloads.append({
                    'id': 'decoder_mha', 'type': 'MHA',
                    'B': B_old, 'H': Hh, 'S': S_old, 'D': D_old, 'include_proj': include_proj, 'dtype_bytes': dtype_bytes
                })

    return {
        'name': name,
        'input_image': {'N': N, 'C': C, 'H': H, 'W': W, 'dtype_bytes': dtype_bytes},
        'workloads': workloads
    }

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _conv_out_hw(H: int, W: int, R: int, S: int, stride: int, padding: int) -> Tuple[int, int]:
    Ho = (H + 2*padding - R)//stride + 1
    Wo = (W + 2*padding - S)//stride + 1
    return int(Ho), int(Wo)

def _conv2d_wl(id_: str, N: int, C: int, H: int, W: int, K: int, R: int, S: int, stride: int, padding: int, dtype_bytes: int) -> Dict[str, Any]:
    return {
        'id': id_, 'type': 'CONV2D', 'N': N, 'C': C, 'H': H, 'W': W,
        'K': K, 'R': R, 'S': S, 'stride': stride, 'padding': padding, 'dtype_bytes': dtype_bytes
    }

def _gen_stage_bottleneck(stage: int, N: int, inC: int, H: int, W: int, midC: int, outC: int, blocks: int, first_downsample: bool, dtype_bytes: int, prefix: str, workloads: List[Dict[str, Any]]):
    """生成 ResNet 瓶頸殘差區塊列表（convX_Y_*）。
    - 第一個 block 若 first_downsample=True，reduce 與 skip 使用 stride=2。
    - 其餘 blocks 使用 stride=1，且不含 skip（identity）。
    """
    curC_in = inC
    curH, curW = H, W
    for b in range(1, blocks+1):
        s = 2 if (b == 1 and first_downsample) else 1
        # reduce 1x1
        workloads.append(_conv2d_wl(f"{prefix}{stage}_{b}_reduce_1x1_{midC}", N, curC_in, curH, curW, midC, 1, 1, s, 0, dtype_bytes))
        if s == 2:
            curH, curW = _conv_out_hw(curH, curW, 1, 1, 2, 0)
        curC_in = midC
        # 3x3
        workloads.append(_conv2d_wl(f"{prefix}{stage}_{b}_3x3_{midC}", N, midC, curH, curW, midC, 3, 3, 1, 1, dtype_bytes))
        # expand 1x1
        workloads.append(_conv2d_wl(f"{prefix}{stage}_{b}_expand_1x1_{outC}", N, midC, curH, curW, outC, 1, 1, 1, 0, dtype_bytes))
        # skip 1x1（僅第一個 block 需要，當 channels 或 stride 不同）
        if b == 1 and (s == 2 or inC != outC):
            workloads.append(_conv2d_wl(f"{prefix}{stage}_{b}_skip_1x1{'_s2' if s==2 else ''}_{outC}".replace('__','_'), N, inC, H, W, outC, 1, 1, s, 0, dtype_bytes))
        # 下一個 block 的輸入
        inC = outC; curC_in = outC
    # 回傳最後的特徵圖尺寸與通道
    return outC, curH, curW

def _gen_resnet50_stages_with_out(N: int, inC0: int, H: int, W: int, dtype_bytes: int) -> Tuple[List[Dict[str, Any]], int, int, int]:
    """按照 ResNet-50 backbone 產生與 examples/workload_sets/detr.json 一致的 conv 工作負載，同時回傳最終 (C,H,W)。
    起始通道 inC0 取決於是否包含 conv1（若包含通常為 64，否則為輸入 C）。
    """
    out: List[Dict[str, Any]] = []
    inC, curH, curW = inC0, H, W
    # conv2_x: blocks=3, no downsample in first block
    inC, curH, curW = _emit_stage(out, stage=2, N=N, inC=inC, H=curH, W=curW, midC=64, outC=256, blocks=3, first_downsample=False, dtype_bytes=dtype_bytes)
    # conv3_x: blocks=4, first downsample
    inC, curH, curW = _emit_stage(out, stage=3, N=N, inC=inC, H=curH, W=curW, midC=128, outC=512, blocks=4, first_downsample=True, dtype_bytes=dtype_bytes)
    # conv4_x: blocks=6, first downsample
    inC, curH, curW = _emit_stage(out, stage=4, N=N, inC=inC, H=curH, W=curW, midC=256, outC=1024, blocks=6, first_downsample=True, dtype_bytes=dtype_bytes)
    # conv5_x: blocks=3, first downsample
    inC, curH, curW = _emit_stage(out, stage=5, N=N, inC=inC, H=curH, W=curW, midC=512, outC=2048, blocks=3, first_downsample=True, dtype_bytes=dtype_bytes)
    return out, inC, curH, curW

def _emit_stage(out_list: List[Dict[str, Any]], stage: int, N: int, inC: int, H: int, W: int, midC: int, outC: int, blocks: int, first_downsample: bool, dtype_bytes: int) -> Tuple[int,int,int]:
    prefix = 'conv'
    curC_in = inC
    curH, curW = H, W
    for b in range(1, blocks+1):
        s = 2 if (b == 1 and first_downsample) else 1
        out_list.append(_conv2d_wl(f"{prefix}{stage}_{b}_reduce_1x1{'_s2' if s==2 else ''}_{midC}".replace('__','_'), N, curC_in, curH, curW, midC, 1, 1, s, 0, dtype_bytes))
        if s == 2:
            curH, curW = _conv_out_hw(curH, curW, 1, 1, 2, 0)
        out_list.append(_conv2d_wl(f"{prefix}{stage}_{b}_3x3_{midC}", N, midC, curH, curW, midC, 3, 3, 1, 1, dtype_bytes))
        out_list.append(_conv2d_wl(f"{prefix}{stage}_{b}_expand_1x1_{outC}", N, midC, curH, curW, outC, 1, 1, 1, 0, dtype_bytes))
        if b == 1 and (s == 2 or curC_in != outC):
            out_list.append(_conv2d_wl(f"{prefix}{stage}_{b}_skip_1x1{'_s2' if s==2 else ''}_{outC}".replace('__','_'), N, curC_in, H, W, outC, 1, 1, s, 0, dtype_bytes))
        curC_in = outC
    return curC_in, curH, curW

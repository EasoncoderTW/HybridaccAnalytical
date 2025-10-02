from typing import Dict
from ..core.types import MappingStrategy, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..core.log import debug, is_debug
import math
class MemoryTrafficEstimator:
    @staticmethod
    def estimate(mapping: MappingStrategy) -> Dict[str, float]:
        wl = mapping.workload
        dtype = getattr(wl, 'dtype_bytes', 2)
        tiling = mapping.tiling.tile_size_dict()
        # Default zeros structure (新增 DRAM_*_read/write 細分；保留舊聚合欄位 *_bytes 以相容)
        traffic: Dict[str, float] = {
            # New fine-grained DRAM
            'DRAM_weight_read_bytes': 0.0, 'DRAM_weight_write_bytes': 0.0,
            'DRAM_input_read_bytes': 0.0,  'DRAM_input_write_bytes': 0.0,
            'DRAM_output_read_bytes': 0.0, 'DRAM_output_write_bytes': 0.0,
            # Legacy aggregated (will be filled after computation)
            'DRAM_weight_bytes': 0.0, 'DRAM_input_bytes': 0.0, 'DRAM_output_bytes': 0.0,
            # SRAM
            'SRAM_weight_read_bytes': 0.0, 'SRAM_weight_write_bytes': 0.0,
            'SRAM_input_read_bytes': 0.0, 'SRAM_input_write_bytes': 0.0,
            'SRAM_psum_read_bytes': 0.0, 'SRAM_psum_write_bytes': 0.0,
            'SRAM_output_read_bytes': 0.0, 'SRAM_output_write_bytes': 0.0,
            # NoC
            'NoC_weight_bytes': 0.0, 'NoC_input_bytes': 0.0, 'NoC_output_bytes': 0.0,
            # 專屬 MHA: P1->P2 傳輸（不併入 total_NoC，避免在 perf 重複計算）
            'NoC_transfer_bytes': 0.0,
            # phase breakdown（可選，用於診斷）
            'P1_DRAM_input_read_bytes': 0.0,
            'P2_DRAM_weight_read_bytes': 0.0,
            'P2_DRAM_output_write_bytes': 0.0,
            'memory_model': 'simple-v2'
        }
        if isinstance(wl, Conv2DWorkload):
            N,K,Ho_full,Wo_full = wl.out_shape()
            K_tile = tiling.get('K', K)
            C_tile = min(tiling.get('C', wl.C), wl.C) # 避免 C_tile > C
            Ho_t = tiling.get('Ho', Ho_full)
            Wo_t = Wo_full  # 未拆 Wo
            stride = wl.stride
            Hin_tile = (Ho_t - 1) * stride + wl.R
            Win_tile = Wo_full
            # 計算各層 buffer size (bytes)
            B_w = K_tile * C_tile * wl.R * wl.S * dtype
            B_i = C_tile * Hin_tile * Win_tile * dtype
            B_o = K_tile * Ho_t * Wo_t * dtype
            # 計算 tile counts
            T_M = (K + K_tile - 1) // K_tile # output channel tiles
            T_H = (Ho_full + Ho_t - 1) // Ho_t # output height tiles
            T_C = (wl.C + C_tile - 1) // C_tile # input channel tiles
            T_W = 1 # 未拆 Wo
            # 根據 metadata 的 arrays 並行模式
            meta = getattr(mapping, 'metadata', None) or {}
            arrays_parallel = meta.get('arrays_parallel') if isinstance(meta, dict) else None
            arrays_used = 1
            try:
                arrays_used = max(1, int(meta.get('arrays_used', 1))) if isinstance(meta, dict) else 1
            except Exception:
                arrays_used = 1
            # Ho 並行：權重 DRAM 讀取以 waves=ceil(T_H/arrays_used)
            if arrays_parallel == 'Ho':
                TH_effective = int(math.ceil(T_H / max(1, arrays_used)))
            else:
                TH_effective = T_H
            # K 並行：輸入 DRAM 讀取以輪數 waves=ceil(T_M/arrays_used)
            if arrays_parallel == 'K':
                TM_effective = int(math.ceil(T_M / max(1, arrays_used)))
            else:
                TM_effective = T_M
            # DRAM: weight/input 讀，output 寫
            weight_read = float(B_w * T_M * TH_effective * T_C * T_W)
            input_read  = float(B_i * TM_effective * T_H * T_C * T_W)
            output_write = float(B_o * T_M * T_H)
            traffic['DRAM_weight_read_bytes'] = weight_read
            traffic['DRAM_input_read_bytes']  = input_read
            traffic['DRAM_output_write_bytes']= output_write
            # SRAM counts（維持保守：SRAM input read 仍以原 T_M 計）
            traffic['SRAM_weight_read_bytes'] = weight_read
            traffic['SRAM_input_read_bytes']  = float(B_i * T_M * T_H * T_C * T_W)
            traffic['SRAM_psum_read_bytes']   = float(B_o * T_M * T_H * T_C * (T_W - 1))
            traffic['SRAM_psum_write_bytes']  = float(B_o * T_M * T_H * T_C * T_W)
            traffic['SRAM_output_read_bytes'] = float(B_o * T_M * T_H)
            if is_debug():
                if arrays_parallel == 'Ho':
                    debug(f"[MemTraffic][CONV2D] H-parallel broadcast weights: arrays_used={arrays_used}, T_H={T_H} -> TH_eff={TH_effective}")
                if arrays_parallel == 'K':
                    debug(f"[MemTraffic][CONV2D] K-parallel broadcast inputs: arrays_used={arrays_used}, T_M={T_M} -> TM_eff={TM_effective}")
        elif isinstance(wl, GEMMWorkload):
            Mt = tiling.get('M', wl.M); Nt = tiling.get('N', wl.N); Kt = tiling.get('K', wl.K)
            TM = (wl.M + Mt - 1) // Mt; TN = (wl.N + Nt - 1) // Nt; TK = (wl.K + Kt - 1) // Kt
            B_w = Kt * Nt * dtype; B_i = Mt * Kt * dtype; B_o = Mt * Nt * dtype
            weight_read = float(B_w * TN * TK)
            input_read  = float(B_i * TM * TK)
            output_write= float(B_o * TM * TN)
            traffic['DRAM_weight_read_bytes'] = weight_read
            traffic['DRAM_input_read_bytes']  = input_read
            traffic['DRAM_output_write_bytes']= output_write
            traffic['SRAM_weight_read_bytes'] = weight_read
            traffic['SRAM_input_read_bytes']  = input_read
            traffic['SRAM_psum_write_bytes']  = float(B_o * TM * TN * TK)
            traffic['SRAM_psum_read_bytes']   = float(B_o * TM * TN * (TK - 1))
            traffic['SRAM_output_read_bytes'] = output_write
            if is_debug():
                debug(f"[MemTraffic][GEMM] Mt={Mt:,} Nt={Nt:,} Kt={Kt:,} TM={TM:,} TN={TN:,} TK={TK:,} => DRAM(Rw/Ri/Wo)={weight_read:,.0f}/{input_read:,.0f}/{output_write:,.0f}")
        elif isinstance(wl, MHAWorkload):
            # 兩階段流量：
            # - Phase1: 讀 Q、K；產生 Attention (B*H*S_q*S_k) 寫入 SRAM，並透過 NoC 傳給 Phase2 DLB（DLB->DLB）。
            # - Phase2: 讀 V 為 weight；讀取 Attention（由 SRAM 接收）；寫回 Output。
            q_bytes = float(wl.B * wl.H * wl.S_q * wl.D * dtype)
            k_bytes = float(wl.B * wl.H * wl.S_k * wl.D * dtype)
            v_bytes = float(wl.B * wl.H * wl.S_k * wl.D * dtype)
            o_bytes = float(wl.B * wl.H * wl.S_q * wl.D * dtype)
            attn_bytes = float(wl.B * wl.H * wl.S_q * wl.S_k * dtype)
            # Phase1 DRAM reads: Q, K
            traffic['P1_DRAM_input_read_bytes'] = q_bytes + k_bytes
            traffic['DRAM_input_read_bytes'] += traffic['P1_DRAM_input_read_bytes']
            # Phase1 SRAM: 生成 Attention，視為 psum/output 寫
            traffic['SRAM_psum_write_bytes'] += attn_bytes
            # P1->P2 NoC 傳輸（不併入 total_NoC）
            traffic['NoC_transfer_bytes'] = attn_bytes
            # Phase2 DRAM reads: V 作為 weight
            traffic['P2_DRAM_weight_read_bytes'] = v_bytes
            traffic['DRAM_weight_read_bytes'] += v_bytes
            # Phase2 SRAM: 讀取 Attention（由 P1 產生），視為 psum/input 讀
            traffic['SRAM_psum_read_bytes'] += attn_bytes
            # Phase2 DRAM write: Output
            traffic['P2_DRAM_output_write_bytes'] = o_bytes
            traffic['DRAM_output_write_bytes'] += o_bytes
            if is_debug():
                debug(f"[MemTraffic][MHA] Q={q_bytes:,.0f} K={k_bytes:,.0f} V={v_bytes:,.0f} O={o_bytes:,.0f} Attn={attn_bytes:,.0f} (NoC_transfer)")
        # 填 legacy 聚合欄位 (讀+寫)
        traffic['DRAM_weight_bytes'] = traffic['DRAM_weight_read_bytes'] + traffic['DRAM_weight_write_bytes']
        traffic['DRAM_input_bytes']  = traffic['DRAM_input_read_bytes'] + traffic['DRAM_input_write_bytes']
        traffic['DRAM_output_bytes'] = traffic['DRAM_output_read_bytes'] + traffic['DRAM_output_write_bytes']
        # Aggregate totals（注意：不將 NoC_transfer_bytes 併入 total_NoC，避免與 perf 模型重複計算）
        traffic['total_DRAM_bytes'] = (traffic['DRAM_weight_bytes'] + traffic['DRAM_input_bytes'] + traffic['DRAM_output_bytes'])
        traffic['total_SRAM_read_bytes'] = (traffic['SRAM_weight_read_bytes'] + traffic['SRAM_input_read_bytes'] +
                                            traffic['SRAM_psum_read_bytes'] + traffic['SRAM_output_read_bytes'])
        traffic['total_SRAM_write_bytes'] = (traffic['SRAM_weight_write_bytes'] + traffic['SRAM_input_write_bytes'] +
                                             traffic['SRAM_psum_write_bytes'] + traffic['SRAM_output_write_bytes'])
        traffic['total_NoC_bytes'] = traffic['NoC_weight_bytes'] + traffic['NoC_input_bytes'] + traffic['NoC_output_bytes']
        return traffic

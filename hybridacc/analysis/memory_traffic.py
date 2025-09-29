from typing import Dict
from ..core.types import MappingStrategy, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..core.log import debug, is_debug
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
            'memory_model': 'simple-v1'
        }
        if isinstance(wl, Conv2DWorkload):
            N,K,Ho_full,Wo_full = wl.out_shape()
            K_tile = tiling.get('K', K)
            C_tile = tiling.get('C', wl.C)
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
            # DRAM: weight/input 讀，output 寫（假設無 DRAM read-back 部分和）
            weight_read = float(B_w * T_M * T_H * T_C * T_W)
            input_read  = float(B_i * T_M * T_H * T_C * T_W)
            output_write = float(B_o * T_M * T_H)
            traffic['DRAM_weight_read_bytes'] = weight_read
            traffic['DRAM_input_read_bytes']  = input_read
            traffic['DRAM_output_write_bytes']= output_write
            # SRAM counts (沿用原邏輯)
            traffic['SRAM_weight_read_bytes'] = weight_read
            traffic['SRAM_input_read_bytes']  = float(B_i * T_M * T_H * T_C * T_W)
            traffic['SRAM_psum_read_bytes']   = float(B_o * T_M * T_H * T_C * (T_W - 1))
            traffic['SRAM_psum_write_bytes']  = float(B_o * T_M * T_H * T_C * T_W)
            traffic['SRAM_output_read_bytes'] = float(B_o * T_M * T_H)
            if is_debug():
                debug(f"[MemTraffic][CONV2D] K_tile={K_tile:,} C_tile={C_tile:,} Ho_t={Ho_t:,} counts TM={T_M:,} TH={T_H:,} TC={T_C:,} => DRAM(Rw/Ri/Wo)={weight_read:,.0f}/{input_read:,.0f}/{output_write:,.0f}")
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
            St = tiling.get('S', wl.S); Dt = tiling.get('D', wl.D); Ht = tiling.get('H', wl.H)
            TS = (wl.S + St -1)//St; TD = (wl.D + Dt -1)//Dt; TH = (wl.H + Ht -1)//Ht
            qkv_tile_bytes = wl.B * Ht * St * Dt * dtype
            # 簡化：Q,K,V 皆讀；輸出寫
            input_read = float(qkv_tile_bytes * (TS * TD * TH) * 3)
            output_write = float(qkv_tile_bytes * TS * TD * TH)
            traffic['DRAM_input_read_bytes'] = input_read
            traffic['DRAM_output_write_bytes'] = output_write
            traffic['SRAM_input_read_bytes'] = input_read
            traffic['SRAM_output_read_bytes'] = output_write
            # 注意力暫存近似視為 SRAM psum 寫
            traffic['SRAM_psum_write_bytes'] = float(wl.B * Ht * St * St * dtype * TS * TH)
            if is_debug():
                debug(f"[MemTraffic][MHA] St={St:,} Dt={Dt:,} Ht={Ht:,} TS={TS:,} TD={TD:,} TH={TH:,} => DRAM(Ri/Wo)={input_read:,.0f}/{output_write:,.0f}")
        # 填 legacy 聚合欄位 (讀+寫)
        traffic['DRAM_weight_bytes'] = traffic['DRAM_weight_read_bytes'] + traffic['DRAM_weight_write_bytes']
        traffic['DRAM_input_bytes']  = traffic['DRAM_input_read_bytes'] + traffic['DRAM_input_write_bytes']
        traffic['DRAM_output_bytes'] = traffic['DRAM_output_read_bytes'] + traffic['DRAM_output_write_bytes']
        # Aggregate totals
        traffic['total_DRAM_bytes'] = (traffic['DRAM_weight_bytes'] + traffic['DRAM_input_bytes'] + traffic['DRAM_output_bytes'])
        traffic['total_SRAM_read_bytes'] = (traffic['SRAM_weight_read_bytes'] + traffic['SRAM_input_read_bytes'] +
                                            traffic['SRAM_psum_read_bytes'] + traffic['SRAM_output_read_bytes'])
        traffic['total_SRAM_write_bytes'] = (traffic['SRAM_weight_write_bytes'] + traffic['SRAM_input_write_bytes'] +
                                             traffic['SRAM_psum_write_bytes'] + traffic['SRAM_output_write_bytes'])
        traffic['total_NoC_bytes'] = traffic['NoC_weight_bytes'] + traffic['NoC_input_bytes'] + traffic['NoC_output_bytes']
        return traffic

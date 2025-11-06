import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
from ..core.types import (MappingStrategy, TilingStrategy, TileDimension, SpatialMapping,
                          TileDimension, TilingStrategy, HierarchicalDataflow, TemporalSchedule,
                          TemporalScheduleStep, SRAMManager, Workload, DataflowType,
                          Conv2DWorkload, GEMMWorkload, MHAWorkload, HardwareConfig, TensorInfo, TensorType, TensorLifeTime, TensorLifeTimeBlock, TensorPositionType)
from ..validation.constraints import ConstraintChecker
from ..core.log import debug, is_debug
from tqdm import tqdm

def gen_tensor_lifetime_report_html(tensor_pool: Dict) -> str:
    """
    Generate HTML report for tensor lifetimes with multiple SRAM blocks, LOAD/STORE.
    Supports horizontal scrolling for large number of steps and many tensors.
    Now includes SRAM usage timeline at the top and memory access statistics.
    """
    import math
    from tqdm import tqdm

    # 計算 DRAM 和 SRAM 存取統計
    dram_read_bytes = 0    # LOAD 操作
    dram_write_bytes = 0   # STORE 操作
    sram_read_bytes = 0    # 從 SRAM 讀取（SRAM 期間的總量）
    sram_write_bytes = 0   # 寫入 SRAM（LOAD 時寫入）

    for tensor, lifetime in tensor_pool.items():
        tensor_size = tensor.size_bytes()
        for block in lifetime.lifetime:
            if block.position == TensorPositionType.LOAD:
                # LOAD: DRAM 讀取，SRAM 寫入
                dram_read_bytes += tensor_size * (block.end_step - block.start_step)
                sram_write_bytes += tensor_size * (block.end_step - block.start_step)
            elif block.position == TensorPositionType.STORE:
                # STORE: SRAM 讀取，DRAM 寫入
                sram_read_bytes += tensor_size * (block.end_step - block.start_step)
                dram_write_bytes += tensor_size * (block.end_step - block.start_step)
            elif block.position == TensorPositionType.SRAM:
                # SRAM: 在 SRAM 中被多次讀取（估算每個 step 讀取一次）
                sram_read_bytes += tensor_size * (block.end_step - block.start_step)

    # 計算總量和比率
    total_dram_bytes = dram_read_bytes + dram_write_bytes
    total_sram_bytes = sram_read_bytes + sram_write_bytes
    total_all_bytes = total_dram_bytes + total_sram_bytes

    def format_bytes(bytes_val):
        if bytes_val >= 1024**3:
            return f"{bytes_val/(1024**3):.2f} GB"
        elif bytes_val >= 1024**2:
            return f"{bytes_val/(1024**2):.2f} MB"
        elif bytes_val >= 1024:
            return f"{bytes_val/1024:.2f} KB"
        else:
            return f"{bytes_val} B"

    html = "<html><head><title>Tensor Lifetime Report</title>"
    html += "<style>"
    html += "  body { font-family: Arial, sans-serif; margin: 20px; }"
    html += "  .stats-container { display: flex; justify-content: space-around; margin-bottom: 20px; }"
    html += "  .stats-table { border-collapse: collapse; margin: 10px; }"
    html += "  .stats-table th, .stats-table td { border: 1px solid #ddd; padding: 8px; text-align: left; }"
    html += "  .stats-table th { background-color: #f2f2f2; }"
    html += "  .chart-container { display: flex; justify-content: space-around; margin-bottom: 20px; }"
    html += "  .timeline-container { width: 100%; height: 900px; overflow: auto; border: 1px solid #ccc; }"
    html += "  .tensor-label { font-size: 9px; fill: black; font-family: monospace; }"
    html += "  .sram-usage-text { font-size: 7px; fill: white; font-weight: bold; font-family: monospace; }"
    html += "  .sram-axis-label { font-size: 8px; fill: black; font-family: monospace; }"
    html += "  .tensor-label-bg { fill: rgba(255, 255, 255, 0.9); stroke: #ccc; stroke-width: 0.5; }"
    html += "</style>"
    html += "</head><body>"
    html += "<h1>Tensor Lifetime Report</h1>"

    # 加入統計表
    html += "<h2>Memory Access Statistics</h2>"
    html += "<div class='stats-container'>"

    # DRAM 統計表
    html += "<table class='stats-table'>"
    html += "<tr><th colspan='3'>DRAM Access</th></tr>"
    html += "<tr><th>Operation</th><th>Bytes</th><th>Percentage</th></tr>"
    dram_read_pct = (dram_read_bytes / total_all_bytes * 100) if total_all_bytes > 0 else 0
    dram_write_pct = (dram_write_bytes / total_all_bytes * 100) if total_all_bytes > 0 else 0
    dram_total_pct = (total_dram_bytes / total_all_bytes * 100) if total_all_bytes > 0 else 0
    html += f"<tr><td>Read</td><td>{format_bytes(dram_read_bytes)}</td><td>{dram_read_pct:.1f}%</td></tr>"
    html += f"<tr><td>Write</td><td>{format_bytes(dram_write_bytes)}</td><td>{dram_write_pct:.1f}%</td></tr>"
    html += f"<tr><td><strong>Total</strong></td><td><strong>{format_bytes(total_dram_bytes)}</strong></td><td><strong>{dram_total_pct:.1f}%</strong></td></tr>"
    html += "</table>"

    # SRAM 統計表
    html += "<table class='stats-table'>"
    html += "<tr><th colspan='3'>SRAM Access</th></tr>"
    html += "<tr><th>Operation</th><th>Bytes</th><th>Percentage</th></tr>"
    sram_read_pct = (sram_read_bytes / total_all_bytes * 100) if total_all_bytes > 0 else 0
    sram_write_pct = (sram_write_bytes / total_all_bytes * 100) if total_all_bytes > 0 else 0
    sram_total_pct = (total_sram_bytes / total_all_bytes * 100) if total_all_bytes > 0 else 0
    html += f"<tr><td>Read</td><td>{format_bytes(sram_read_bytes)}</td><td>{sram_read_pct:.1f}%</td></tr>"
    html += f"<tr><td>Write</td><td>{format_bytes(sram_write_bytes)}</td><td>{sram_write_pct:.1f}%</td></tr>"
    html += f"<tr><td><strong>Total</strong></td><td><strong>{format_bytes(total_sram_bytes)}</strong></td><td><strong>{sram_total_pct:.1f}%</strong></td></tr>"
    html += "</table>"
    html += "</div>"

    # 加入圓餅圖和長條圖
    html += "<h2>Memory Access Visualization</h2>"
    html += "<div class='chart-container'>"

    # 圓餅圖 - DRAM vs SRAM
    html += "<div>"
    html += "<h3>DRAM vs SRAM Access Distribution</h3>"
    html += "<svg width='300' height='300'>"

    # 圓餅圖計算
    center_x, center_y, radius = 150, 150, 80
    if total_all_bytes > 0:
        dram_angle = (total_dram_bytes / total_all_bytes) * 360
        sram_angle = (total_sram_bytes / total_all_bytes) * 360

        # DRAM 扇形
        dram_end_angle = dram_angle
        dram_x = center_x + radius * math.cos(math.radians(dram_end_angle))
        dram_y = center_y + radius * math.sin(math.radians(dram_end_angle))
        large_arc = 1 if dram_angle > 180 else 0
        html += f"<path d='M {center_x} {center_y} L {center_x + radius} {center_y} A {radius} {radius} 0 {large_arc} 1 {dram_x} {dram_y} Z' fill='#ff6b6b' stroke='white' stroke-width='2'/>"

        # SRAM 扇形
        sram_start_angle = dram_angle
        sram_end_angle = 360
        sram_x1 = center_x + radius * math.cos(math.radians(sram_start_angle))
        sram_y1 = center_y + radius * math.sin(math.radians(sram_start_angle))
        large_arc = 1 if sram_angle > 180 else 0
        html += f"<path d='M {center_x} {center_y} L {sram_x1} {sram_y1} A {radius} {radius} 0 {large_arc} 1 {center_x + radius} {center_y} Z' fill='#4ecdc4' stroke='white' stroke-width='2'/>"

    # 圓餅圖圖例
    html += "<rect x='10' y='10' width='15' height='15' fill='#ff6b6b'/>"
    html += f"<text x='30' y='22' font-size='12'>DRAM ({dram_total_pct:.1f}%)</text>"
    html += "<rect x='10' y='30' width='15' height='15' fill='#4ecdc4'/>"
    html += f"<text x='30' y='42' font-size='12'>SRAM ({sram_total_pct:.1f}%)</text>"
    html += "</svg>"
    html += "</div>"

    # 長條圖 - 詳細存取類型
    html += "<div>"
    html += "<h3>Detailed Access Patterns</h3>"
    html += "<svg width='400' height='300'>"

    # 長條圖參數
    bar_width = 60
    bar_spacing = 80
    max_height = 200
    base_y = 250

    # 找出最大值用於縮放
    max_bytes = max(dram_read_bytes, dram_write_bytes, sram_read_bytes, sram_write_bytes)
    if max_bytes > 0:
        # DRAM Read
        height1 = (dram_read_bytes / max_bytes) * max_height
        html += f"<rect x='20' y='{base_y - height1}' width='{bar_width}' height='{height1}' fill='#ff9999'/>"
        html += f"<text x='50' y='{base_y + 15}' text-anchor='middle' font-size='10'>DRAM Read</text>"
        html += f"<text x='50' y='{base_y - height1 - 5}' text-anchor='middle' font-size='9'>{format_bytes(dram_read_bytes)}</text>"

        # DRAM Write
        height2 = (dram_write_bytes / max_bytes) * max_height
        html += f"<rect x='{20 + bar_spacing}' y='{base_y - height2}' width='{bar_width}' height='{height2}' fill='#ff6b6b'/>"
        html += f"<text x='{50 + bar_spacing}' y='{base_y + 15}' text-anchor='middle' font-size='10'>DRAM Write</text>"
        html += f"<text x='{50 + bar_spacing}' y='{base_y - height2 - 5}' text-anchor='middle' font-size='9'>{format_bytes(dram_write_bytes)}</text>"

        # SRAM Read
        height3 = (sram_read_bytes / max_bytes) * max_height
        html += f"<rect x='{20 + bar_spacing * 2}' y='{base_y - height3}' width='{bar_width}' height='{height3}' fill='#7fdbda'/>"
        html += f"<text x='{50 + bar_spacing * 2}' y='{base_y + 15}' text-anchor='middle' font-size='10'>SRAM Read</text>"
        html += f"<text x='{50 + bar_spacing * 2}' y='{base_y - height3 - 5}' text-anchor='middle' font-size='9'>{format_bytes(sram_read_bytes)}</text>"

        # SRAM Write
        height4 = (sram_write_bytes / max_bytes) * max_height
        html += f"<rect x='{20 + bar_spacing * 3}' y='{base_y - height4}' width='{bar_width}' height='{height4}' fill='#4ecdc4'/>"
        html += f"<text x='{50 + bar_spacing * 3}' y='{base_y + 15}' text-anchor='middle' font-size='10'>SRAM Write</text>"
        html += f"<text x='{50 + bar_spacing * 3}' y='{base_y - height4 - 5}' text-anchor='middle' font-size='9'>{format_bytes(sram_write_bytes)}</text>"

    html += "</svg>"
    html += "</div>"
    html += "</div>"

    html += "<h2>Tensor Lifetime Timeline with SRAM Usage</h2>"
    html += "<div class='timeline-container'>"

    # Compute max_step safely
    all_blocks = [block.end_step for r in tensor_pool.values() for block in r.lifetime]
    max_step = max(all_blocks) if all_blocks else 1
    num_tensors = len(tensor_pool)

    # Calculate SRAM usage over time
    sram_usage_by_step = {}
    for step in range(max_step + 1):
        total_sram_usage = 0
        for tensor, lifetime in tensor_pool.items():
            for block in lifetime.lifetime:
                if (block.position == TensorPositionType.SRAM and
                    block.start_step <= step < block.end_step):
                    total_sram_usage += tensor.size_bytes()
        sram_usage_by_step[step] = total_sram_usage

    # Calculate max SRAM usage for scaling
    max_sram_usage = max(sram_usage_by_step.values()) if sram_usage_by_step else 1

    # 計算最長的 tensor 名稱長度來動態調整 label 區域大小
    max_tensor_name_length = max(len(str(t)) for t in tensor_pool.keys()) if tensor_pool else 20
    label_margin = max(300, max_tensor_name_length * 8)  # 動態調整 label 區域寬度

    # Layout parameters - 調整以適應完整文字顯示
    step_width = max(3, min(8, 6000 / max_step))
    total_width = max_step * step_width
    svg_total_width = total_width + label_margin

    # SRAM usage chart parameters
    sram_chart_height = 100
    sram_chart_margin = 25

    # Tensor lifetime parameters
    row_height = 14  # 增加行高以容納更大的文字
    y_gap = 2
    tensor_chart_start_y = sram_chart_height + sram_chart_margin
    tensor_chart_height = num_tensors * (row_height + y_gap)

    svg_height = sram_chart_height + sram_chart_margin + tensor_chart_height + 30

    html += f"<svg width='{math.ceil(svg_total_width)}px' height='{svg_height}px' xmlns='http://www.w3.org/2000/svg'>"

    # ...existing SRAM usage chart code...
    html += f"<rect x='0' y='0' width='{total_width}' height='{sram_chart_height}' fill='#f0f0f0' stroke='#ccc' />"
    html += f"<text x='10' y='15' class='sram-axis-label' font-weight='bold'>SRAM Usage (Bytes)</text>"

    # Draw SRAM usage bars and line chart
    prev_x, prev_y = 0, sram_chart_height
    for step in range(max_step):
        usage = sram_usage_by_step.get(step, 0)
        usage_ratio = usage / max_sram_usage if max_sram_usage > 0 else 0

        x_start = step * step_width
        x_end = (step + 1) * step_width
        bar_height = usage_ratio * (sram_chart_height - 30)
        bar_y = sram_chart_height - bar_height

        # Draw bar
        if usage_ratio > 0.8:
            bar_color = "#ff4444"
        elif usage_ratio > 0.6:
            bar_color = "#ffaa00"
        else:
            bar_color = "#44aa44"

        html += f"<rect x='{x_start}' y='{bar_y}' width='{x_end - x_start}' height='{bar_height}' fill='{bar_color}' opacity='0.7' />"

        # Draw line connecting usage points
        curr_x = x_start + (x_end - x_start) / 2
        curr_y = bar_y
        if step > 0:
            html += f"<line x1='{prev_x}' y1='{prev_y}' x2='{curr_x}' y2='{curr_y}' stroke='#333' stroke-width='1.5' />"
        prev_x, prev_y = curr_x, curr_y

        # Usage text display
        if bar_height > 20 and step_width > 15 and step % max(1, int(50 / step_width)) == 0:
            usage_mb = usage / (1024 * 1024)
            if usage_mb >= 1:
                html += f"<text x='{curr_x}' y='{curr_y + bar_height/2}' class='sram-usage-text' text-anchor='middle'>{usage_mb:.1f}MB</text>"
            elif usage > 1024:
                usage_kb = usage / 1024
                html += f"<text x='{curr_x}' y='{curr_y + bar_height/2}' class='sram-usage-text' text-anchor='middle'>{usage_kb:.0f}K</text>"

    # Draw SRAM usage Y-axis labels
    for i in range(6):
        ratio = i / 5.0
        y_pos = sram_chart_height - ratio * (sram_chart_height - 30)
        usage_value = ratio * max_sram_usage
        if usage_value >= 1024 * 1024:
            label = f"{usage_value/(1024*1024):.1f}MB"
        elif usage_value >= 1024:
            label = f"{usage_value/1024:.0f}KB"
        else:
            label = f"{usage_value:.0f}B"
        html += f"<text x='5' y='{y_pos}' class='sram-axis-label' font-size='7px'>{label}</text>"
        html += f"<line x1='0' y1='{y_pos}' x2='{total_width}' y2='{y_pos}' stroke='#ddd' stroke-width='0.5' opacity='0.5' />"

    # Color mapping for tensor blocks
    colors = {
        TensorType.INPUT: {TensorPositionType.LOAD: "#0000FF", TensorPositionType.SRAM: "#FFA500", TensorPositionType.STORE: "#FF0000"},
        TensorType.WEIGHT: {TensorPositionType.LOAD: "#0000FF", TensorPositionType.SRAM: "#008000", TensorPositionType.STORE: "#FF0000"},
        TensorType.OUTPUT: {TensorPositionType.LOAD: "#0000FF", TensorPositionType.SRAM: "#9370DB", TensorPositionType.STORE: "#FF0000"}
    }

    # Draw tensor lifetime blocks
    progress = tqdm(enumerate(tensor_pool.items()), total=num_tensors, desc="[Report] Generating SVG")
    for i, (t, r) in progress:
        y = tensor_chart_start_y + i * (row_height + y_gap)

        # Draw blocks
        for block in r.lifetime:
            x_start = block.start_step * step_width
            x_end = block.end_step * step_width
            if x_end == x_start:
                continue  # skip zero-length blocks
            color = colors[t.type][block.position]
            html += f"<rect x='{x_start}' y='{y}' width='{x_end - x_start}' height='{row_height}' fill='{color}' />"

        # 完整顯示 tensor 名稱 - 不截斷
        if r.lifetime:
            tensor_name = str(t)  # 保持完整名稱，不截斷

            # 固定在右側顯示完整 label
            x_label = total_width + 5
            label_width = max(label_margin - 10, len(tensor_name) * 7)  # 動態計算足夠的寬度

            # 添加背景矩形 - 確保足夠寬度
            html += f"<rect x='{x_label}' y='{y}' width='{label_width}' height='{row_height}' class='tensor-label-bg' />"

            # 添加完整文字 - 不截斷
            html += f"<text x='{x_label + 3}' y='{y + row_height - 3}' class='tensor-label'>{tensor_name}</text>"

    # 在 tensor 區域添加步驟刻度
    step_scale_y = tensor_chart_start_y - 5
    for step in range(0, max_step + 1, max(1, max_step // 20)):
        x_pos = step * step_width
        html += f"<line x1='{x_pos}' y1='{step_scale_y}' x2='{x_pos}' y2='{step_scale_y + 3}' stroke='#666' stroke-width='1' />"
        html += f"<text x='{x_pos}' y='{step_scale_y - 2}' class='sram-axis-label' font-size='7px' text-anchor='middle'>{step}</text>"

    # Add legend for SRAM usage colors
    legend_y = svg_height - 20
    html += f"<text x='10' y='{legend_y}' class='sram-axis-label' font-size='8px'>SRAM Usage: </text>"
    html += f"<rect x='80' y='{legend_y-8}' width='15' height='8' fill='#44aa44' />"
    html += f"<text x='100' y='{legend_y}' class='sram-axis-label' font-size='7px'>Low (&lt;60%) </text>"
    html += f"<rect x='160' y='{legend_y-8}' width='15' height='8' fill='#ffaa00' />"
    html += f"<text x='180' y='{legend_y}' class='sram-axis-label' font-size='7px'>Med (60-80%) </text>"
    html += f"<rect x='250' y='{legend_y-8}' width='15' height='8' fill='#ff4444' />"
    html += f"<text x='270' y='{legend_y}' class='sram-axis-label' font-size='7px'>High (&gt;80%)</text>"

    # Add tensor type legend
    legend_tensor_y = legend_y - 15
    html += f"<text x='10' y='{legend_tensor_y}' class='sram-axis-label' font-size='8px'>Tensor Types: </text>"
    html += f"<rect x='90' y='{legend_tensor_y-8}' width='12' height='6' fill='{colors[TensorType.INPUT][TensorPositionType.SRAM]}' />"
    html += f"<text x='105' y='{legend_tensor_y}' class='sram-axis-label' font-size='7px'>Input </text>"
    html += f"<rect x='140' y='{legend_tensor_y-8}' width='12' height='6' fill='{colors[TensorType.WEIGHT][TensorPositionType.SRAM]}' />"
    html += f"<text x='155' y='{legend_tensor_y}' class='sram-axis-label' font-size='7px'>Weight </text>"
    html += f"<rect x='195' y='{legend_tensor_y-8}' width='12' height='6' fill='{colors[TensorType.OUTPUT][TensorPositionType.SRAM]}' />"
    html += f"<text x='210' y='{legend_tensor_y}' class='sram-axis-label' font-size='7px'>Output</text>"

    html += "</svg></div></body></html>"
    return html


class Scheduler:
    def __init__(self, schedule:TemporalSchedule = None, hw_config:HardwareConfig = None):
        self.__schedule = schedule
        self.__optimized_schedule = None
        self.__hw_config = hw_config
        self.__tensor_pool = dict()
        self.sram_manager = SRAMManager(capacity_bytes=hw_config.memory.onchip_bytes) if hw_config is not None else None

    def optimize(self):
        # Placeholder for optimization logic
        print("[Scheduler] Optimizing schedule, total steps: {}".format(len(self.__schedule.steps)))
        self.__optimized_schedule = self.__schedule  # For now, just return the original

    @property
    def schedule(self) -> TemporalSchedule:
        return self.__schedule

    @property
    def optimized_schedule(self) -> TemporalSchedule:
        return self.__optimized_schedule

    @optimized_schedule.setter
    def optimized_schedule(self, schedule: TemporalSchedule):
        self.__optimized_schedule = schedule


class Conv2DScheduler(Scheduler):
    """
    Conv2D scheduler with:
    - LOAD / SRAM / STORE tensor positions
    - Next-use table
    - SRAM-aware eviction
    - Local greedy step reorder
    - Compile-time lifetime tracking
    """

    MAX_OPTIMIZATION_STEPS = 10000  # 最大允許優化的步驟數量

    def __init__(self, schedule: 'TemporalSchedule' = None, hw_config: Optional['HardwareConfig'] = None):
        super().__init__(schedule, hw_config)
        if self.sram_manager is None and hw_config is not None:
            self.sram_manager = SRAMManager(capacity_bytes=hw_config.memory.onchip_bytes)

    def _estimate_output_tensor_groups(self, tensor_list:List[TensorInfo]) -> int:
        # 取得平均 tensor 大小
        max_input_size = np.max([t.size_bytes() for t in tensor_list if t.type == TensorType.INPUT]) if any(t.type == TensorType.INPUT for t in tensor_list) else 0
        max_weight_size = np.max([t.size_bytes() for t in tensor_list if t.type == TensorType.WEIGHT]) if any(t.type == TensorType.WEIGHT for t in tensor_list) else 0
        max_output_size = np.max([t.size_bytes() for t in tensor_list if t.type == TensorType.OUTPUT]) if any(t.type == TensorType.OUTPUT for t in tensor_list) else 0

        print(f"[Conv2DScheduler] Max Tensor Sizes - Input: {max_input_size/1024:.1f}KB, Weight: {max_weight_size/1024:.1f}KB, Output: {max_output_size/1024:.1f}KB")

        # 估算 output tensor groups
        sram_capacity = self.sram_manager.capacity_bytes
        reversed_input_size = max_input_size*2 if max_input_size > 0 else 1
        reversed_weight_size = max_weight_size*2 if max_weight_size > 0 else 1
        reversed_size = reversed_input_size + reversed_weight_size
        available_space = sram_capacity - reversed_size
        if available_space <= 0:
            print("[Conv2DScheduler] Warning: Not enough SRAM for input and weight tensors!")
            return 1
        estimated_output_groups = available_space // max_output_size
        estimated_output_groups = max(1, estimated_output_groups)

        print("[Conv2DScheduler] Dynamic group size calculation:")
        print(f"- SRAM capacity: {self.sram_manager.capacity_bytes / 1024:.1f}KB")
        print(f"  - Max input size: {max_input_size / 1024:.1f}KB")
        print(f"  - Max weight size: {max_weight_size / 1024:.1f}KB")
        print(f"  - Max output size: {max_output_size / 1024:.1f}KB")
        print(f"  - Reserved space: {reversed_size / 1024:.1f}KB")
        print(f"  - Available space: {available_space / 1024:.1f}KB")
        print(f"  - Dynamic group size: {estimated_output_groups} output tensors per group")

        return estimated_output_groups

    def _reschedule_steps(self, steps:List[TemporalScheduleStep], output_group: int) -> List[TemporalScheduleStep]:
        print(f"[Conv2DScheduler] Rescheduling steps for output group: {output_group}")

        input_tensors = list({t for s in steps for t in s.related_tensors if t.type == TensorType.INPUT})
        output_tensors = list({t for s in steps for t in s.related_tensors if t.type == TensorType.OUTPUT})

        input_tensors.sort()
        output_tensors.sort()

        grouped_output_tensors = [output_tensors[i:i + output_group] for i in range(0, len(output_tensors), output_group)]

        rescheduled_steps = []
        for i, out_group in enumerate(grouped_output_tensors):
            for in_tensor in input_tensors:
                related_steps = [s for s in steps if in_tensor in s.related_tensors and any(t in s.related_tensors for t in out_group)]
                rescheduled_steps.extend(related_steps)

        return rescheduled_steps

    def _generate_tensor_lifetimes(self, schedule:TemporalSchedule, tensor_list:List[TensorInfo], tensor_idx:Dict[TensorInfo, int]) -> Dict[TensorInfo, TensorLifeTime]:
        tensor_pool: Dict[TensorInfo, TensorLifeTime] = dict()

        num_steps = len(schedule.steps)
        num_tensors = len(tensor_list)

        # 建立 next-use table
        next_use_table = np.full((num_tensors, num_steps), fill_value=-1, dtype=int)

        # 填入 next-use table - 為每個 tensor 在每個 step 計算下次使用的 step
        for step_index, step in enumerate(schedule.steps):
            for tensor in step.related_tensors:
                if tensor in tensor_idx:
                    tensor_position = tensor_idx[tensor]
                    # 向前搜尋下次使用該 tensor 的 step
                    for previous_step in range(step_index-1, -1, -1):
                        if next_use_table[tensor_position, previous_step] == -1:
                            next_use_table[tensor_position, previous_step] = step_index
                        else:
                            break

        # 初始化所有 tensor 的 lifetime
        for tensor in tensor_list:
            tensor_pool[tensor] = TensorLifeTime()

        # 追蹤每個 tensor 當前的狀態
        tensor_status = {}  # tensor -> {'in_sram': bool, 'sram_start_step': int}

        print(f"[Conv2DScheduler] Simulating SRAM management over {num_steps} steps...")

        progress = tqdm(schedule.steps, desc="[Processing steps]", total=num_steps)
        for step_index, step in enumerate(progress):
            progress.update()
            current_step_tensors = step.related_tensors

            # 處理當前步驟需要的每個 tensor
            for tensor in current_step_tensors:
                if tensor not in tensor_status:
                    tensor_status[tensor] = {'in_sram': False, 'sram_start_step': -1}

                # 如果 tensor 不在 SRAM 中，需要載入
                if not tensor_status[tensor]['in_sram']:
                    if tensor.type != TensorType.OUTPUT:
                        # 1. 記錄 LOAD 操作
                        tensor_pool[tensor].add_block(
                            position=TensorPositionType.LOAD,
                            start_step=step_index,
                            end_step=step_index + 1
                        )

                    # 2. 檢查 SRAM 容量，必要時進行驅逐
                    while not self.sram_manager.has_capacity_for(tensor):
                        # 找到下次使用最遠的 tensor 進行驅逐 (LRU-like policy)
                        evict_tensor = self._find_tensor_to_evict(
                            step_index,
                            next_use_table,
                            tensor_idx
                        )

                        if evict_tensor is None:
                            print(f"[Warning] Cannot find tensor to evict at step {step_index}")

                            for t in self.sram_manager.tensors:
                                print(f" - In SRAM: {t}, type: {t.type.name}, size: {t.size_bytes()/1024:.1f}KB")
                            break

                        # 驅逐 tensor
                        self._evict_tensor_from_sram(
                            evict_tensor,
                            step_index,
                            tensor_status,
                            tensor_pool
                        )

                    # 3. 載入 tensor 到 SRAM
                    if self.sram_manager.load_to_sram(tensor):
                        tensor_status[tensor]['in_sram'] = True
                        tensor_status[tensor]['sram_start_step'] = step_index
                    else:
                        print(f"[Error] Failed to load tensor to SRAM at step {step_index}: {tensor}")

            # 檢查是否有 tensor 在這個 step 後不再需要
            for tensor in list(self.sram_manager.tensors):
                if tensor in tensor_idx:
                    tensor_pos = tensor_idx[tensor]
                    next_use_step = next_use_table[tensor_pos, step_index]

                    # 如果沒有下次使用，將 tensor 從 SRAM 移除並儲存
                    if next_use_step == -1:
                        self._evict_tensor_from_sram(
                            tensor,
                            step_index + 1,
                            tensor_status,
                            tensor_pool
                        )

        # 處理剩餘在 SRAM 中的 tensor
        for tensor in list(self.sram_manager.tensors):
            self._evict_tensor_from_sram(
                tensor,
                num_steps,
                tensor_status,
                tensor_pool
            )

        print(f"[Conv2DScheduler] Tensor lifetime generation complete. Total tensors: {len(tensor_pool)}")
        return tensor_pool

    def _find_tensor_to_evict(self, current_step: int,
                             next_use_table: np.ndarray, tensor_idx: Dict[TensorInfo, int]) -> Optional[TensorInfo]:
        """找到按優先順序進行驅逐的 tensor：
        - Output 張量只有在 no longer used 時才會被驅逐
        - Weight 和 Input 張量按 weight -> input 優先順序驅逐
        """

        # 分別收集不同類型的張量
        no_longer_used_tensors = []  # 不再使用的張量
        weight_tensors = []          # 權重張量
        input_tensors = []           # 輸入張量

        for tensor in self.sram_manager.tensors:
            if tensor in tensor_idx:
                tensor_pos = tensor_idx[tensor]
                next_use = next_use_table[tensor_pos, current_step] if current_step < next_use_table.shape[1] else -1

                if next_use == -1:
                    # 不再使用的張量（包含所有類型）
                    no_longer_used_tensors.append((tensor, next_use))
                else:
                    # 仍會使用的張量
                    if tensor.type == TensorType.WEIGHT:
                        weight_tensors.append((tensor, next_use))
                    elif tensor.type == TensorType.INPUT:
                        input_tensors.append((tensor, next_use))
                    # OUTPUT 張量如果仍會使用，則不考慮驅逐

        # 驅逐策略：
        # 1. 優先驅逐不再使用的張量（任何類型）
        if no_longer_used_tensors:
            # 在不再使用的張量中，按類型優先順序選擇：weight -> input -> output
            weight_no_use = [t for t, _ in no_longer_used_tensors if t.type == TensorType.WEIGHT]
            input_no_use = [t for t, _ in no_longer_used_tensors if t.type == TensorType.INPUT]
            output_no_use = [t for t, _ in no_longer_used_tensors if t.type == TensorType.OUTPUT]

            if weight_no_use:
                selected_tensor = weight_no_use[0]
                # print(f"[Evict] No longer used WEIGHT tensor: {selected_tensor.type.name}")
                return selected_tensor
            elif input_no_use:
                selected_tensor = input_no_use[0]
                # print(f"[Evict] No longer used INPUT tensor: {selected_tensor.type.name}")
                return selected_tensor
            elif output_no_use:
                selected_tensor = output_no_use[0]
                # print(f"[Evict] No longer used OUTPUT tensor: {selected_tensor.type.name}")
                return selected_tensor

        # 2. 如果沒有不再使用的張量，則按優先順序驅逐仍會使用的張量
        # 但是 OUTPUT 張量不在此考慮範圍內

        # 優先驅逐下次使用最遠的 WEIGHT 張量
        if weight_tensors:
            # 選擇下次使用最遠的 weight 張量
            furthest_weight = max(weight_tensors, key=lambda x: x[1])
            selected_tensor = furthest_weight[0]
            # print(f"[Evict] WEIGHT tensor with furthest next use: {selected_tensor.type.name} (next use: step {furthest_weight[1]})")
            return selected_tensor

        # 其次驅逐下次使用最遠的 INPUT 張量
        if input_tensors:
            # 選擇下次使用最遠的 input 張量
            furthest_input = max(input_tensors, key=lambda x: x[1])
            selected_tensor = furthest_input[0]
            # print(f"[Evict] INPUT tensor with furthest next use: {selected_tensor.type.name} (next use: step {furthest_input[1]})")
            return selected_tensor

        # 3. 如果只剩下 OUTPUT 張量且仍會使用，則不進行驅逐
        # print("[Evict] Only OUTPUT tensors remain in SRAM and they are still needed - no eviction")
        return None

    def _evict_tensor_from_sram(self, tensor: TensorInfo, evict_step: int, tensor_status: Dict,
                               tensor_pool: Dict[TensorInfo, TensorLifeTime]):
        """從 SRAM 驅逐 tensor 並記錄其生命週期"""
        if tensor_status[tensor]['in_sram']:
            # 記錄 SRAM 期間
            sram_start = tensor_status[tensor]['sram_start_step']
            tensor_pool[tensor].add_block(
                position=TensorPositionType.SRAM,
                start_step=sram_start,
                end_step=evict_step
            )

            if tensor.type == TensorType.OUTPUT:
                # OUTPUT 張量在使用後需要 STORE 回主記憶體
                # 記錄 STORE 操作
                tensor_pool[tensor].add_block(
                    position=TensorPositionType.STORE,
                    start_step=evict_step,
                    end_step=evict_step + 1
                )

            # 更新狀態
            tensor_status[tensor]['in_sram'] = False
            self.sram_manager.remove_tensor(tensor)

    def optimize(self):
        if self.schedule is None or not self.schedule.steps:
            print("[Conv2DScheduler] No schedule to optimize.")
            return

        # 檢查步驟數量，避免過大導致計算時間過長
        num_steps = len(self.schedule.steps)
        if num_steps > self.MAX_OPTIMIZATION_STEPS:
            print(f"[Conv2DScheduler] Warning: Large number of steps ({num_steps} > {self.MAX_OPTIMIZATION_STEPS}). ABORTING optimization to avoid long computation time.")
            self.optimized_schedule = self.schedule
            return

        print(f"[Conv2DScheduler] Building channel-aware schedule with SRAM limit: {self.sram_manager.capacity_bytes / 1024:.0f}KB")
        print("[Conv2DScheduler] Priority: Weight > Input > Output (outputs kept until accumulation complete)")

        # 分析張量
        tensor_list = list({t for s in self.schedule.steps for t in s.related_tensors})
        tensor_list.sort()
        tensor_idx = {t: i for i, t in enumerate(tensor_list)}
        num_tensors = len(tensor_list)
        tensor_sizes = np.array([t.size_bytes() for t in tensor_list], dtype=int)

        # 檢查張量大小
        oversized_tensors = [t for t in tensor_list if t.size_bytes() > self.sram_manager.capacity_bytes]
        if oversized_tensors:
            print(f"[Conv2DScheduler] WARNING: {len(oversized_tensors)} tensors exceed SRAM capacity!")
            for t in oversized_tensors[:5]:
                print(f"  - {t}: {t.size_bytes()/1024:.1f}KB > {self.sram_manager.capacity_bytes/1024:.0f}KB")
            return

        # 估算 output tensor groups
        get_output_groups = self._estimate_output_tensor_groups(tensor_list)

        # 重新排程步驟
        final_step_order = self._reschedule_steps(self.schedule.steps, get_output_groups)

        # 建立最終排程
        self.optimized_schedule = TemporalSchedule(
            steps=final_step_order,
            only_compute_steps=self.schedule.only_compute_steps
        )
        self.optimized_schedule.reset_id()

        tensor_pool = self._generate_tensor_lifetimes(self.optimized_schedule, tensor_list, tensor_idx)

        print(f"[Conv2DScheduler] Optimization complete. Tensor lifetimes: {len(tensor_pool)}")

        # 生成 HTML 報告
        html = gen_tensor_lifetime_report_html(tensor_pool)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"./outputs/conv2d_tensor_lifetime_report_{timestamp}.html"
        with open(filename, "w") as f:
            f.write(html)
        print("[Conv2DScheduler] Enhanced tensor lifetime report generated:", filename)


class GEMMScheduler(Scheduler):
    def __init__(self, schedule:TemporalSchedule = None, hw_config:HardwareConfig = None,):
        super().__init__(schedule, hw_config)

    def optimize(self):
        super().optimize()
        print("[GEMMScheduler] Additional GEMM-specific optimizations can be implemented here.")

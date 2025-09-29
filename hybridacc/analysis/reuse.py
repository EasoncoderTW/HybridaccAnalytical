# reuse.py (deprecated)
# 此模組已移除實際功能。保留檔案以避免匯入錯誤。
# 先前的重複使用 (reuse) 分析被精簡模型取代。

class ReuseAnalyzer:
    @staticmethod
    def reuse_hierarchical(mapping):
        # 回傳零重複利用以與舊呼叫介面相容（新模型不再使用）。
        zero = {'weight_reuse': 1.0, 'input_reuse': 1.0, 'psum_reuse': 1.0}
        return {
            'pe': zero,
            'array': zero,
            'effective': zero
        }

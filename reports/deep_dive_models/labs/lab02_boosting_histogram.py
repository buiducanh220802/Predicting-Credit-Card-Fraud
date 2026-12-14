"""Tám dòng tự đặt: quét split, Newton leaf, offset và histogram.
Đây là mô phỏng cơ chế, không phải chạy LightGBM/XGBoost/HistGBDT thật.
"""
import json
from course_math import trees
print('[Kiến thức nền] [Ví dụ minh họa, số tự đặt] Boosting/histogram; CPU; không train FULL.')
print(json.dumps(trees(),ensure_ascii=False,indent=2))
print('PASS: phép tính nhỏ đã hoàn tất.')

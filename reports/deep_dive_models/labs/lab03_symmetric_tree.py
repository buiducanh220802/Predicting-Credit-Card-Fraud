"""Tám dòng tự đặt: cùng một điều kiện split ở mỗi tầng.
Đánh số lá là quy ước lab; không khẳng định trùng internal CatBoost index.
"""
import json
from course_math import symmetric_tree
print('[Kiến thức nền] [Ví dụ minh họa, số tự đặt] Cây đối xứng; không chạy CatBoost thật.')
print(json.dumps(symmetric_tree(),ensure_ascii=False,indent=2))
print('PASS: phép tính nhỏ đã hoàn tất.')

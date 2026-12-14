"""Sáu dòng fit, hai apply: simplex, logistic meta, Platt và các blend.
Optimizer gradient toy khác lbfgs/SLSQP; không dùng để chọn model cuộc thi.
"""
import json
from course_math import meta
print('[Kiến thức nền] [Ví dụ minh họa, số tự đặt] Meta/calibration; CPU; không fit model gốc.')
print(json.dumps(meta(),ensure_ascii=False,indent=2))
print('PASS: phép tính nhỏ đã hoàn tất.')

"""Tám dòng tự đặt: logistic, TE ngoài fold và cubic hinge minh họa.
Không fit sklearn; in rõ gradient, encoding và các basis trung gian.
"""
import json
from course_math import logistic_encoding
print('[Kiến thức nền] [Ví dụ minh họa, số tự đặt] Logistic/TE/spline; CPU; không train FULL.')
print(json.dumps(logistic_encoding(),ensure_ascii=False,indent=2))
print('PASS: phép tính nhỏ đã hoàn tất.')

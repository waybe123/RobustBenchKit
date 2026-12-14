import numpy as np
from robustbenchkit import CalibrationEngine

print(CalibrationEngine.metrics(np.array([[0.8, 0.2], [0.3, 0.7]]), np.array([0, 1])))

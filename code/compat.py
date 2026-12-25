import sys
import types


def configure():
    import numpy as np
    import scipy.sparse as sp
    turtle = types.ModuleType('turtle')
    turtle.forward = lambda *args, **kwargs: None
    sys.modules.setdefault('turtle', turtle)
    for name, value in [('float', float), ('int', int), ('bool', bool), ('complex', complex)]:
        if name not in np.__dict__:
            setattr(np, name, value)
    if not hasattr(sp.dok_matrix, '_update'):
        def update(matrix, values):
            for index, value in values.items():
                matrix[index] = value
        sp.dok_matrix._update = update

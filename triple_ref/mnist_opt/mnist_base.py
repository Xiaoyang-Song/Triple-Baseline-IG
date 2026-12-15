"""Load ../mnist/common.py (target CNN and data) under a distinct module name."""
import importlib.util, os
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mnist", "common.py")
_spec = importlib.util.spec_from_file_location("mnist_common", _p)
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
load_mnist, load_model, CNN = _m.load_mnist, _m.load_model, _m.CNN

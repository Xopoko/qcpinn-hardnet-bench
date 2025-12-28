import warnings

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

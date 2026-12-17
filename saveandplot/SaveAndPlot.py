from datetime import datetime

import scipy.io as sio

from parameter_setting import parameter_setting as ps

def save_results(save_array):
    result_dir = ps.RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    mat_path = result_dir / f"LATC_{timestamp}.mat"
    sio.savemat(mat_path, save_array)
    print(f"LATC metrics saved to {mat_path}")

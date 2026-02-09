### Setup steps:
This code is tested on with Python 3.5, Tensorflow 1.15, CUDA 10.2 and cuDNN 7.4.1 on Ubuntu 19.11.
As the latest GPUs are incompatible with TF-1, we used a docker environemnt from NVIDIA Release 19.11-tf1 to replicate the above mentioned environment.

- Step (1): Create and start the Docker environment
  
```
docker start -ai <DOCKER_ENV_NAME> || \
docker run --gpus all -it \
  --name <DOCKER_ENV_NAME> \
  -v <HOST_dir>:<DOCKER_dir> \
  -w <DOCKER_dir> \
  nvcr.io/nvidia/tensorflow:19.11-tf1-py3 \
  bash
```

- Step (2): Install the dependent packages
  
```
pip install -r helper_requirements.txt
sh compile_op.sh
```

- Step (3): Install OS-level dependencies needed for OpenCV and rendering

```
apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1
```


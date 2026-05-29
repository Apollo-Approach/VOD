#!/bin/bash
# deploy_ai_models.sh
# Run this script to deploy the AI Pre-processing models to the Remote GPU Node.

SSH_TARGET="${SSH_TARGET:-user@remote_gpu_ip}"

echo "[INFO] Cloning RealESRGAN and SketchKeras to the Remote GPU Node..."

ssh $SSH_TARGET << 'EOF'
cd ~
source venv/bin/activate

# Install RealESRGAN
if [ ! -d "Real-ESRGAN" ]; then
    git clone https://github.com/xinntao/Real-ESRGAN.git
    cd Real-ESRGAN
    pip install basicsr facexlib gfpgan
    pip install -r requirements.txt
    python setup.py develop
    cd ..
fi

# Install TEED & SketchKeras & Skelite dependencies
pip install kornia einops opencv-python

echo "[INFO] Deployment of AI models complete!"
EOF

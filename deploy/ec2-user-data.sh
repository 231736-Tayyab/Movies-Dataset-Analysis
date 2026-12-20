#!/bin/bash
# EC2 user data used for the live deployment (Ubuntu 24.04, t3.micro, ap-southeast-2).
# Adds swap for the ML image build, installs Docker Engine + Compose plugin, clones and starts the stack.
set -eux
fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab
curl -fsSL https://get.docker.com | sh
usermod -aG docker ubuntu
sudo -u ubuntu git clone https://github.com/231736-Tayyab/Movies-Dataset-Analysis.git /home/ubuntu/Movies-Dataset-Analysis
cd /home/ubuntu/Movies-Dataset-Analysis && sudo -u ubuntu cp .env.example .env
docker compose up -d --build

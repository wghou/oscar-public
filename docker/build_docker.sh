#!/bin/bash

# 1. build the docker image
echo "Building the docker image..."
docker build . -t "oscar:latest" -f "./docker/Dockerfile"

# 2. tag the docker image
echo "Tag the docker image into micr.cloud.mioffice.cn/vla-sim/oscar:latest"
docker tag "oscar:latest" "micr.cloud.mioffice.cn/vla-sim/oscar:latest"
